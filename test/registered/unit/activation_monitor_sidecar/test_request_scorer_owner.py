"""Trusted admission, cache reuse and the prefill/decode owner boundary."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from pydantic import TypeAdapter
from sglang_activation_monitor_sidecar.routing import request_owner

from sglang.srt.activation_monitors.request_id import (
    UNSCORED_OWNER,
    admit_scorer_owner,
    scorer_rebootstrap_options,
)
from sglang.srt.disaggregation.decode import DecodeRequest, DecodeTransferQueue
from sglang.srt.disaggregation.utils import MetadataBuffers
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import GenerateReqInput, TokenizedGenerateReqInput
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

A, B = "a" * 32, "b" * 32


def test_trusted_owner_and_tagged_id():
    with (
        envs.SGLANG_SCORER_ROUTING_KEY.override("routing"),
        get_context().override_server_args(
            activation_monitor_sidecar_owners={B: "ipc://b", A: "ipc://a"},
            activation_monitor_sidecar_default_owner=B,
            admin_api_key="admin",
        ),
    ):
        unowned = GenerateReqInput(text="x")
        asyncio.run(admit_scorer_owner(unowned, None))
        assert unowned.scorer_owner == B
        unowned.normalize_batch_and_arguments()
        assert request_owner(unowned.rid) == B
        obj = GenerateReqInput(text="x", rid=f"am1_{B}_attempt", scorer_owner=B)
        request = SimpleNamespace(headers={"authorization": "Bearer regular"})
        with pytest.raises(ValueError, match="trusted"):
            asyncio.run(admit_scorer_owner(obj, request))
        unscored = GenerateReqInput(text="x", scorer_owner=UNSCORED_OWNER)
        with pytest.raises(ValueError, match="trusted"):
            asyncio.run(admit_scorer_owner(unscored, request))
        asyncio.run(admit_scorer_owner(unscored, None))  # Trusted Python Engine.
        assert unscored.scorer_owner == UNSCORED_OWNER
        request.headers["x-sglang-scorer-authorization"] = "Bearer admin"
        with pytest.raises(ValueError, match="trusted"):
            asyncio.run(admit_scorer_owner(obj, request))
        request.headers["x-sglang-scorer-authorization"] = "Bearer routing"
        asyncio.run(admit_scorer_owner(obj, request))
        obj.scorer_owner = A
        with pytest.raises(ValueError, match="reserved"):
            asyncio.run(admit_scorer_owner(obj, request))
        obj.scorer_owner = None
        with pytest.raises(ValueError, match="reserved"):
            asyncio.run(admit_scorer_owner(obj, None))
        obj.rid = "cmpl-am1"
        with pytest.raises(ValueError, match="reserved"):
            asyncio.run(admit_scorer_owner(obj, None))
        obj.scorer_owner = "tcp://unlisted"
        with pytest.raises(ValueError, match="Unknown"):
            asyncio.run(admit_scorer_owner(obj, None))
        obj.scorer_owner = B
        obj.session_params = {"id": "shared-slot"}
        with pytest.raises(ValueError, match="session-owned"):
            asyncio.run(admit_scorer_owner(obj, None))


@pytest.mark.parametrize(
    ("address", "owner_id"),
    [
        ("10.0.0.7:8001", "489c8830ffcaf9b267f8e8036966e212"),
        ("[fd00::9]:8001", "b728347217963954a1120776cfb2f56d"),
    ],
)
def test_trusted_scorer_address_normalizes_before_tagging(address, owner_id):
    with (
        envs.SGLANG_SCORER_ROUTING_KEY.override("routing"),
        get_context().override_server_args(
            activation_monitor_sidecar_owners={
                "0" * 32: "ipc://default",
                owner_id: "ipc://scorer",
            },
            admin_api_key="admin",
        ),
    ):
        request = SimpleNamespace(headers={"authorization": "Bearer regular"})
        untrusted = GenerateReqInput(text="x", scorer_owner=address)
        with pytest.raises(ValueError, match="trusted"):
            asyncio.run(admit_scorer_owner(untrusted, request))
        request.headers["x-sglang-scorer-authorization"] = "Bearer routing"
        obj = GenerateReqInput(text="x", scorer_owner=address)
        asyncio.run(admit_scorer_owner(obj, request))
        assert obj.scorer_owner == owner_id
        obj.normalize_batch_and_arguments()
        assert request_owner(obj.rid) == owner_id
        unlisted = GenerateReqInput(text="x", scorer_owner="10.0.0.7:8002")
        with pytest.raises(ValueError, match="Unknown"):
            asyncio.run(admit_scorer_owner(unlisted, request))


def test_signed_retry_with_protected_generate():
    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient
    from starlette.responses import JSONResponse

    from sglang.srt.activation_monitors.request_id import authorize_scorer_retry
    from sglang.srt.utils.auth import add_api_key_middleware

    app = FastAPI()
    add_api_key_middleware(
        app,
        get_keys=lambda: ("generate-key", "admin"),
        authorize_signed_request=authorize_scorer_retry,
    )

    @app.post("/generate")
    async def generate(request: Request):
        obj = TypeAdapter(GenerateReqInput).validate_python(await request.json())
        try:
            await admit_scorer_owner(obj, request)
        except ValueError:
            return JSONResponse({}, status_code=400)
        return {"owner": obj.scorer_owner, "retry": obj.scorer_reprefill}

    with (
        envs.SGLANG_SCORER_ROUTING_KEY.override("routing-key"),
        get_context().override_server_args(
            api_key="generate-key",
            activation_monitor_sidecar_owners={B: "ipc://b"},
            activation_monitor_sidecar_default_owner=B,
        ),
        TestClient(app) as client,
    ):
        payload = {"text": "a", "scorer_owner": B}
        headers = scorer_rebootstrap_options(payload)["headers"]
        assert all(key not in str(headers) for key in ["generate-key", "routing-key"])
        assert client.post("/generate", json=payload, headers=headers).json() == {
            "owner": B,
            "retry": True,
        }
        for altered in ({"text": "other", "scorer_owner": B}, {"text": "a"}):
            assert (
                client.post("/generate", json=altered, headers=headers).status_code
                == 400
            )
        assert (
            client.post(
                "/generate",
                json=payload,
                headers={k: v for k, v in headers.items() if k != "Authorization"},
            ).status_code
            == 401
        )
        assert (
            client.post("/flush_cache", json=payload, headers=headers).status_code
            == 401
        )
        assert (
            client.post(
                "/generate",
                json=payload,
                headers={"Authorization": "Bearer routing-key"},
            ).status_code
            == 401
        )


def req(owner, salt="tenant", extra="group", lora=None):
    obj = GenerateReqInput(
        text="hello",
        rid="rid",
        cache_salt=salt,
        extra_key=extra,
        scorer_owner=owner,
        bootstrap_room=42,
    )
    obj.normalize_batch_and_arguments()
    manager = SimpleNamespace(
        preferred_sampling_params=None,
        sampling_params_class=SamplingParams,
        tokenizer=None,
        tokenized_generate_req_type=TokenizedGenerateReqInput,
        model_config=SimpleNamespace(token_id_vocab_size=64),
        rid_to_state={"rid": Mock()},
    )
    with get_context().override_server_args(disaggregation_transfer_backend="mooncake"):
        tokenized = TokenizerManager._create_tokenized_object(
            manager, obj, obj.text, [1, 2, 3, 4]
        )
    return Req(
        "rid",
        "",
        tokenized.input_ids,
        tokenized.sampling_params,
        scorer_route=tokenized.scorer_route,
        cache_salt=tokenized.cache_salt,
        extra_key=tokenized.extra_key,
        lora_id=lora,
        bootstrap_room=42,
        bootstrap_host="127.0.0.1",
    )


def test_radix_and_storage_hash_preserve_owner_and_tenant():
    cache = RadixCache.create_simulated(page_size=2)

    def key(request):
        return RadixKey(
            request.origin_input_ids, request.extra_key, cache_salt=request.cache_salt
        )

    inserted = key(req(A))
    cache.insert(InsertParams(key=inserted, value=torch.arange(4)))
    for request, hit in [
        (req(A), True),
        (req(B), False),
        (req(A, "other"), False),
        (req(A, extra="other"), False),
    ]:
        candidate = key(request)
        assert cache.match_prefix(
            MatchPrefixParams(key=candidate)
        ).device_prefix_len == (4 if hit else 0)
        assert (
            get_storage_hash_str(inserted, page_size=2)
            == get_storage_hash_str(candidate, page_size=2)
        ) == hit
    assert req(None).cache_salt == "tenant"

    def with_media(owner, salt, media):
        r = req(owner, salt)
        r.multimodal_inputs = SimpleNamespace(
            mm_items=[SimpleNamespace(cache_key=media)]
        )
        r.bind_multimodal_cache_namespace()
        return r.cache_salt

    reference = with_media(A, "tenant", "image-a")
    assert reference == with_media(A, "tenant", "image-a")
    assert reference != with_media(B, "tenant", "image-a")
    assert reference != with_media(A, "other", "image-a")
    assert reference != with_media(A, "tenant", "image-b")


@pytest.mark.parametrize(
    ("prefill_owner", "decode_owner", "salt", "decode_lora", "ok"),
    [
        (A, B, "tenant", "adapter", False),
        (A, A, "different", "adapter", False),
        (A, A, "tenant", "adapter", True),
        (A, A, "tenant", "other-adapter", False),
        (None, A, "tenant", "adapter", False),
        (A, None, "tenant", "adapter", False),
        (None, None, "tenant", "adapter", True),
    ],
)
def test_pd_validates_namespace_before_resuming(
    prefill_owner, decode_owner, salt, decode_lora, ok, monkeypatch
):
    p = req(prefill_owner, lora="adapter")
    d = req(decode_owner, salt, lora=decode_lora)
    # Elastic EP may append a different local radix namespace on each worker.
    p.extra_key += "|elastic_ep_size=2"
    d.extra_key += "|elastic_ep_size=4"
    admitted = Mock()
    monkeypatch.setattr(
        "sglang.srt.disaggregation.decode.notify_sidecar_decode_admitted", admitted
    )
    p.output_ids.append(17)
    p.metadata_buffer_index = 0
    queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
    queue.metadata_buffers = MetadataBuffers(1, 4, torch.float32, 0)
    if prefill_owner is None:
        prior = req(A)
        prior.output_ids.append(12)
        prior.metadata_buffer_index = 0
        queue.metadata_buffers.set_buf(prior)
    queue.metadata_buffers.set_buf(p)
    queue.scheduler = SimpleNamespace(kv_checksum_computer=None)
    queue.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    receiver = Mock()
    d.output_ids.append(99)
    d.retraction_count = 2
    handoff = DecodeRequest(d, receiver, metadata_buffer_index=0, is_rebootstrap=True)
    queue._commit_transfer_to_req(handoff)
    receiver.clear.assert_called_once()
    if ok:
        assert d.finished_reason is None
        if decode_owner is not None:
            admitted.assert_called_once_with(d)
            assert d.scorer_route.resume_retraction == 2
        else:
            admitted.assert_not_called()
    else:
        admitted.assert_not_called()
        assert (
            "Scorer owner, tenant salt or adapter mismatch" in d.finished_reason.message
        )
        assert d.scorer_route is None or d.scorer_route.resume_retraction is None
    assert list(d.output_ids) == [99]


def test_rebootstrap_preserves_salt_and_authenticates_only_original_payload():
    tenant = f"sglang-scorer-v1:{B}:tenant:with:colons"
    d = req(B, tenant)
    d.output_ids.append(17)
    payload = d.build_rebootstrap_payload()
    assert payload["cache_salt"] == tenant
    assert req(B, payload["cache_salt"]).cache_salt == d.cache_salt
    assert payload["scorer_owner"] == B
    assert d.resumable_by_rebootstrap
    d.lora_id = "adapter"
    assert not d.resumable_by_rebootstrap
    assert scorer_rebootstrap_options({}) == {}
    with envs.SGLANG_SCORER_ROUTING_KEY.override(None):
        with pytest.raises(ValueError, match="SGLANG_SCORER_ROUTING_KEY"):
            scorer_rebootstrap_options(payload)
    with (
        envs.SGLANG_SCORER_ROUTING_KEY.override("routing"),
        get_context().override_server_args(
            activation_monitor_sidecar_owners={B: "ipc://b"}, admin_api_key="admin"
        ),
    ):
        options = scorer_rebootstrap_options(payload)
        assert options["allow_redirects"] is False
        request = SimpleNamespace(
            scope={"type": "http", "method": "POST", "path": "/generate"},
            headers=options["headers"],
            json=AsyncMock(return_value=payload),
        )
        obj = TypeAdapter(GenerateReqInput).validate_python(
            {**payload, "scorer_reprefill": True}
        )
        assert not obj.scorer_reprefill
        asyncio.run(admit_scorer_owner(obj, request))
        assert obj.scorer_reprefill
        request.headers["x-override-rid"] = "different"
        with pytest.raises(ValueError, match="proof"):
            asyncio.run(admit_scorer_owner(obj, request))
        del request.headers["x-override-rid"]
        payload["bootstrap_room"] += 1
        with pytest.raises(ValueError, match="trusted"):
            asyncio.run(admit_scorer_owner(obj, request))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
