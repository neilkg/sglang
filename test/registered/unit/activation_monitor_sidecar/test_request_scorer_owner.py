"""Trusted admission, cache reuse and the prefill/decode owner boundary."""

import asyncio
from array import array
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from pydantic import TypeAdapter
from sglang_activation_monitor_sidecar.routing import request_owner

from sglang.srt.activation_monitors.request_id import (
    admit_scorer_owner,
    scorer_rebootstrap_options,
)
from sglang.srt.disaggregation.decode import DecodeRequest, DecodeTransferQueue
from sglang.srt.disaggregation.utils import MetadataBuffers
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

A, B = "a" * 32, "b" * 32


def test_trusted_owner_and_tagged_id():
    with get_context().override_server_args(
        activation_monitor_sidecar_owners={B: "ipc://b", A: "ipc://a"},
        admin_api_key="admin",
    ):
        unowned = GenerateReqInput(text="x")
        asyncio.run(admit_scorer_owner(unowned, None))
        assert unowned.scorer_owner == A
        unowned.normalize_batch_and_arguments()
        assert request_owner(unowned.rid) == A
        obj = GenerateReqInput(text="x", rid=f"am1_{B}_attempt", scorer_owner=B)
        request = SimpleNamespace(headers={"authorization": "Bearer regular"})
        with pytest.raises(ValueError, match="trusted"):
            asyncio.run(admit_scorer_owner(obj, request))
        request.headers["authorization"] = "Bearer admin"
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
    with get_context().override_server_args(
        activation_monitor_sidecar_owners={
            "0" * 32: "ipc://default",
            owner_id: "ipc://scorer",
        },
        admin_api_key="admin",
    ):
        request = SimpleNamespace(headers={"authorization": "Bearer regular"})
        untrusted = GenerateReqInput(text="x", scorer_owner=address)
        with pytest.raises(ValueError, match="trusted"):
            asyncio.run(admit_scorer_owner(untrusted, request))
        request.headers["authorization"] = "Bearer admin"
        obj = GenerateReqInput(text="x", scorer_owner=address)
        asyncio.run(admit_scorer_owner(obj, request))
        assert obj.scorer_owner == owner_id
        obj.normalize_batch_and_arguments()
        assert request_owner(obj.rid) == owner_id
        unlisted = GenerateReqInput(text="x", scorer_owner="10.0.0.7:8002")
        with pytest.raises(ValueError, match="Unknown"):
            asyncio.run(admit_scorer_owner(unlisted, request))


def req(owner, salt="tenant", extra="group"):
    return Req(
        "rid",
        "",
        array("q", [1, 2, 3, 4]),
        SamplingParams(),
        scorer_owner=owner,
        cache_salt=salt,
        extra_key=extra,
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


@pytest.mark.parametrize(
    ("prefill_owner", "decode_owner", "salt"),
    [
        (A, B, "tenant"),
        (A, A, "different"),
        (A, A, "tenant"),
        (None, A, "tenant"),
        (A, None, "tenant"),
    ],
)
def test_pd_validates_namespace_before_resuming(
    prefill_owner, decode_owner, salt, monkeypatch
):
    p, d = req(prefill_owner), req(decode_owner, salt)
    admitted = Mock()
    monkeypatch.setattr(
        "sglang.srt.disaggregation.decode.notify_sidecar_decode_admitted", admitted
    )
    p.output_ids.append(17)
    p.metadata_buffer_index = 0
    queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
    queue.metadata_buffers = MetadataBuffers(1, 4, torch.float32, 0)
    queue.metadata_buffers.set_buf(p)
    queue.scheduler = SimpleNamespace(kv_checksum_computer=None)
    queue.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    receiver = Mock()
    d.output_ids.append(99)
    d.retraction_count = 2
    handoff = DecodeRequest(d, receiver, metadata_buffer_index=0, is_rebootstrap=True)
    queue._commit_transfer_to_req(handoff)
    receiver.clear.assert_called_once()
    if prefill_owner == decode_owner and salt == "tenant":
        admitted.assert_called_once_with(d)
        assert d.finished_reason is None
        assert d.scorer_resume_retraction == 2
    else:
        admitted.assert_not_called()
        assert "cache namespace mismatch" in d.finished_reason.message
        assert d.scorer_resume_retraction is None
    assert list(d.output_ids) == [99]


def test_rebootstrap_preserves_salt_and_authenticates_only_original_payload():
    d = req(B)
    d.output_ids.append(17)
    payload = d.build_rebootstrap_payload()
    assert payload["cache_salt"] == "tenant"
    assert payload["scorer_owner"] == B
    assert d.resumable_by_rebootstrap
    d.lora_id = "adapter"
    assert not d.resumable_by_rebootstrap
    assert scorer_rebootstrap_options({}) == {}
    with get_context().override_server_args(admin_api_key=None):
        with pytest.raises(ValueError, match="admin-api-key"):
            scorer_rebootstrap_options(payload)
    with get_context().override_server_args(
        activation_monitor_sidecar_owners={B: "ipc://b"}, admin_api_key="admin"
    ):
        options = scorer_rebootstrap_options(payload)
        assert options["allow_redirects"] is False
        request = SimpleNamespace(
            headers=options["headers"], json=AsyncMock(return_value=payload)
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
