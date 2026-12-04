"""Public generation requests carry their admitted scorer to the scheduler."""

import asyncio
import inspect
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from utils import engine_chunk, make_serving

from sglang.srt.activation_monitors.request_id import (
    admit_scorer_owner,
    scorer_rebootstrap_options,
)
from sglang.srt.entrypoints import http_server
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.entrypoints.openai.serving_completions import OpenAIServingCompletion
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import GenerateReqInput, TokenizedGenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils.auth import _iter_leaf_routes
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

DEFAULT, OTHER = "a" * 32, "b" * 32
AUTH = {"x-sglang-scorer-authorization": "Bearer routing"}
ENGINE_CASES = ("generate", "async_generate")
HTTP_CASES = {
    "/generate": {"input_ids": [1]},
    "/v1/completions": {"prompt": "hi"},
    "/v1/chat/completions": {"messages": [{"role": "user", "content": "hi"}]},
    "/v1/responses": {"input": "hi"},
}


@pytest.fixture
def serving_stack(monkeypatch):
    with (
        get_context().override_server_args(
            activation_monitor_sidecar_owners={DEFAULT: "ipc://a", OTHER: "ipc://b"},
            activation_monitor_sidecar_default_owner=DEFAULT,
            enable_response_store=True,
        ),
        envs.SGLANG_SCORER_ROUTING_KEY.override("routing"),
    ):
        serving = make_serving()
        manager = serving.tokenizer_manager
        manager.tokenizer.apply_chat_template.return_value = [1]
        serving.template_manager.chat_template_name = None
        serving.default_chat_template_kwargs = {}
        manager.request_logger = Mock(log_requests=False)

        # Record the scheduler input using the same admission and tokenization as the
        # tokenizer manager, with one fixed token in place of a loaded model.
        sent = []
        manager.rid_to_state = defaultdict(Mock)
        manager.preferred_sampling_params = None
        manager.sampling_params_class = SamplingParams
        manager.model_config.token_id_vocab_size = 64
        manager.tokenized_generate_req_type = TokenizedGenerateReqInput
        manager.fake_bootstrap_room_counter = 0

        async def generate(obj, request):
            await admit_scorer_owner(obj, request)
            obj.normalize_batch_and_arguments()
            sent.append(
                TokenizerManager._create_tokenized_object(manager, obj, obj.text, [1])
            )
            chunk = engine_chunk("ok", finish=True)
            chunk["meta_info"].update(id=obj.rid, weight_version="default")
            yield chunk

        manager.generate_request = generate
        state = http_server.app.state
        monkeypatch.setattr(state, "openai_serving_chat", serving, raising=False)
        monkeypatch.setattr(state, "openai_serving_responses", serving, raising=False)
        monkeypatch.setattr(
            state,
            "openai_serving_completion",
            OpenAIServingCompletion(manager, serving.template_manager),
            raising=False,
        )
        monkeypatch.setattr(
            http_server, "_global_state", SimpleNamespace(tokenizer_manager=manager)
        )
        yield serving, sent


def test_every_owner_aware_entrypoint_has_a_round_trip():
    routes = set()
    for prefix, route in _iter_leaf_routes(http_server.app.routes):
        for param in getattr(getattr(route, "dependant", None), "body_params", []):
            model = param.field_info.annotation
            if "scorer_owner" in getattr(
                model, "model_fields", {}
            ) or "scorer_owner" in getattr(model, "__dataclass_fields__", {}):
                routes.add(prefix + route.path)
    assert routes == HTTP_CASES.keys()
    assert {
        name
        for name, method in inspect.getmembers(Engine, inspect.isfunction)
        if not name.startswith("_")
        and "scorer_owner" in inspect.signature(method).parameters
    } == set(ENGINE_CASES)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,background",
    [(path, False) for path in HTTP_CASES] + [("/v1/responses", True)],
)
async def test_http_owner_round_trip(serving_stack, path, background):
    serving, sent = serving_stack
    body = {**HTTP_CASES[path], "model": "x", "cache_salt": "tenant"}
    if background:
        body["background"] = True
    explicit = {**body, "scorer_owner": OTHER}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=http_server.app), base_url="http://test"
    ) as client:
        denied = await client.post(path, json=explicit)
        assert (
            denied.status_code == 400
            and "trusted scorer routing credentials" in denied.text
        )
        if path == "/v1/responses":
            retry = scorer_rebootstrap_options(explicit)["headers"]
            denied = await client.post(path, json=explicit, headers=retry)
            assert denied.status_code == 400 and "rebootstrap proof" in denied.text
        assert not serving.response_store and not serving.msg_store and not sent
        for payload, headers, owner in ((body, {}, DEFAULT), (explicit, AUTH, OTHER)):
            response = await client.post(path, json=payload, headers=headers)
            assert response.status_code == 200, response.text
            if background:
                await asyncio.gather(*serving.background_tasks.values())
                assert (
                    serving.response_store[response.json()["id"]].status == "completed"
                )
            req = sent.pop()
            assert req.scorer_route.owner == owner
            assert req.scorer_route.tenant_salt == "tenant"
            assert req.cache_salt == req.scorer_route.cache_salt


@pytest.mark.parametrize("method", ENGINE_CASES)
def test_engine_owner_round_trip(serving_stack, method):
    serving, sent = serving_stack
    with asyncio.Runner() as runner:
        engine = object.__new__(Engine)
        engine.tokenizer_manager = serving.tokenizer_manager
        engine.loop = runner.get_loop()
        for fields, owner in (({}, DEFAULT), ({"scorer_owner": OTHER}, OTHER)):
            result = getattr(engine, method)(input_ids=[1], **fields)
            if method == "async_generate":
                result = runner.run(result)
            assert result["text"] == "ok"
            assert sent.pop().scorer_route.owner == owner


@pytest.mark.parametrize(
    "fields,headers,owner", [({}, {}, DEFAULT), ({"scorer_owner": OTHER}, AUTH, OTHER)]
)
def test_response_tool_turns_keep_owner(serving_stack, fields, headers, owner):
    serving, sent = serving_stack
    context = Mock()
    context.need_builtin_tool_call.side_effect = [True, False]
    context.call_tool = AsyncMock()
    context.render_for_completion.return_value = [1, 2]
    request = GenerateReqInput(input_ids=[1], rid="tool-run", **fields)

    async def run():
        async for _ in serving._generate_with_builtin_tools(
            request.rid,
            [1],
            request,
            {},
            context,
            raw_request=SimpleNamespace(headers=headers),
        ):
            pass

    asyncio.run(run())
    assert [req.scorer_route.owner for req in sent] == [owner, owner]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
