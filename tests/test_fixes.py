from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app import cli, sdk
from app.config import Settings, load_routing_config
from app.providers import http_clients
from app.sdk import LLMesh, LLMeshClient

REAL_CLIENT = httpx.AsyncClient


@pytest.fixture
def upstream(monkeypatch):
    """Replace every provider with a fake. `sent` records (url, body)."""
    sent: list[tuple[str, dict]] = []
    replies: dict[str, dict] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, json=replies[request.url.host])

    def client(**kwargs):
        return REAL_CLIENT(transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    return sent, replies


def openai_reply(content: str, finish_reason: str = "stop") -> dict:
    return {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}


def settings(**kwargs) -> Settings:
    return Settings(_env_file=None, openai_api_key="custom-key", **kwargs)


def decision(provider: str, model: str) -> str:
    return json.dumps({"provider": provider, "model": model, "reason": "r"})


async def _with_mesh(action, **kwargs):
    async with LLMesh(settings=settings(**kwargs)) as mesh:
        return await action(mesh)


def test_custom_settings_reach_the_provider(upstream, monkeypatch):
    sent, replies = upstream
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    replies["api.openai.com"] = openai_reply(decision("ollama", "llama3.2"))
    replies["my-ollama"] = {"message": {"content": "hi"}, "done_reason": "length"}
    response = asyncio.run(
        _with_mesh(lambda mesh: mesh.chat("x"), ollama_base_url="http://my-ollama")
    )
    assert response.choices[0].message.content == "hi"
    assert response.choices[0].finish_reason == "length"
    assert sent[-1][0] == "http://my-ollama/api/chat"


@pytest.mark.parametrize("model", ["invented", ""])
def test_unknown_model_uses_the_provider_default(upstream, model):
    _, replies = upstream
    replies["api.openai.com"] = openai_reply(decision("anthropic", model))
    result = asyncio.run(_with_mesh(lambda mesh: mesh.decide("x")))
    assert result.model == "claude-haiku-5-5"


@pytest.mark.parametrize(("effort", "sent_effort"), [("low", "low"), ("", None)])
def test_router_request_for_reasoning_models(upstream, effort, sent_effort):
    sent, replies = upstream
    replies["api.openai.com"] = openai_reply(decision("ollama", "llama3.2"))
    asyncio.run(_with_mesh(lambda mesh: mesh.decide("x"), router_effort=effort))
    body = sent[0][1]
    assert "temperature" not in body
    assert body.get("reasoning_effort") == sent_effort


def test_provider_request_shapes(upstream):
    sent, replies = upstream
    replies["api.openai.com"] = openai_reply("", "length")
    replies["api.anthropic.com"] = {
        "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "a"}],
        "stop_reason": "max_tokens",
    }
    common = dict(
        api_key="k",
        model="m",
        messages=[{"role": "user", "content": "x"}],
        temperature=0.2,
        max_tokens=50,
        timeout=5,
        routing_config={},
    )
    openai = asyncio.run(http_clients.openai_chat(**common))
    anthropic = asyncio.run(http_clients.anthropic_chat(**common))
    assert sent[0][1]["max_completion_tokens"] == 50
    assert "max_tokens" not in sent[0][1]
    assert sent[1][1]["max_tokens"] == 50
    assert all("temperature" not in body for _, body in sent)
    assert (openai.finish_reason, anthropic.finish_reason) == ("length", "length")
    assert anthropic.content == "a"


def test_every_configured_model_has_a_price():
    _, config = load_routing_config("routing.yaml")
    for provider, entry in config["models"].items():
        for model in [entry["default"], *entry["alternatives"]]:
            assert model in config["pricing"][provider]


def test_client_waits_longer_than_the_service(monkeypatch):
    seen = {}

    def client(**kwargs):
        seen.update(kwargs)
        reply = httpx.MockTransport(lambda _request: httpx.Response(200, json={}))
        return REAL_CLIENT(transport=reply, **kwargs)

    monkeypatch.setattr(sdk.httpx, "AsyncClient", client)
    asyncio.run(LLMeshClient().chat("x"))
    defaults = settings()
    assert seen["timeout"] > defaults.router_timeout_seconds + defaults.provider_timeout_seconds


@pytest.mark.parametrize(
    ("flags", "allowed"),
    [([], ["ollama"]), (["--allowed-provider", "groq"], ["groq"])],
)
def test_allowed_provider_replaces_the_default(monkeypatch, flags, allowed):
    seen = {}

    async def fake(_prompt, **kwargs):
        seen.update(kwargs)
        return ""

    monkeypatch.setattr(cli, "_decide", fake)
    cli.main(["decide", "x", "--safe", *flags])
    assert seen["allowed_providers"] == allowed


def test_cli_reports_errors_without_a_traceback(monkeypatch, capsys):
    async def fail(_prompt, **_kwargs):
        raise httpx.ReadTimeout("")

    monkeypatch.setattr(cli, "_chat", fail)
    with pytest.raises(SystemExit) as exc:
        cli.main(["chat", "x"])
    assert exc.value.code == 2
    assert capsys.readouterr().err == "llmesh: ReadTimeout\n"


def test_env_example_works_for_a_local_run():
    example = Settings(_env_file=".env.example")
    load_routing_config(example.routing_config_path)
    assert "localhost" in example.database_url
