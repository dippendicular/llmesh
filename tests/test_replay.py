from __future__ import annotations

import asyncio
import json

import pytest

from app import cli
from app.config import Settings
from app.replay import (
    ReplayCase,
    RouteTest,
    cases_from_log,
    diff_routes,
    format_diff,
    load_route_tests,
    run_route_tests,
)
from app.router_agent import RouterAgent
from app.schemas import RouterDecision

CONFIG = {
    "models": {
        "openai": {"default": "big"},
        "groq": {"default": "fast"},
        "ollama": {"default": "local", "alternatives": ["other"]},
    },
    "pricing": {
        "openai": {"big": {"input_per_1m": 10, "output_per_1m": 20}},
        "groq": {"fast": {"input_per_1m": 1, "output_per_1m": 2}},
    },
}


def router(*routes: str):
    """A fake router that returns the given provider/model routes, repeating the last one."""
    queue = list(routes)

    async def decide(_request):
        provider, model = (queue.pop(0) if len(queue) > 1 else queue[0]).split("/")
        return RouterDecision(provider=provider, model=model, reason="because")

    return decide


def diff(cases, before, after):
    return asyncio.run(diff_routes(cases, before, after, CONFIG, CONFIG))


def check(test, decide, **kwargs):
    return asyncio.run(run_route_tests([test], decide, CONFIG, **kwargs))[0]


def test_expect_and_never():
    expect = RouteTest(name="t", prompt="p", expect="openai")
    never = RouteTest(name="t", prompt="p", never=["openai"])
    assert check(expect, router("openai/big")).passed
    assert not check(expect, router("groq/fast")).passed
    assert not check(never, router("openai/big")).passed
    assert check(never, router("groq/fast")).passed


def test_every_run_must_pass():
    test = RouteTest(name="t", prompt="p", expect="openai")
    decide = router("openai/big", "groq/fast", "openai/big")
    assert not check(test, decide, runs=3).passed


def test_model_outside_config_fails():
    test = RouteTest(name="t", prompt="p", expect="openai")
    result = check(test, router("openai/invented"))
    assert "not in the models list" in result.failures[0]


def test_diff_reports_move_and_cost():
    case = ReplayCase("p", requests=3, prompt_tokens=1_000_000, completion_tokens=1_000_000)
    result = diff([case], router("openai/big"), router("groq/fast"))
    assert result.requests("moved") == 3
    assert (result.cost_before, result.cost_after) == (30, 3)
    assert "openai -> groq: 3" in format_diff(result)


def test_diff_marks_self_disagreement_unstable():
    before = router("openai/big", "groq/fast")
    result = diff([ReplayCase("p")], before, router("groq/fast"))
    assert result.requests("unstable") == 1
    assert result.requests("moved") == 0


def test_unpriced_model_is_not_counted_as_free():
    case = ReplayCase("p", prompt_tokens=1_000_000)
    result = diff([case], router("openai/big"), router("ollama/local"))
    assert (result.cost_before, result.cost_after) == (0, 0)
    assert result.unpriced == {"ollama/local"}


def test_router_failure_is_an_error_not_a_crash():
    async def broken(_request):
        raise RuntimeError("no key")

    result = diff([ReplayCase("p")], router("openai/big"), broken)
    assert result.requests("error") == 1
    assert "no key" in format_diff(result)


def test_cases_from_log_groups_repeats():
    row = {"user_message": "a", "prompt_tokens": 5, "completion_tokens": 2, "metadata": {}}
    cases = cases_from_log([row, row, {**row, "user_message": "b"}])
    assert [(c.prompt, c.requests, c.prompt_tokens) for c in cases] == [("a", 2, 10), ("b", 1, 5)]


def test_tests_file_rejects_missing_expectation(tmp_path):
    path = tmp_path / "t.yaml"
    path.write_text("tests:\n  - {name: x, prompt: y}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="needs 'expect' or 'never'"):
        load_route_tests(path)


def test_shipped_tests_file_is_valid():
    assert load_route_tests("routing.tests.yaml")


def test_malformed_router_json_is_a_runtime_error():
    agent = RouterAgent(settings=Settings(), routing_yaml="", routing_config={})
    with pytest.raises(RuntimeError, match="did not return JSON"):
        agent._parse_decision("sure {not json}")


@pytest.mark.parametrize(("limit", "code"), [("0", 1), ("1", 0)])
def test_cli_diff_max_moved(tmp_path, monkeypatch, capsys, limit, code):
    (tmp_path / "t.yaml").write_text(
        "tests:\n  - {name: x, prompt: y, expect: openai}\n", encoding="utf-8"
    )
    for name in ("openai", "groq"):
        config = {**CONFIG, "rules": name}
        (tmp_path / f"{name}.yaml").write_text(json.dumps(config), encoding="utf-8")

    async def decide(self, _request):
        provider = self.routing_config["rules"]
        model = CONFIG["models"][provider]["default"]
        return RouterDecision(provider=provider, model=model, reason="r")

    monkeypatch.setattr(RouterAgent, "decide", decide)
    argv = ["routes", "diff", str(tmp_path / "groq.yaml"), "--base", str(tmp_path / "openai.yaml")]
    argv += ["--tests", str(tmp_path / "t.yaml"), "--max-moved", limit]
    if code:
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == code
    else:
        cli.main(argv)
    assert "1 moved" in capsys.readouterr().out
