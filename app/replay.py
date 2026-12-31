"""Test and preview plain-English routing rules before they reach production.

Two questions are answered here, without calling any downstream provider:

* run_route_tests: do the rules still send known prompts where we expect?
* diff_routes: if the rules change, which past requests would move, and at what cost?
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import estimate_cost
from app.schemas import ChatCompletionRequest, ChatMessage, ProviderName, RouterDecision

Decide = Callable[[ChatCompletionRequest], Awaitable[RouterDecision]]
Route = tuple[str, str]


class RouteTest(BaseModel):
    """One expectation from routing.tests.yaml."""

    model_config = ConfigDict(extra="forbid")

    name: str
    prompt: str
    max_tokens: int | None = None
    expect: list[ProviderName] = Field(default_factory=list)
    never: list[ProviderName] = Field(default_factory=list)

    @field_validator("expect", "never", mode="before")
    @classmethod
    def _allow_single_provider(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value

    def model_post_init(self, _context: Any) -> None:
        if not self.expect and not self.never:
            raise ValueError(f"route test '{self.name}' needs 'expect' or 'never'.")


@dataclass(slots=True)
class RouteTestResult:
    test: RouteTest
    failures: list[str]
    decisions: list[RouterDecision]

    @property
    def passed(self) -> bool:
        return not self.failures


@dataclass(slots=True)
class ReplayCase:
    prompt: str
    max_tokens: int | None = None
    requests: int = 1
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(slots=True)
class RouteChange:
    case: ReplayCase
    status: Literal["same", "moved", "unstable", "error"]
    before: RouterDecision | None = None
    after: RouterDecision | None = None
    error: str | None = None


@dataclass(slots=True)
class RouteDiff:
    changes: list[RouteChange]
    cost_before: float = 0.0
    cost_after: float = 0.0
    unpriced: set[str] = field(default_factory=set)

    def requests(self, status: str) -> int:
        return sum(change.case.requests for change in self.changes if change.status == status)


def load_route_tests(path: str | Path) -> list[RouteTest]:
    parsed = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    tests = parsed.get("tests") if isinstance(parsed, dict) else None
    if not isinstance(tests, list) or not tests:
        raise ValueError(f"{path} must contain a non-empty 'tests' list.")
    return [RouteTest.model_validate(item) for item in tests]


def cases_from_log(rows: Iterable[dict[str, Any]]) -> list[ReplayCase]:
    """Collapse repeated prompts so each distinct one is routed once."""
    cases: dict[tuple[str, int | None], ReplayCase] = {}
    for row in rows:
        max_tokens = (row.get("metadata") or {}).get("max_tokens")
        key = (row["user_message"], max_tokens)
        case = cases.setdefault(key, ReplayCase(*key, requests=0))
        case.requests += 1
        case.prompt_tokens += row["prompt_tokens"]
        case.completion_tokens += row["completion_tokens"]
    return list(cases.values())


def _request(prompt: str, max_tokens: int | None) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        messages=[ChatMessage(role="user", content=prompt)], max_tokens=max_tokens
    )


def _configured_models(config: dict[str, Any], provider: str) -> set[str]:
    entry = (config.get("models") or {}).get(provider) or {}
    names = [entry.get("default"), *(entry.get("alternatives") or [])]
    return {str(name) for name in names if name}


async def _ask(decide: Decide, config: dict[str, Any], request: ChatCompletionRequest):
    """Return a decision, or raise RuntimeError with a readable reason."""
    try:
        decision = await decide(request)
    except (RuntimeError, ValueError, httpx.HTTPError) as exc:
        raise RuntimeError(f"router failed: {exc or type(exc).__name__}") from exc
    if decision.model not in _configured_models(config, decision.provider):
        raise RuntimeError(
            f"router chose {decision.provider}/{decision.model}, which is not in the models list"
        )
    return decision


async def run_route_tests(
    tests: list[RouteTest],
    decide: Decide,
    config: dict[str, Any],
    *,
    runs: int = 1,
    concurrency: int = 4,
) -> list[RouteTestResult]:
    """Run each test `runs` times. Every run must satisfy the expectation."""
    gate = asyncio.Semaphore(concurrency)

    async def one(test: RouteTest) -> RouteTestResult:
        failures: list[str] = []
        decisions: list[RouterDecision] = []
        for _ in range(runs):
            try:
                async with gate:
                    decision = await _ask(decide, config, _request(test.prompt, test.max_tokens))
            except RuntimeError as exc:
                failures.append(str(exc))
                continue
            decisions.append(decision)
            got = f"{decision.provider}/{decision.model} ({decision.reason})"
            if decision.provider in test.never:
                failures.append(f"must never use {decision.provider}, got {got}")
            elif test.expect and decision.provider not in test.expect:
                failures.append(f"expected {' or '.join(test.expect)}, got {got}")
        return RouteTestResult(test, failures, decisions)

    return list(await asyncio.gather(*(one(test) for test in tests)))


def _route(decision: RouterDecision) -> Route:
    return decision.provider, decision.model


async def diff_routes(
    cases: list[ReplayCase],
    before: Decide,
    after: Decide,
    before_config: dict[str, Any],
    after_config: dict[str, Any],
    *,
    confirm: int = 2,
    concurrency: int = 4,
) -> RouteDiff:
    """Route each case under both configs.

    An LLM router can answer differently twice under the same rules. A difference is
    therefore re-asked `confirm` times per side, and reported as "unstable" rather than
    "moved" when either side disagrees with itself.
    """
    gate = asyncio.Semaphore(concurrency)

    async def ask(decide: Decide, config: dict[str, Any], case: ReplayCase) -> RouterDecision:
        async with gate:
            return await _ask(decide, config, _request(case.prompt, case.max_tokens))

    async def one(case: ReplayCase) -> RouteChange:
        try:
            old = await ask(before, before_config, case)
            new = await ask(after, after_config, case)
            status: Literal["same", "moved", "unstable"] = "same"
            if _route(old) != _route(new):
                status = "moved"
                for _ in range(confirm):
                    old_again = await ask(before, before_config, case)
                    new_again = await ask(after, after_config, case)
                    if _route(old_again) != _route(old) or _route(new_again) != _route(new):
                        status = "unstable"
                        break
        except RuntimeError as exc:
            return RouteChange(case, "error", error=str(exc))
        return RouteChange(case, status, old, new)

    diff = RouteDiff(list(await asyncio.gather(*(one(case) for case in cases))))
    _add_costs(diff, before_config, after_config)
    return diff


def _add_costs(
    diff: RouteDiff, before_config: dict[str, Any], after_config: dict[str, Any]
) -> None:
    for change in diff.changes:
        if change.before is None or change.after is None:
            continue
        sides = ((change.before, before_config), (change.after, after_config))
        # estimate_cost treats a missing price as free, which would fake a saving here.
        missing = {
            f"{decision.provider}/{decision.model}"
            for decision, config in sides
            if decision.model not in ((config.get("pricing") or {}).get(decision.provider) or {})
        }
        if missing:
            diff.unpriced |= missing
            continue
        tokens = (change.case.prompt_tokens, change.case.completion_tokens)
        old_cost, new_cost = (
            estimate_cost(config, decision.provider, decision.model, *tokens)
            for decision, config in sides
        )
        diff.cost_before += old_cost
        diff.cost_after += new_cost


def _short(text: str, width: int = 60) -> str:
    line = " ".join(text.split())
    return line if len(line) <= width else line[: width - 3] + "..."


def format_test_results(results: list[RouteTestResult]) -> str:
    lines: list[str] = []
    for result in results:
        lines.append(f"{'PASS' if result.passed else 'FAIL'}  {result.test.name}")
        lines += [f"      {failure}" for failure in result.failures]
    passed = sum(result.passed for result in results)
    return "\n".join([*lines, "", f"{passed} of {len(results)} route tests passed"])


def format_diff(diff: RouteDiff) -> str:
    total = sum(change.case.requests for change in diff.changes)
    lines = [
        f"{total} requests replayed: {diff.requests('moved')} moved, "
        f"{diff.requests('same')} unchanged, {diff.requests('unstable')} unstable, "
        f"{diff.requests('error')} errors"
    ]
    moves: Counter[str] = Counter()
    for change in diff.changes:
        if change.status == "moved" and change.before and change.after:
            moves[f"{change.before.provider} -> {change.after.provider}"] += change.case.requests
    lines += [f"  {move}: {count}" for move, count in moves.most_common()]

    for change in diff.changes:
        if change.status == "same":
            continue
        heading = f"{change.status.upper()} x{change.case.requests}"
        lines += ["", f"{heading}  {_short(change.case.prompt)}"]
        if change.error:
            lines.append(f"  {change.error}")
        if change.before and change.after:
            lines.append(f"  before: {change.before.provider}/{change.before.model}")
            lines.append(f"  after:  {change.after.provider}/{change.after.model}")
            lines.append(f"  why:    {change.after.reason}")

    if any(change.case.prompt_tokens for change in diff.changes):
        delta = diff.cost_after - diff.cost_before
        lines += [
            "",
            f"Estimated cost at logged token counts: ${diff.cost_before:.6f} -> "
            f"${diff.cost_after:.6f} ({'+' if delta >= 0 else '-'}${abs(delta):.6f})",
        ]
    if diff.unpriced:
        lines.append(f"Left out of the cost, no price set: {', '.join(sorted(diff.unpriced))}")
    return "\n".join(lines)
