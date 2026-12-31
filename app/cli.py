from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from typing import get_args

import asyncpg
import httpx
import uvicorn

from app.config import Settings, load_routing_config
from app.db import Database
from app.replay import (
    ReplayCase,
    cases_from_log,
    diff_routes,
    format_diff,
    format_test_results,
    load_route_tests,
    run_route_tests,
)
from app.router_agent import RouterAgent
from app.runtime import SafeModeViolation
from app.schemas import ProviderName
from app.sdk import LLMesh


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="llmesh",
        description="LLMesh multi-provider LLM router service and SDK runner.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    serve = subcommands.add_parser("serve", help="Run LLMesh as an HTTP service.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")

    chat = subcommands.add_parser("chat", help="Send one prompt through the router.")
    chat.add_argument("prompt")
    chat.add_argument("--max-tokens", type=int, default=500)
    chat.add_argument("--safe", action="store_true", help="Allow only local/safe providers.")
    _add_allowed_provider(chat)

    decide = subcommands.add_parser("decide", help="Return only the router decision.")
    decide.add_argument("prompt")
    decide.add_argument("--max-tokens", type=int, default=500)
    decide.add_argument("--safe", action="store_true")
    _add_allowed_provider(decide)

    routes = subcommands.add_parser("routes", help="Test and preview routing rules.")
    route_commands = routes.add_subparsers(dest="routes_command", required=True)

    route_test = route_commands.add_parser("test", help="Check prompts against expected providers.")
    route_test.add_argument("--config", help="Rules to test. Default: ROUTING_CONFIG_PATH.")
    route_test.add_argument("--tests", default="routing.tests.yaml")
    route_test.add_argument("--runs", type=_positive_int, default=1)
    route_test.add_argument("--concurrency", type=_positive_int, default=4)

    route_diff = route_commands.add_parser(
        "diff", help="Show which past requests would move under changed rules."
    )
    route_diff.add_argument("new_config", help="The changed routing YAML.")
    route_diff.add_argument("--base", help="Current rules. Default: ROUTING_CONFIG_PATH.")
    route_diff.add_argument("--limit", type=_positive_int, default=50, help="Logged requests.")
    route_diff.add_argument("--tests", help="Replay prompts from this tests file, not the log.")
    route_diff.add_argument("--max-moved", type=int, help="Exit 1 if more requests move.")
    route_diff.add_argument("--concurrency", type=_positive_int, default=4)

    args = parser.parse_args(argv)

    if args.command == "serve":
        if args.reload:
            uvicorn.run("app.main:app", host=args.host, port=args.port, reload=True)
            return
        # A real import, not a string, so PyInstaller bundles the HTTP app.
        from app.main import app as http_app

        uvicorn.run(http_app, host=args.host, port=args.port)
        return

    if args.command in ("chat", "decide"):
        command = _chat if args.command == "chat" else _decide
        try:
            result = asyncio.run(
                command(
                    args.prompt,
                    max_tokens=args.max_tokens,
                    safe=args.safe,
                    allowed_providers=args.allowed_provider or ["ollama"],
                )
            )
        except (OSError, RuntimeError, ValueError, httpx.HTTPError) as exc:
            parser.exit(2, f"llmesh: {str(exc) or type(exc).__name__}\n")
        print(result)
        return

    if args.command == "routes":
        command = _routes_test if args.routes_command == "test" else _routes_diff
        try:
            output, ok = asyncio.run(command(args))
        except (OSError, ValueError, asyncpg.PostgresError) as exc:
            parser.exit(2, f"llmesh: {exc}\n")
        print(output)
        if not ok:
            raise SystemExit(1)


def _add_allowed_provider(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--allowed-provider",
        action="append",
        choices=get_args(ProviderName),
        help="Provider that --safe may use. Repeat for more than one. Default: ollama.",
    )


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def _router(settings: Settings, path: str) -> RouterAgent:
    routing_yaml, routing_config = load_routing_config(path)
    return RouterAgent(settings=settings, routing_yaml=routing_yaml, routing_config=routing_config)


async def _routes_test(args: argparse.Namespace) -> tuple[str, bool]:
    settings = Settings()
    router = _router(settings, args.config or settings.routing_config_path)
    results = await run_route_tests(
        load_route_tests(args.tests),
        router.decide,
        router.routing_config,
        runs=args.runs,
        concurrency=args.concurrency,
    )
    return format_test_results(results), all(result.passed for result in results)


async def _routes_diff(args: argparse.Namespace) -> tuple[str, bool]:
    settings = Settings()
    before = _router(settings, args.base or settings.routing_config_path)
    after = _router(settings, args.new_config)
    if args.tests:
        cases = [ReplayCase(test.prompt, test.max_tokens) for test in load_route_tests(args.tests)]
    else:
        database = Database(settings.database_url)
        await database.connect()
        try:
            cases = cases_from_log(await database.decision_log(limit=args.limit, provider=None))
        finally:
            await database.close()
    if not cases:
        raise ValueError("the decision log is empty. Use --tests to replay a tests file.")

    diff = await diff_routes(
        cases,
        before.decide,
        after.decide,
        before.routing_config,
        after.routing_config,
        concurrency=args.concurrency,
    )
    too_many = args.max_moved is not None and diff.requests("moved") > args.max_moved
    return format_diff(diff), not too_many and not diff.requests("error")


async def _chat(
    prompt: str,
    *,
    max_tokens: int,
    safe: bool,
    allowed_providers: Sequence[str],
) -> str:
    try:
        async with LLMesh(
            settings=Settings(),
            safe=safe,
            allowed_providers=tuple(allowed_providers),
        ) as mesh:
            response = await mesh.chat(prompt, max_tokens=max_tokens)
    except SafeModeViolation as exc:
        return f"Safe mode blocked request: {exc}"
    return response.choices[0].message.content


async def _decide(
    prompt: str,
    *,
    max_tokens: int,
    safe: bool,
    allowed_providers: Sequence[str],
) -> str:
    try:
        async with LLMesh(
            settings=Settings(),
            safe=safe,
            allowed_providers=tuple(allowed_providers),
        ) as mesh:
            decision = await mesh.decide(prompt, max_tokens=max_tokens)
    except SafeModeViolation as exc:
        return json.dumps({"blocked": True, "reason": str(exc)}, indent=2)
    return json.dumps(decision.model_dump(), indent=2)


if __name__ == "__main__":
    main()
