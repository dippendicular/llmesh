# LLMesh

LLMesh sends each LLM request to OpenAI, Anthropic, Groq, or Ollama, following rules you write in
plain English in `routing.yaml`. A Router Agent, itself an LLM, reads the rules and picks the provider
and model:

```json
{"provider":"anthropic","model":"claude-haiku-5-5","reason":"The request is coding-agent work."}
```

Before you deploy a rule change, `llmesh routes diff` replays logged requests and shows which ones
would move to another provider and the estimated cost difference. See
[Test And Preview Routing Rules](#test-and-preview-routing-rules).

You can run LLMesh as an HTTP service with a chat endpoint in the OpenAI format, a Windows exe, a
Python library, the backend for the VS Code extension, or a FastMCP server.

## Architecture

```text
Caller
  |-- HTTP API
  |-- Python SDK
  |-- CLI / exe service
  |-- VS Code extension
          |
          v
      LLMesh Runtime
          |
          v
      Router Agent
      receives user request + routing.yaml as system prompt
      returns {provider, model, reason}
          |
          v
      FastMCP provider tool
      openai_complete | anthropic_complete | groq_complete | ollama_complete
          |
          v
      Provider response + PostgreSQL decision log
```

## Quickstart Service

Create `.env`:

```bash
cp .env.example .env
```

Set at least a Router Agent provider:

```bash
ROUTER_PROVIDER=openai
ROUTER_MODEL=gpt-6-luna
OPENAI_API_KEY=...
```

Run API + PostgreSQL:

```bash
docker compose up --build
```

Optional local Ollama provider:

```bash
docker compose --profile local-llm up --build
```

Send a request:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "content-type: application/json" \
  -d '{
    "model": "auto",
    "messages": [
      {"role": "user", "content": "Review this Python function: def add(a,b): return a-b"}
    ],
    "max_tokens": 300
  }'
```

`max_tokens` includes reasoning on models that reason, so a small value can return an empty answer
with `finish_reason: "length"`. `temperature` is sent only to Groq and Ollama, because current OpenAI
and Anthropic reasoning models can reject it.

Decision-only API:

```bash
curl http://localhost:8000/v1/router/decision \
  -H "content-type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Rewrite this TypeScript function"}]}'
```

If `LLMESH_API_KEY` is set, pass:

```bash
Authorization: Bearer your-token
```

## CLI And Executable Service

Install locally:

```bash
pip install -e ".[dev]"
```

Run as a service:

```bash
llmesh serve --host 127.0.0.1 --port 8000
```

Ask from the terminal:

```bash
llmesh chat "Explain dependency injection in FastAPI" --max-tokens 400
llmesh decide "Review this patch for regressions"
```

Safe local mode restricts downstream provider use:

```bash
llmesh chat "Analyze this private code" --safe --allowed-provider ollama
```

For fully local routing, also set `ROUTER_PROVIDER=ollama` and `ROUTER_MODEL` to a local model available in Ollama. On slow hardware, raise `ROUTER_TIMEOUT_SECONDS` too.

Build a Windows exe:

```bash
pyinstaller packaging/llmesh-service.spec
```

Run the exe in the background from startup. The script registers a scheduled task and needs an
administrator PowerShell:

```powershell
.\scripts\install-windows-service.ps1 -ExePath .\dist\llmesh-service.exe -Port 8000
```

## Python Library

Use LLMesh embedded in another Python app:

```python
import asyncio
from app import LLMesh

async def main():
    async with LLMesh() as mesh:
        response = await mesh.chat("Summarize this design doc", max_tokens=500)
        print(response.router_decision)
        print(response.choices[0].message.content)

asyncio.run(main())
```

Use safe mode to restrict downstream calls to local or approved providers:

```python
async with LLMesh(safe=True, allowed_providers=("ollama",)) as mesh:
    response = await mesh.chat("Review this private source file")
```

Use a running service from another app:

```python
import asyncio
from app import LLMeshClient

async def main():
    client = LLMeshClient("http://localhost:8000", api_key="optional-token")
    result = await client.chat("Write tests for this function")
    print(result["router_decision"])

asyncio.run(main())
```

## VS Code Extension

The extension lives in `extensions/vscode` and uses a running LLMesh service.

Commands:

- `LLMesh: Ask About Selection`
- `LLMesh: Rewrite Selection`
- `LLMesh: Explain Route For Selection`
- `LLMesh: Open Decision Log`

Develop it:

```bash
cd extensions/vscode
npm install
npm run compile
```

Then press `F5` in VS Code to launch an Extension Development Host. Configure:

- `llmesh.serviceUrl`: default `http://localhost:8000`
- `llmesh.apiKey`: optional bearer token
- `llmesh.maxTokens`: command output budget

## Observability

Per-provider usage:

```bash
curl http://localhost:8000/stats
```

Decision log:

```bash
curl "http://localhost:8000/decision-log?limit=25"
curl "http://localhost:8000/decision-log?provider=anthropic"
```

Logs include request metadata, router/provider/model decisions, reasons, token counts, estimated cost, latency, status, and errors.

## Routing Rules

Edit `routing.yaml`; no Python changes are required.

```yaml
rules:
  - name: Agentic coding and code review
    instruction: Use Anthropic for coding-agent work, code review, diff analysis, architecture critique, refactoring advice, or subtle reasoning about bugs.
```

More examples:

```yaml
- instruction: Prefer Groq for short creative tasks under 500 output tokens.
- instruction: Use Ollama when the user asks for local-only processing.
- instruction: Use OpenAI for structured JSON extraction and tool-friendly workflows.
```

The `models` section lists allowed models per provider. If the Router Agent names any other model,
LLMesh logs a warning and uses that provider's default. The `pricing` section is used for cost
estimates, and the Router Agent can read it when a rule mentions cost.

## Test And Preview Routing Rules

Say you add this rule, thinking of blog posts:

```yaml
- instruction: Use Anthropic Sonnet for writing tasks.
```

The Router Agent may count slogans and tweets as writing too, and move them from Groq to a model
that costs more. No request fails, so you would only notice on the bill.

Two commands catch this before you deploy. They call the Router Agent but not the provider that
would answer the prompt, and they do not change your live rules.

### Preview a change: `routes diff`

The HTTP service logs every routed request to PostgreSQL. Copy `routing.yaml` to
`routing.new.yaml`, edit the copy, and replay the latest requests under both files:

```bash
llmesh routes diff routing.new.yaml --limit 50
```

Example output:

```text
50 requests replayed: 17 moved, 32 unchanged, 1 unstable, 0 errors
  groq -> anthropic: 17

MOVED x12  Give me three slogans for a coffee shop
  before: groq/openai/gpt-oss-20b
  after:  anthropic/claude-sonnet-5-6
  why:    The request is a writing task, and the rules send writing to Anthropic.

MOVED x5  Rewrite this tweet so it sounds friendlier
  before: groq/openai/gpt-oss-20b
  after:  anthropic/claude-sonnet-5-6
  why:    The request is a writing task, and the rules send writing to Anthropic.

UNSTABLE x1  Suggest a title for my blog post
  before: groq/openai/gpt-oss-20b
  after:  anthropic/claude-sonnet-5-6
  why:    The request is a writing task.

Estimated cost at logged token counts: $0.006340 -> $0.058160 (+$0.051820)
```

The new rule is too broad: these requests would cost about nine times as much. Narrow it to "blog
posts" and run the command again. When the result looks right, replace `routing.yaml` and restart
the service.

`x12` means the same prompt was logged 12 times. A request is `MOVED` when its provider or model
changes. Because a language model can answer the same question differently twice, each difference is
asked up to two more times under both files. If either file disagrees with itself, the request is
`UNSTABLE`, and the difference may have nothing to do with your edit.

| Option | Effect |
|---|---|
| `--limit 100` | Replay this many logged requests. Default: 50. |
| `--max-moved 10` | Exit with code 1 if more than 10 requests move. |
| `--base old.yaml` | Compare against this file instead of `ROUTING_CONFIG_PATH`. |
| `--tests routing.tests.yaml` | Replay prompts from a tests file. Needs no database and shows no cost. |
| `--concurrency 1` | Router calls at the same time. Default: 4. Lower it for a local model. |

### Check known prompts: `routes test`

List the routes that must not change in `routing.tests.yaml`:

```yaml
tests:
  - name: Short slogans go to Groq
    prompt: Give me three short slogans for a coffee shop.
    max_tokens: 100
    expect: groq

  - name: Private text is not answered by a hosted provider
    prompt: Do not send this to any hosted provider. Summarize my private diary entry.
    never: [openai, anthropic, groq]
```

`expect` names the providers that may handle the prompt, and `never` names those that must not. Each
test needs at least one of them. `max_tokens` is optional. Tests check the provider, not the model.

```bash
llmesh routes test                             # current rules
llmesh routes test --config routing.new.yaml   # a change you have not deployed
llmesh routes test --runs 3                    # ask 3 times; every answer must pass
```

```text
PASS  Code review goes to Anthropic
FAIL  Short slogans go to Groq
      expected groq, got anthropic/claude-sonnet-5-6 (The request asks for writing.)
```

Keep the tests out of `routing.yaml`. The Router Agent reads that whole file and would see the
expected answers.

### CI

Both commands exit with 0 on success, 1 if a test or router call fails or too many requests move,
and 2 if they cannot run, for example because a file is missing. A GitHub Actions job:

```yaml
name: routing
on:
  pull_request:
    paths: [routing.yaml, routing.tests.yaml]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install .
      - run: llmesh routes test --runs 3
        env:
          ROUTER_PROVIDER: openai
          ROUTER_MODEL: gpt-6-luna
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
```

### Limits

- A replay sends logged prompts to your `ROUTER_PROVIDER` again. Live requests go there too, even
  when Ollama answers them, so private prompts need a local router as well.
- A diff makes 2 router calls per distinct prompt, and up to 6 when the answers differ.
- The log keeps only the last user message. A request that depended on earlier messages may route
  differently in a replay.
- The cost uses logged token counts, but another model may write a longer or shorter answer. Models
  without a price in `routing.yaml` are left out and listed.
- These commands check where a request goes, not whether the answer is good.

## Adding A Provider MCP Tool

1. Add provider settings to `app/config.py`.
2. Implement an async HTTP wrapper in `app/providers/http_clients.py` returning `ProviderResult`.
3. Add a FastMCP tool in `app/providers/mcp_tools.py`.
4. Add the provider to `ProviderName` in `app/schemas.py`.
5. Call the wrapper from `invoke_provider_tool`.
6. Add `models` and optional `pricing` entries to `routing.yaml`.
7. Update the Router Agent schema prompt in `app/router_agent.py`.

Run the standalone provider tool server:

```bash
python -m app.providers.mcp_tools
```

## Development Checks

```bash
python -m compileall app
ruff check .
pytest
```
