# commandcode-http

Use a Command Code subscription (including the **Go plan**) as a normal
Hermes model provider — no ACP subprocess, no coding-agent harness.

## Why this exists

`commandcode-acp` drives the full Command Code CLI agent over ACP. That works
for some prompts but stalls on most real tasks: the agent uses its own tools,
asks questions, or ends its turn, and a `<tool_call>` steering prompt cannot
make a coding agent behave like a stateless chat model.

Go-plan accounts cannot reach `/provider/v1` (HTTP 403 `upgrade_required`).
The CLI's own `POST /v1/generate` gateway still works, and it speaks ordinary
SSE chat completions with native tool calls. This plugin exposes that wire as
a Hermes provider, so Hermes owns the tool loop, approvals and streaming.

## Install

The provider is discovered from a Hermes profile's plugin directory:

```
~/.hermes/profiles/<profile>/plugins/model-providers/commandcode-http/
```

Copy this directory there (the default home is `~/.hermes/plugins/...`).

## Authentication

Resolved in this order:

1. `COMMANDCODE_API_KEY`
2. `~/.commandcode/auth.json` (the file `cmd login` writes)
3. `~/.omp/agent/auth.json`, `~/.pi/agent/auth.json`

Accepted record shapes: `apiKey`, `commandcode`, `command-code`, and
`{"type": "oauth", "access": "..."}` / `{"type": "api", "key": "..."}`.

If you already ran `cmd login`, there is nothing else to configure.

## Use

```sh
hermes --provider commandcode -m 'deepseek/deepseek-v4-flash' -z 'Say OK'
```

Or pick it interactively with `/model` (provider `commandcode`). The model list
is fetched live from `/provider/v1/models`; the curated fallback list is used
when that request fails.

## Models

- IDs are **case-sensitive** on this gateway: `zai-org/GLM-5.3`,
  `Qwen/Qwen3.8-Flash`, `moonshotai/Kimi-K3.1-Pro`, `deepseek/deepseek-v4-flash`.
- Model availability depends on your plan. The catalog endpoint is not
  plan-filtered, so a model outside your plan fails at request time, e.g.
  `403 MODEL_NOT_IN_PLAN`. Hermes surfaces the provider message and falls back
  if a fallback provider is configured.
- Reasoning models are supported. `--reasoning <level>` is forwarded as
  `reasoning_effort`; prior-turn reasoning is replayed in the gateway's
  `{type: "reasoning", text}` shape (with the documented placeholder when an
  earlier turn has none).

## How it works

`POST https://api.commandcode.ai/v1/generate` with:

```
Authorization: Bearer <key>
Content-Type: application/json
Accept: text/event-stream
x-command-code-version: <installed CLI version>   # or COMMANDCODE_CLI_VERSION
x-cmd-zdr: 1                                       # only when CMD_ZDR=1
```

The request body carries the required `config` (working directory, date,
environment, git fields), `params` with messages/tools/system/max_tokens, and
always `stream: true`. The client parses the SSE stream and translates it into
the OpenAI client shape Hermes consumes:

- `text-delta` → `delta.content`
- `reasoning-*` → `delta.reasoning_content`
- `tool-input-*` / `tool-call` → `delta.tool_calls`
- `finish-step` / `finish` → finish reason + usage
- `abort` → completed turn
- body closes with no terminal → retryable truncation error

`stream=False` callers are served by draining the same stream and assembling a
single completion with real token usage.

## Environment

| Variable | Purpose |
| --- | --- |
| `COMMANDCODE_API_KEY` | Credential (wins over the auth files). |
| `COMMANDCODE_API_BASE` | Override the API root (default `https://api.commandcode.ai`). |
| `COMMANDCODE_CLI_VERSION` | Override the `x-command-code-version` value. |
| `CMD_ZDR` | `1` opts into zero data retention (`x-cmd-zdr: 1`). |

## Files

- `__init__.py` — provider profile, auth ladder, model discovery, error hook.
- `transport.py` — HTTP/SSE client and OpenAI-facade translation.
- `tests/test_transport.py` — conversion/SSE/usage tests (no network).

Run the tests without pytest:

```sh
python3 - <<'EOF'
import importlib.util
spec = importlib.util.spec_from_file_location("t", "tests/test_transport.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for name in sorted(n for n in dir(m) if n.startswith("test_")):
    getattr(m, name)()
print("ok")
EOF
```

## Notes

- This is an unofficial, community integration and is not affiliated with
  Command Code.
- `commandcode-acp` is unchanged and remains available as a separate provider.
