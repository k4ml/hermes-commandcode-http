# commandcode-http

Use a Command Code subscription as a normal Hermes model provider through the
**Provider API** (`/provider/v1/chat/completions`), with the legacy
`/v1/generate` gateway as a fallback.

## Why this exists

`commandcode-acp` drives the full Command Code CLI agent over ACP. That works
for some prompts but stalls on most real tasks: the agent uses its own tools,
asks questions, or ends its turn, and a `<tool_call>` steering prompt cannot
make a coding agent behave like a stateless chat model.

This provider calls the API directly, so Hermes owns the tool loop, approvals
and streaming.

## Plan requirements

- **GOAT / Pro / Max:** Provider API access is included for the models your
  plan covers. This provider uses it first.
- **Go ($1 plan):** Command Code now restricts Go to the official harnesses
  (CLI, desktop app, VS Code extension). Direct API calls are refused with a
  `403` explaining that only the harness may be used. Use `commandcode-acp`
  instead on Go.
- Model coverage is still plan-dependent. Claude models are Pro+ / extra usage;
  `403 MODEL_NOT_IN_PLAN` is reported with that message.

## Install

The provider is discovered from a Hermes profile's plugin directory:

```
~/.hermes/profiles/<profile>/plugins/model-providers/commandcode-http/
```

Copy this directory there (the default home is `~/.hermes/plugins/...`). A
running Hermes process picks it up on the next provider lookup; no restart is
required.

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

## Transport selection

The client tries the Provider API first:

```
POST https://api.commandcode.ai/provider/v1/chat/completions
```

This is the standard OpenAI chat-completions dialect: OpenAI-shaped messages,
tools, SSE `data:` chunks, `reasoning_content` deltas, and a usage chunk.

It falls back to the legacy gateway when the Provider API is unavailable for
the account:

```
POST https://api.commandcode.ai/v1/generate
```

Fallback triggers on `403 upgrade_required` / "Provider API" refusals and on a
`404` for the newer endpoint. Once a fallback happens, the client stays on the
legacy route for that session. `403 MODEL_NOT_IN_PLAN` is not a transport
problem and is surfaced as-is.

The legacy path sends the CLI-style body (required `config`, `params`, always
`stream: true`) and translates its `text-delta` / `reasoning-*` /
`tool-input-*` / `tool-call` / `finish` events into the same OpenAI facade.

`stream=False` callers are served by draining the stream and assembling a
single completion with real token usage.

## Environment

| Variable | Purpose |
| --- | --- |
| `COMMANDCODE_API_KEY` | Credential (wins over the auth files). |
| `COMMANDCODE_API_BASE` | Override the API root (default `https://api.commandcode.ai`). |
| `COMMANDCODE_CLI_VERSION` | Override `x-command-code-version` (legacy path). |
| `COMMANDCODE_FORCE_LEGACY` | `1` skips the Provider API and uses `/v1/generate`. |
| `CMD_ZDR` | `1` opts into zero data retention (`x-cmd-zdr: 1`). |

## Models and reasoning

- IDs are **case-sensitive**: `zai-org/GLM-5.3`, `Qwen/Qwen3.8-Flash`,
  `moonshotai/Kimi-K3.1-Pro`, `deepseek/deepseek-v4-flash`.
- `--reasoning <level>` is forwarded as `reasoning_effort`.
- Prior-turn reasoning is replayed as `reasoning_content` on the Provider API
  and as `{type: "reasoning", text}` on the legacy gateway. A missing value on
  a reasoning-capable model gets a placeholder rather than being dropped.

## Files

- `__init__.py` — provider profile, auth ladder, model discovery, error hook.
- `transport.py` — Provider API + legacy clients and the OpenAI facade.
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
- `commandcode-acp` is unchanged and remains available as a separate provider
  (and is the supported route on the Go plan).
