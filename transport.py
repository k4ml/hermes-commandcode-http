"""Command Code Go-plan HTTP transport.

Speaks the legacy ``POST /v1/generate`` SSE gateway the CLI uses when the
Provider API is unavailable to the account's plan, and exposes it through the
OpenAI-client facade Hermes consumes: ``client.chat.completions.create(...)``.

The gateway is stateless: Hermes owns the tool loop, so ``tool-call`` events
come back as ordinary OpenAI tool-call deltas instead of agent turns.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import re
import shutil
import subprocess
from datetime import date
from types import SimpleNamespace
from typing import Any, Iterable, Iterator, Optional

import httpx

DEFAULT_API_BASE = "https://api.commandcode.ai"
DEFAULT_CLI_VERSION = "1.96.1"
DEFAULT_MAX_TOKENS = 64_000
PLACEHOLDER_REASONING = "(no reasoning recorded for this earlier turn)"
_REASONING_HINTS = ("deepseek", "glm", "qwen", "claude", "kimi", "thinking", "reason")
_RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})


class CommandCodeError(Exception):
    """Failure shaped so Hermes' retry classifier can read status and body."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        body: Optional[dict[str, Any]] = None,
        raw_text: str = "",
        headers: Optional[dict[str, str]] = None,
    ) -> None:
        self.status_code = status_code
        self.body = body if isinstance(body, dict) else {"error": {"message": message}}
        self.raw_text = raw_text or message
        self.response = SimpleNamespace(headers=dict(headers or {}))
        self.isRetryable = status_code in _RETRYABLE_STATUSES
        super().__init__(message)


def api_root(base_url: str = "") -> str:
    root = (os.getenv("COMMANDCODE_API_BASE", "") or "").strip() or (base_url or "").strip()
    if not root or root.startswith(("acp://", "acp+tcp://")):
        root = DEFAULT_API_BASE
    root = root.rstrip("/")
    for suffix in ("/provider/v1", "/provider", "/v1"):
        if root.endswith(suffix):
            root = root[: -len(suffix)]
            break
    return (root or DEFAULT_API_BASE).rstrip("/")


_cli_version_cache: Optional[str] = None


def cli_version() -> str:
    """Version the gateway's ``x-command-code-version`` gate checks."""
    global _cli_version_cache
    if _cli_version_cache:
        return _cli_version_cache
    version = (os.getenv("COMMANDCODE_CLI_VERSION", "") or "").strip()
    if not version:
        for name in ("cmd", "cmdc", "command-code", "commandcode"):
            exe = shutil.which(name)
            if not exe:
                continue
            try:
                out = subprocess.run(
                    [exe, "--version"], capture_output=True, text=True, timeout=3
                )
                match = re.search(r"\d+\.\d+\.\d+", f"{out.stdout or ''}{out.stderr or ''}")
                if match:
                    version = match.group(0)
                    break
            except Exception:
                continue
    _cli_version_cache = version or DEFAULT_CLI_VERSION
    return _cli_version_cache


def _client_timeout(timeout: Any = None) -> Any:
    if isinstance(timeout, httpx.Timeout):
        return timeout
    if isinstance(timeout, (int, float)) and timeout > 0:
        return httpx.Timeout(connect=15.0, read=float(timeout), write=30.0, pool=30.0)
    return httpx.Timeout(connect=15.0, read=1200.0, write=30.0, pool=30.0)


def _is_reasoning_model(model: str) -> bool:
    lowered = str(model or "").lower()
    return any(hint in lowered for hint in _REASONING_HINTS)


def _text_parts(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    parts: list[dict[str, Any]] = []
    if not isinstance(content, list):
        return parts
    for part in content:
        if isinstance(part, str):
            if part:
                parts.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            continue
        ptype = str(part.get("type") or "")
        if ptype in ("text", "input_text", "output_text"):
            text = part.get("text")
            if isinstance(text, str) and text:
                parts.append({"type": "text", "text": text})
            continue
        if ptype in ("image_url", "input_image", "image"):
            url = part.get("image_url")
            if isinstance(url, dict):
                url = url.get("url")
            if not isinstance(url, str):
                url = part.get("url") or part.get("image")
            if isinstance(url, str) and url.startswith("data:"):
                mime, _, _payload = url[5:].partition(";base64,")
                parts.append({"type": "image", "image": url, "mimeType": mime or "image/png"})
            continue
        text = part.get("text")
        if isinstance(text, str) and text:
            parts.append({"type": "text", "text": text})
    return parts


def _tool_call_parts(tool_calls: Any) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for call in tool_calls or []:
        if isinstance(call, dict):
            function = call.get("function") or {}
            name = function.get("name") if isinstance(function, dict) else None
            arguments = function.get("arguments") if isinstance(function, dict) else None
            call_id = call.get("id")
        else:
            function = getattr(call, "function", None)
            name = getattr(function, "name", None)
            arguments = getattr(function, "arguments", None)
            call_id = getattr(call, "id", None)
        if not isinstance(name, str) or not name:
            continue
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except Exception:
                arguments = {"raw": arguments}
        elif arguments is None:
            arguments = {}
        elif not isinstance(arguments, dict):
            arguments = {"value": arguments}
        parts.append(
            {"type": "tool-call", "toolCallId": call_id, "toolName": name, "input": arguments}
        )
    return parts


def _assistant_parts(message: dict[str, Any], model: str) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = [
        part for part in _text_parts(message.get("content")) if part.get("type") == "text"
    ]
    parts.extend(_tool_call_parts(message.get("tool_calls")))
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        parts.append({"type": "reasoning", "text": reasoning})
    elif parts and _is_reasoning_model(model):
        parts.append({"type": "reasoning", "text": PLACEHOLDER_REASONING})
    return parts


def _flatten_tool_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(
        part["text"] for part in _text_parts(content) if isinstance(part.get("text"), str)
    )


def split_system_messages(messages: Iterable[Any]) -> tuple[str, list[Any]]:
    system: list[str] = []
    rest: list[Any] = []
    for message in messages or []:
        role = str(message.get("role") or "").lower() if isinstance(message, dict) else ""
        if role in ("system", "developer", "context"):
            texts = [
                part["text"]
                for part in _text_parts(message.get("content"))
                if isinstance(part.get("text"), str)
            ]
            if texts:
                system.append("\n".join(texts))
            continue
        rest.append(message)
    return "\n\n".join(system), rest


def to_wire_messages(messages: Iterable[Any], model: str) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = []
    tool_names: dict[str, str] = {}
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "").lower()
        if role == "assistant":
            parts = _assistant_parts(message, model)
            for part in parts:
                if part.get("type") == "tool-call":
                    tool_names[part.get("toolCallId")] = part.get("toolName")
            wire.append({"role": "assistant", "content": parts})
            continue
        if role == "tool":
            call_id = message.get("tool_call_id") or message.get("toolCallId")
            result = {
                "type": "tool-result",
                "toolCallId": call_id,
                "toolName": tool_names.get(call_id, "unknown"),
                "output": {"type": "text", "value": _flatten_tool_content(message.get("content"))},
            }
            if wire and wire[-1].get("role") == "tool":
                wire[-1]["content"].append(result)
            else:
                wire.append({"role": "tool", "content": [result]})
            continue
        parts = _text_parts(message.get("content"))
        if parts:
            wire.append({"role": "user", "content": parts})
    return wire


def to_wire_tools(tools: Any) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        if str(tool.get("type") or "") == "function" and isinstance(tool.get("function"), dict):
            tool = tool["function"]
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            continue
        schema = tool.get("parameters") or tool.get("input_schema") or {
            "type": "object",
            "properties": {},
        }
        wire.append(
            {"name": name, "description": str(tool.get("description") or ""), "input_schema": schema}
        )
    return wire


def map_finish_reason(reason: Any) -> str:
    lowered = str(reason or "").strip().lower().replace("-", "_")
    if lowered in ("tool_use", "tool_calls", "tool_call", "function_call"):
        return "tool_calls"
    if lowered in ("length", "max_tokens", "max_output_tokens", "model_context_window_exceeded"):
        return "length"
    if lowered == "error":
        return "error"
    return "stop"


def usage_namespace(usage: Any) -> Any:
    if not isinstance(usage, dict):
        return None
    input_details = usage.get("inputTokenDetails") or {}
    output_details = usage.get("outputTokenDetails") or {}
    input_tokens = int(usage.get("inputTokens") or 0)
    output_tokens = int(usage.get("outputTokens") or 0)
    return SimpleNamespace(
        prompt_tokens=input_tokens,
        completion_tokens=output_tokens,
        total_tokens=int(usage.get("totalTokens") or input_tokens + output_tokens),
        prompt_tokens_details=SimpleNamespace(
            cached_tokens=int(input_details.get("cacheReadTokens") or 0)
        ),
        completion_tokens_details=SimpleNamespace(
            reasoning_tokens=int(
                output_details.get("reasoningTokens") or usage.get("reasoningTokens") or 0
            )
        ),
    )


def zero_usage() -> Any:
    return SimpleNamespace(
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
    )


def openai_usage_namespace(usage: Any) -> Any:
    if not isinstance(usage, dict):
        return None
    prompt_details = usage.get("prompt_tokens_details") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    return SimpleNamespace(
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        total_tokens=int(usage.get("total_tokens") or 0),
        prompt_tokens_details=SimpleNamespace(
            cached_tokens=int(prompt_details.get("cached_tokens") or 0)
        ),
        completion_tokens_details=SimpleNamespace(
            reasoning_tokens=int(completion_details.get("reasoning_tokens") or 0)
        ),
    )


def provider_messages(messages: Iterable[Any], model: str) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        entry = dict(message)
        if str(entry.get("role") or "").lower() == "assistant":
            reasoning = entry.get("reasoning_content") or entry.get("reasoning")
            if isinstance(reasoning, str) and reasoning.strip():
                entry["reasoning_content"] = reasoning
            elif _is_reasoning_model(model):
                entry["reasoning_content"] = PLACEHOLDER_REASONING
            entry.pop("reasoning", None)
            entry.pop("reasoning_details", None)
        wire.append(entry)
    return wire


def openai_tools(tools: Any) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        if "function" in tool or str(tool.get("type") or "") == "function":
            wire.append(tool)
            continue
        name = tool.get("name")
        if isinstance(name, str) and name:
            wire.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": str(tool.get("description") or ""),
                        "parameters": tool.get("input_schema")
                        or tool.get("parameters")
                        or {"type": "object", "properties": {}},
                    },
                }
            )
    return wire


def openai_tool_deltas(raw: Any) -> list[Any] | None:
    deltas: list[Any] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        function = item.get("function") or {}
        try:
            index = int(item.get("index") or 0)
        except Exception:
            index = 0
        deltas.append(
            SimpleNamespace(
                index=index,
                id=item.get("id"),
                type=item.get("type") or "function",
                function=SimpleNamespace(
                    name=function.get("name"), arguments=function.get("arguments")
                ),
            )
        )
    return deltas or None


def iter_sse_events(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    for line in lines:
        text = str(line or "").strip()
        if not text or text == "[DONE]":
            continue
        if text.startswith("data:"):
            text = text[len("data:") :].strip()
        if not text.startswith("{"):
            continue
        try:
            event = json.loads(text)
        except Exception:
            continue
        if isinstance(event, dict):
            yield event


def _config() -> dict[str, Any]:
    cwd = os.getcwd()
    return {
        "workingDir": cwd,
        "date": date.today().isoformat(),
        "environment": platform.system().lower() or "linux",
        "structure": [],
        "isGitRepo": os.path.isdir(os.path.join(cwd, ".git")),
        "currentBranch": "",
        "mainBranch": "",
        "gitStatus": "",
        "recentCommits": [],
    }


def _delta_chunk(
    model: str,
    *,
    content: Optional[str] = None,
    reasoning: Optional[str] = None,
    tool_calls: Optional[list[Any]] = None,
    finish_reason: Optional[str] = None,
) -> SimpleNamespace:
    delta = SimpleNamespace(
        role="assistant",
        content=content,
        tool_calls=tool_calls,
        reasoning_content=reasoning,
        reasoning=reasoning,
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(index=0, delta=delta, finish_reason=finish_reason)],
        model=model,
        usage=None,
    )


class CommandCodeClient:
    """OpenAI-SDK-compatible facade over Command Code's legacy ``/v1/generate``."""

    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "",
        default_headers: Optional[dict[str, str]] = None,
        timeout: Any = None,
        http_client: Optional[httpx.Client] = None,
        **_: Any,
    ) -> None:
        if not (api_key or "").strip():
            raise RuntimeError(
                "Command Code needs a credential. Run `cmd login` or set COMMANDCODE_API_KEY."
            )
        self.api_key = api_key
        self._root = api_root(base_url)
        self._default_headers = dict(default_headers or {})
        self._timeout = _client_timeout(timeout)
        self.is_closed = False
        self._legacy_only = os.getenv("COMMANDCODE_FORCE_LEGACY") == "1"
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self._http = http_client or httpx.Client(timeout=self._timeout)

    def close(self) -> None:
        self.is_closed = True
        with contextlib.suppress(Exception):
            self._http.close()

    def cancel(self) -> None:
        self.close()

    def __enter__(self) -> "CommandCodeClient":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
            **self._default_headers,
            "Authorization": f"Bearer {self.api_key}",
            "x-command-code-version": cli_version(),
        }
        if os.getenv("CMD_ZDR") == "1":
            headers["x-cmd-zdr"] = "1"
        return headers

    def _body(
        self,
        *,
        model: str,
        messages: Any,
        tools: Any,
        temperature: Optional[float],
        max_tokens: Optional[int],
        reasoning_effort: Optional[str],
    ) -> dict[str, Any]:
        system, rest = split_system_messages(messages or [])
        params: dict[str, Any] = {
            "model": model,
            "messages": to_wire_messages(rest, model),
            "tools": to_wire_tools(tools),
            "system": system or "You are a helpful assistant.",
            "max_tokens": int(max_tokens or DEFAULT_MAX_TOKENS),
            "stream": True,
        }
        if temperature is not None:
            params["temperature"] = temperature
        if isinstance(reasoning_effort, str) and reasoning_effort.strip():
            params["reasoning_effort"] = reasoning_effort.strip()
        return {
            "config": _config(),
            "memory": None,
            "taste": None,
            "skills": None,
            "permissionMode": "standard",
            "params": params,
        }

    def _provider_body(
        self,
        *,
        model: str,
        messages: Any,
        tools: Any,
        tool_choice: Any,
        temperature: Optional[float],
        max_tokens: Optional[int],
        reasoning_effort: Optional[str],
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": provider_messages(messages or [], model),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        wire_tools = openai_tools(tools)
        if wire_tools:
            body["tools"] = wire_tools
        if tool_choice not in (None, ""):
            body["tool_choice"] = tool_choice
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens:
            body["max_tokens"] = int(max_tokens)
        if isinstance(reasoning_effort, str) and reasoning_effort.strip():
            body["reasoning_effort"] = reasoning_effort.strip()
        return body

    def _http_error(self, response: httpx.Response, raw: str) -> CommandCodeError:
        try:
            body = json.loads(raw)
        except Exception:
            body = {"error": {"message": raw[:2000] or f"HTTP {response.status_code}"}}
        message = ""
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                message = str(error.get("message") or error.get("code") or "")
            elif isinstance(error, str):
                message = error
        message = message or str(body.get("message") or "") or f"HTTP {response.status_code}"
        return CommandCodeError(
            message,
            status_code=response.status_code,
            body=body if isinstance(body, dict) else None,
            raw_text=raw,
            headers=dict(response.headers),
        )

    def create(
        self,
        *,
        model: Optional[str] = None,
        messages: Any = None,
        stream: bool = False,
        tools: Any = None,
        tool_choice: Any = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_completion_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        extra_body: Optional[dict[str, Any]] = None,
        timeout: Any = None,
        **_: Any,
    ) -> Any:
        model = model or "deepseek/deepseek-v4-flash"
        extra = extra_body if isinstance(extra_body, dict) else {}
        effort = reasoning_effort or extra.get("reasoning_effort")
        budget = max_tokens or max_completion_tokens or extra.get("max_output_tokens")
        provider_body = self._provider_body(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            max_tokens=budget,
            reasoning_effort=effort if isinstance(effort, str) else None,
        )
        legacy_body = self._body(
            model=model,
            messages=messages,
            tools=tools,
            temperature=temperature,
            max_tokens=budget,
            reasoning_effort=effort if isinstance(effort, str) else None,
        )
        if stream:
            return self._stream(model, provider_body, legacy_body, timeout)
        return self._complete(model, provider_body, legacy_body, timeout)

    @staticmethod
    def _fallback_allowed(exc: CommandCodeError) -> bool:
        if exc.status_code == 404:
            return True
        if exc.status_code != 403:
            return False
        detail = f"{exc} {json.dumps(exc.body or {})}".lower()
        return any(
            marker in detail
            for marker in (
                "upgrade_required",
                "provider api",
                "command code harness",
                "not allowed",
            )
        )

    def _stream(
        self,
        model: str,
        provider_body: dict[str, Any],
        legacy_body: dict[str, Any],
        timeout: Any = None,
    ) -> Iterator[SimpleNamespace]:
        if not self._legacy_only:
            emitted = False
            try:
                for chunk in self._iter_stream_provider(model, provider_body, timeout):
                    emitted = True
                    yield chunk
                return
            except CommandCodeError as exc:
                if emitted or not self._fallback_allowed(exc):
                    raise
                self._legacy_only = True
        yield from self._iter_stream_legacy(model, legacy_body, timeout)

    def _iter_stream_provider(
        self, model: str, body: dict[str, Any], timeout: Any = None
    ) -> Iterator[SimpleNamespace]:
        url = f"{self._root}/provider/v1/chat/completions"
        request_timeout = _client_timeout(timeout) if timeout is not None else self._timeout
        try:
            with self._http.stream(
                "POST", url, json=body, headers=self._headers(), timeout=request_timeout
            ) as response:
                if response.status_code >= 400:
                    raw = response.read().decode("utf-8", errors="replace")
                    raise self._http_error(response, raw)
                usage: Any = None
                finish: Optional[str] = None
                for event in iter_sse_events(response.iter_lines()):
                    error = event.get("error")
                    if isinstance(error, dict) and not event.get("choices"):
                        status = error.get("status") or error.get("statusCode")
                        raise CommandCodeError(
                            str(error.get("message") or error.get("code") or "stream error"),
                            status_code=status if isinstance(status, int) else None,
                            body={"error": error},
                            raw_text=json.dumps(event),
                        )
                    if isinstance(event.get("usage"), dict):
                        usage = event["usage"]
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0] if isinstance(choices[0], dict) else {}
                    delta = choice.get("delta") or {}
                    raw_finish = choice.get("finish_reason")
                    if raw_finish:
                        finish = map_finish_reason(raw_finish)
                    content = delta.get("content")
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    tool_calls = openai_tool_deltas(delta.get("tool_calls"))
                    if not (content or reasoning or tool_calls or raw_finish):
                        continue
                    yield SimpleNamespace(
                        id=event.get("id"),
                        model=event.get("model") or model,
                        choices=[
                            SimpleNamespace(
                                index=int(choice.get("index") or 0),
                                delta=SimpleNamespace(
                                    role="assistant",
                                    content=content or None,
                                    reasoning_content=reasoning or None,
                                    reasoning=reasoning or None,
                                    tool_calls=tool_calls,
                                ),
                                finish_reason=map_finish_reason(raw_finish) if raw_finish else None,
                            )
                        ],
                        usage=None,
                    )
                if finish is not None or usage is not None:
                    yield SimpleNamespace(
                        choices=[], model=model, usage=openai_usage_namespace(usage)
                    )
                    return
                raise CommandCodeError(
                    "Command Code stream ended without a terminal event.",
                    status_code=502,
                    body={"error": {"message": "truncated stream", "code": "truncated_stream"}},
                )
        except httpx.HTTPError as exc:
            raise CommandCodeError(
                f"Command Code request failed: {exc}",
                status_code=503,
                body={"error": {"message": str(exc), "code": "transport_error"}},
            ) from exc

    def _iter_stream_legacy(
        self, model: str, body: dict[str, Any], timeout: Any = None
    ) -> Iterator[SimpleNamespace]:
        url = f"{self._root}/v1/generate"
        request_timeout = _client_timeout(timeout) if timeout is not None else self._timeout
        try:
            with self._http.stream(
                "POST", url, json=body, headers=self._headers(), timeout=request_timeout
            ) as response:
                if response.status_code >= 400:
                    raw = response.read().decode("utf-8", errors="replace")
                    raise self._http_error(response, raw)
                pending: dict[str, dict[str, str]] = {}
                emitted: set[str] = set()
                tool_index = 0
                usage: Any = None
                finish: Optional[str] = None
                aborted = False
                for event in iter_sse_events(response.iter_lines()):
                    kind = str(event.get("type") or "")
                    if kind == "text-delta":
                        text = event.get("text")
                        if isinstance(text, str) and text:
                            yield _delta_chunk(model, content=text)
                    elif kind in ("reasoning-delta", "reasoning"):
                        text = event.get("text") or event.get("delta")
                        if isinstance(text, str) and text:
                            yield _delta_chunk(model, reasoning=text)
                    elif kind == "tool-input-start":
                        call_id = str(event.get("id") or "")
                        pending[call_id] = {
                            "name": str(event.get("toolName") or ""),
                            "arguments": "",
                        }
                    elif kind == "tool-input-delta":
                        call_id = str(event.get("id") or "")
                        entry = pending.get(call_id)
                        if entry is not None:
                            entry["arguments"] += str(event.get("delta") or "")
                    elif kind == "tool-input-end":
                        call_id = str(event.get("id") or "")
                        entry = pending.get(call_id)
                        if entry is not None and call_id not in emitted:
                            emitted.add(call_id)
                            yield _delta_chunk(
                                model,
                                tool_calls=[
                                    SimpleNamespace(
                                        index=tool_index,
                                        id=call_id,
                                        type="function",
                                        function=SimpleNamespace(
                                            name=entry["name"], arguments=entry["arguments"] or "{}"
                                        ),
                                    )
                                ],
                            )
                            tool_index += 1
                    elif kind == "tool-call":
                        call_id = str(event.get("toolCallId") or "")
                        if call_id in emitted:
                            continue
                        emitted.add(call_id)
                        arguments = event.get("input")
                        if not isinstance(arguments, str):
                            try:
                                arguments = json.dumps(arguments if arguments is not None else {})
                            except Exception:
                                arguments = "{}"
                        yield _delta_chunk(
                            model,
                            tool_calls=[
                                SimpleNamespace(
                                    index=tool_index,
                                    id=call_id,
                                    type="function",
                                    function=SimpleNamespace(
                                        name=str(event.get("toolName") or ""),
                                        arguments=arguments,
                                    ),
                                )
                            ],
                        )
                        tool_index += 1
                    elif kind == "finish-step":
                        usage = event.get("usage") or usage
                        finish = map_finish_reason(event.get("finishReason") or finish)
                    elif kind == "finish":
                        usage = event.get("totalUsage") or usage
                        finish = map_finish_reason(event.get("finishReason") or finish)
                        break
                    elif kind == "abort":
                        aborted = True
                        finish = finish or "stop"
                        break
                    elif kind == "error":
                        error = event.get("error") if isinstance(event.get("error"), dict) else event
                        message = str(
                            (error or {}).get("message") or (error or {}).get("code") or "stream error"
                        )
                        status = (error or {}).get("status") or (error or {}).get("statusCode")
                        raise CommandCodeError(
                            message,
                            status_code=status if isinstance(status, int) else None,
                            body={"error": error} if isinstance(error, dict) else None,
                            raw_text=json.dumps(event),
                        )
                if finish is not None or aborted or usage is not None:
                    if finish is not None:
                        yield _delta_chunk(model, finish_reason=finish)
                    yield SimpleNamespace(
                        choices=[], model=model, usage=usage_namespace(usage)
                    )
                    return
                raise CommandCodeError(
                    "Command Code stream ended without a terminal event.",
                    status_code=502,
                    body={"error": {"message": "truncated stream", "code": "truncated_stream"}},
                )
        except httpx.HTTPError as exc:
            raise CommandCodeError(
                f"Command Code request failed: {exc}",
                status_code=503,
                body={"error": {"message": str(exc), "code": "transport_error"}},
            ) from exc

    def _complete(
        self,
        model: str,
        provider_body: dict[str, Any],
        legacy_body: dict[str, Any],
        timeout: Any = None,
    ) -> Any:
        content: list[str] = []
        reasoning: list[str] = []
        tool_calls: dict[int, dict[str, str]] = {}
        finish: Optional[str] = None
        usage: Any = None
        for chunk in self._stream(model, provider_body, legacy_body, timeout):
            if not getattr(chunk, "choices", None):
                usage = getattr(chunk, "usage", None) or usage
                continue
            choice = chunk.choices[0]
            finish = getattr(choice, "finish_reason", None) or finish
            delta = choice.delta
            if getattr(delta, "content", None):
                content.append(delta.content)
            text_reasoning = getattr(delta, "reasoning_content", None) or getattr(
                delta, "reasoning", None
            )
            if text_reasoning:
                reasoning.append(text_reasoning)
            for call in getattr(delta, "tool_calls", None) or []:
                entry = tool_calls.setdefault(
                    int(call.index), {"id": "", "name": "", "arguments": ""}
                )
                if getattr(call, "id", None):
                    entry["id"] = str(call.id)
                function = getattr(call, "function", None)
                if function is not None:
                    if getattr(function, "name", None):
                        entry["name"] = str(function.name)
                    if getattr(function, "arguments", None):
                        entry["arguments"] += str(function.arguments)

        message = SimpleNamespace(
            content="".join(content) or None,
            tool_calls=[
                SimpleNamespace(
                    id=entry["id"],
                    type="function",
                    function=SimpleNamespace(name=entry["name"], arguments=entry["arguments"]),
                )
                for _, entry in sorted(tool_calls.items())
            ]
            or None,
            reasoning="".join(reasoning) or None,
            reasoning_content="".join(reasoning) or None,
            reasoning_details=None,
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(index=0, message=message, finish_reason=finish or "stop")
            ],
            usage=usage or zero_usage(),
            model=model,
        )
