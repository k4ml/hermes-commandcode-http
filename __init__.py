"""Command Code provider over the legacy HTTP gateway.

Go-plan accounts cannot reach ``/provider/v1``; the CLI's own ``POST /v1/generate``
gateway still answers with normal SSE chat completions and native tool calls.
This profile registers that wire as a first-class Hermes provider, so the tool
loop, approvals and streaming are Hermes' rather than a coding agent's.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

API_BASE = "https://api.commandcode.ai"
MODELS_URL = f"{API_BASE}/provider/v1/models"
FALLBACK_MODELS = (
    "deepseek/deepseek-v4.1-flash",
    "deepseek/deepseek-v4-flash",
    "zai-org/GLM-5.3",
    "Qwen/Qwen3.8-Flash",
    "moonshotai/Kimi-K3.1-Pro",
)
_AUTH_PATHS = (
    "~/.commandcode/auth.json",
    "~/.omp/agent/auth.json",
    "~/.pi/agent/auth.json",
)


def _record_key(record: Any) -> str | None:
    if isinstance(record, str):
        return record.strip() or None
    if not isinstance(record, dict):
        return None
    kind = str(record.get("type") or "").lower()
    if kind == "api":
        value = record.get("key")
    elif kind == "oauth":
        value = record.get("access")
    else:
        value = record.get("key") or record.get("access")
    return str(value).strip() if isinstance(value, str) and value.strip() else None


def _auth_file_key(parsed: Any) -> str | None:
    if not isinstance(parsed, dict):
        return None
    for field in ("apiKey", "api_key"):
        value = parsed.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    for field in ("commandcode", "command-code"):
        value = _record_key(parsed.get(field))
        if value:
            return value
    return _record_key(parsed)


def _resolve_key() -> tuple[str, str] | None:
    env = (os.getenv("COMMANDCODE_API_KEY", "") or "").strip()
    if env:
        return env, "COMMANDCODE_API_KEY"
    for raw_path in _AUTH_PATHS:
        path = os.path.expanduser(raw_path)
        try:
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as handle:
                parsed = json.load(handle)
        except Exception:
            continue
        key = _auth_file_key(parsed)
        if key:
            return key, f"file {raw_path}"
    return None


def _models_root(base_url: str | None = None) -> str:
    root = (os.getenv("COMMANDCODE_API_BASE", "") or "").strip() or (base_url or "").strip()
    if not root or root.startswith(("acp://", "acp+tcp://")):
        root = API_BASE
    root = root.rstrip("/")
    for suffix in ("/provider/v1", "/provider", "/v1"):
        if root.endswith(suffix):
            root = root[: -len(suffix)]
            break
    return (root or API_BASE).rstrip("/")


def _classify_api_error(
    error: Any = None, *, status_code: int | None = None,
    error_code: Any = None, message: str = "", body: Any = None,
    model: str | None = None, **_: Any,
) -> dict[str, Any] | None:
    detail = " ".join(
        str(value or "")
        for value in (
            error_code,
            message,
            body if isinstance(body, str) else json.dumps(body or {}),
        )
    ).lower()
    if status_code == 403 and (
        "not_in_plan" in detail
        or "not in plan" in detail
        or ("available in" in detail and "plans" in detail)
    ):
        return {"reason": "model_entitlement", "should_fallback": True}
    if status_code == 403 and any(
        marker in detail
        for marker in ("command code harness", "provider api requests", "upgrade_required")
    ):
        return {"reason": "provider_policy_blocked", "retryable": False, "should_fallback": True}
    if status_code in (400, 404) and (
        "not recognized" in detail or "model_not_found" in detail
    ):
        return {"reason": "model_not_found", "should_fallback": True}
    return None


class CommandCodeHTTPProfile(ProviderProfile):
    def resolve_api_key_secret(self) -> tuple[str, str] | None:
        return _resolve_key()

    def create_client(self, **client_kwargs: Any) -> Any:
        from .transport import CommandCodeClient

        allowed = {"api_key", "base_url", "default_headers", "timeout", "http_client"}
        return CommandCodeClient(
            **{key: value for key, value in client_kwargs.items() if key in allowed}
        )

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 8.0,
    ) -> list[str] | None:
        resolved = api_key or (self.resolve_api_key_secret() or (None, ""))[0]
        if not resolved:
            return None
        url = f"{_models_root(base_url)}/provider/v1/models"
        request = urllib.request.Request(url)
        request.add_header("Authorization", f"Bearer {resolved}")
        request.add_header("Accept", "application/json")
        request.add_header("User-Agent", "hermes-cli")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception:
            return None
        rows = payload.get("data") if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            return None
        return [
            str(row.get("id"))
            for row in rows
            if isinstance(row, dict) and isinstance(row.get("id"), str) and row.get("id")
        ] or None

    def get_max_tokens(self, model: str | None) -> int | None:
        return None

    def build_api_kwargs_extras(
        self, *, reasoning_config: Any = None, supports_reasoning: bool = False,
        model: str | None = None, **_: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        effort = None
        if isinstance(reasoning_config, dict):
            if reasoning_config.get("enabled") is not False:
                effort = reasoning_config.get("effort")
        if not isinstance(effort, str) or not effort.strip():
            try:
                from agent.reasoning_effort import requested_effort

                effort = requested_effort(reasoning_config)
            except Exception:
                effort = None
        if not isinstance(effort, str) or effort.strip().lower() in ("", "none", "off"):
            return {}, {}
        from .transport import _is_reasoning_model

        if supports_reasoning or _is_reasoning_model(model or ""):
            return {}, {"reasoning_effort": effort.strip()}
        return {}, {}


register_provider(
    CommandCodeHTTPProfile(
        name="commandcode",
        aliases=("commandcode-go", "cmd-go", "commandcode-http"),
        display_name="Command Code (Provider API)",
        description="Command Code subscription over the Provider API, with the legacy gateway fallback",
        api_mode="chat_completions",
        auth_type="api_key",
        env_vars=("COMMANDCODE_API_KEY",),
        base_url=API_BASE,
        base_url_env_var="COMMANDCODE_API_BASE",
        models_url=MODELS_URL,
        hostnames=("api.commandcode.ai",),
        supports_streaming=True,
        supports_vision=True,
        classify_api_error=_classify_api_error,
        fallback_models=FALLBACK_MODELS,
        default_aux_model="deepseek/deepseek-v4-flash",
        signup_url="https://commandcode.ai",
    )
)
