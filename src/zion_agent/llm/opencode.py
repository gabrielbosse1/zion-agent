"""Language models through opencode's own server, with the models and sign-ins opencode already has.

opencode is a coding assistant with tools of its own. Here it only passes text and pictures to a model:
the session may use none of its tools, and robot tools are described in the message and called by a JSON
answer. The application starts ``opencode serve`` when no address is set, and it ends with the application.
"""

from __future__ import annotations

import json
import os
import secrets
import select
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .base import LLMCapabilities, LLMError, LLMMessage, LLMProvider, LLMProviderInfo, LLMResponse, LLMUsage
from .normalize import normalize_tool_call, normalize_tool_schemas

PASSWORD_ENV = "OPENCODE_SERVER_PASSWORD"
USER_ENV = "OPENCODE_SERVER_USERNAME"
START_TIMEOUT_S = 30.0
MODELS_TIMEOUT_S = 15.0  # opencode lists its models a few seconds after it answers

_NO_TOOLS = [{"action": "*", "resource": "*", "effect": "deny"}]
# Replaces opencode's prompt for writing code. opencode reads it from the folder of the session.
_AGENT = """---
description: Answers the message and uses no tools
mode: primary
permissions:
  - action: "*"
    resource: "*"
    effect: deny
---

Follow the instructions in the message.
"""
_TOOL_RULES = """# How to use a tool

Answer with one JSON object and nothing after it:
{"tool_calls": [{"name": "tool_name", "arguments": {"argument": "value"}}]}

Use only the tools below, with arguments that match their parameters. The results come in the next message.
Answer in plain text, without that JSON, only when you are finished or need to ask something.

# Tools
"""


class OpencodeProvider(LLMProvider):
    """Any model of an opencode server.

    Args:
        model: ``service/model`` as opencode lists it, such as ``ollama/qwen3.5:9b``.
        base_url: A server that is already running. Empty starts one that belongs to the application.
        timeout_s: Longest wait for an answer.
        context_window: Known memory of the model for the display. 0 takes the number from opencode.
    """

    name = "opencode"

    def __init__(self, model: str, base_url: str = "", *, timeout_s: float = 60.0, context_window: int = 0):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.capabilities = LLMCapabilities(
            native_tool_calling=False,
            structured_output=False,
            context_window=int(context_window),
            tool_schema_dialect="generic",
            tool_format="json_text",
            vision=True,
        )
        self._lock = threading.RLock()
        self._process: subprocess.Popen[str] | None = None
        self._url = self.base_url
        self._password = os.environ.get(PASSWORD_ENV, "")
        self._user = os.environ.get(USER_ENV, "") or "opencode"
        self._folder: tempfile.TemporaryDirectory[str] | None = None
        self._session = ""
        self._reads_images = True

    def info(self) -> LLMProviderInfo:
        reason = ""
        if not self.base_url and shutil.which("opencode") is None:
            reason = "opencode is not installed on this computer. Install it, or set the address of a server."
        elif not self.model:
            reason = "Choose a model. Check connection lists the ones opencode offers."
        return LLMProviderInfo(
            name=self.name,
            model=self.model,
            base_url=self._url,
            configured=not reason,
            available=not reason,
            reason=reason,
            capabilities=self.capabilities,
        )

    # -- server ---------------------------------------------------------------- #

    def _start(self) -> None:
        """Start a server of our own, unless one runs or an address was given."""
        if self.base_url or (self._process is not None and self._process.poll() is None):
            return
        program = shutil.which("opencode")
        if program is None:
            raise LLMError("unavailable", self.info().reason)
        self._session = ""
        self._user, self._password = "opencode", secrets.token_urlsafe(24)
        # With --stdio the server prints its address and ends when our side of the pipe closes.
        self._process = subprocess.Popen(
            [program, "serve", "--stdio", "--hostname", "127.0.0.1"],
            env={**os.environ, PASSWORD_ENV: self._password, USER_ENV: self._user},
            cwd=self._work_folder(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        assert self._process.stdout is not None
        ready, _, _ = select.select([self._process.stdout], [], [], START_TIMEOUT_S)
        line = self._process.stdout.readline() if ready else ""
        try:
            self._url = str(json.loads(line)["url"]).rstrip("/")
        except (ValueError, KeyError, TypeError) as exc:
            self._stop()
            raise LLMError(
                "unavailable", "opencode did not start its server. Update opencode, or set the address of a server."
            ) from exc

    def _work_folder(self) -> str:
        """An empty folder outside any project, so opencode adds no project instructions to the message."""
        if self._folder is None:
            self._folder = tempfile.TemporaryDirectory(prefix="robot-", ignore_cleanup_errors=True)
            agents = Path(self._folder.name) / ".opencode" / "agents"
            agents.mkdir(parents=True)
            (agents / "robot.md").write_text(_AGENT, encoding="utf-8")
        return self._folder.name

    def _stop(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        assert process.stdin is not None and process.stdout is not None
        process.stdin.close()
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()

    def close(self) -> None:
        """Remove our session, and stop the server if it is ours."""
        with self._lock:
            if self._session and (self.base_url or self._process is not None):
                try:
                    self._call("DELETE", f"/api/session/{self._session}", timeout_s=5.0)
                except LLMError:
                    pass  # the server is gone
            self._session = ""
            self._stop()
            if self._folder is not None:
                self._folder.cleanup()
                self._folder = None

    def _call(self, method: str, path: str, body: Any = None, *, timeout_s: float = 20.0) -> Any:
        import requests

        try:
            reply = requests.request(
                method, self._url + path, json=body, timeout=timeout_s, auth=(self._user, self._password)
            )
        except requests.exceptions.Timeout as exc:
            raise LLMError("timeout", f"opencode did not answer within {timeout_s:g} s.") from exc
        except requests.exceptions.RequestException as exc:
            raise LLMError("unavailable", f"No opencode server answers at {self._url}.") from exc
        if reply.status_code == 401:
            raise LLMError(
                "unauthorized",
                f"The opencode server wants a password. Start the application with {PASSWORD_ENV} set to it.",
            )
        try:
            data = reply.json() if reply.content else {}
        except ValueError as exc:
            raise LLMError("invalid_response", f"{self._url} is not an opencode 2 server.") from exc
        if reply.status_code >= 400:
            message = data.get("message") if isinstance(data, dict) else ""
            raise LLMError(
                "api_error", f"opencode: {message or f'HTTP {reply.status_code}'}", {"status": reply.status_code}
            )
        return data

    # -- models ---------------------------------------------------------------- #

    def _list(self) -> dict[str, dict[str, Any]]:
        found = self._call("GET", "/api/model").get("data") or []
        return {f"{m['providerID']}/{m['id']}": m for m in found if m.get("enabled", True)}

    def models(self) -> list[str]:
        """Every model opencode can use now, as ``service/model``."""
        with self._lock:
            self._start()
            before: dict[str, Any] = {}
            deadline = time.monotonic() + MODELS_TIMEOUT_S
            while time.monotonic() < deadline:
                now = self._list()
                if now and len(now) == len(before):  # complete when it stops growing
                    return sorted(now)
                before = now
                time.sleep(1.0)
            return sorted(before)

    def _open_session(self) -> str:
        """The session that carries every request. It keeps no history."""
        self._start()
        if self._session:
            return self._session
        deadline = time.monotonic() + MODELS_TIMEOUT_S
        while (model := self._list().get(self.model)) is None:
            if time.monotonic() > deadline:
                raise LLMError("model_not_found", f"opencode has no model named {self.model or '(empty)'}.")
            time.sleep(0.5)
        self._reads_images = "image" in model["capabilities"]["input"]
        if not self.capabilities.context_window:
            self.capabilities.context_window = int(model["limit"]["context"])
        body: dict[str, Any] = {
            "title": "Zion Agent",
            "model": {"id": model["id"], "providerID": model["providerID"]},
            "permissions": _NO_TOOLS,
        }
        if urlparse(self._url).hostname in ("127.0.0.1", "localhost", "::1"):
            # Another computer cannot see our folder. There, opencode's usual prompt stays in front of ours.
            body |= {"agent": "robot", "location": {"directory": self._work_folder()}}
        self._session = str(self._call("POST", "/api/session", body)["data"]["id"])
        return self._session

    # -- answers --------------------------------------------------------------- #

    def complete(
        self,
        messages: list[LLMMessage],
        tools: list[Any] | None = None,
        *,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        """Ask for one answer. opencode decides temperature and length, so those arguments have no effect."""
        with self._lock:
            session = self._open_session()
            prompt, files = self._encode(messages, tools, response_format)
            t0 = time.perf_counter()
            usage = LLMUsage.unavailable()
            problem = ""
            for _ in range(2):  # a call that is not valid JSON may be corrected once
                body = {"prompt": prompt + problem, "files": files}
                try:
                    data = self._call(
                        "POST", f"/api/session/{session}/generate", body, timeout_s=timeout_s or self.timeout_s
                    )["data"]
                except LLMError as exc:
                    if exc.details.get("status") == 404:
                        self._session = ""  # someone deleted it: the next request opens another
                    raise
                usage = _add(usage, data.get("tokens") or {})
                text = str(data.get("text") or "")
                try:
                    before, calls = split_calls(text) if tools else (text, [])
                    break
                except ValueError as exc:
                    problem = f"\n\nYour last answer was not a valid tool call: {exc}. Answer again."
            else:
                raise LLMError("invalid_response", f"{self.model} did not write a valid tool call.")
        return LLMResponse(
            text=before,
            tool_calls=[
                normalize_tool_call(f"call_{secrets.token_hex(6)}", c["name"], c.get("arguments")) for c in calls
            ],
            finish_reason="tool_calls" if calls else "stop",
            usage=usage,
            model=self.model,
            provider=self.name,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def _encode(
        self, messages: list[LLMMessage], tools: list[Any] | None, response_format: dict[str, Any] | None
    ) -> tuple[str, list[dict[str, str]]]:
        """The whole conversation as one text, with its pictures named in the order they appear."""
        parts = [m.content for m in messages if m.role == "system"]
        if tools:
            lines = [json.dumps(t, ensure_ascii=False) for t in normalize_tool_schemas(tools, "generic")]
            parts.append(_TOOL_RULES + "\n".join(lines))
        if response_format and response_format.get("type") == "json_schema":
            schema = json.dumps(response_format.get("json_schema", {}).get("schema", {}))
            parts.append(f"Answer with a single JSON value that matches this JSON Schema: {schema}")
        parts.append("# Conversation")
        files: list[dict[str, str]] = []
        names = {c.id: c.name for m in messages for c in m.tool_calls}
        for m in messages:
            if m.role == "system":
                continue
            text = m.content or ""
            if m.tool_calls:
                calls = [{"name": c.name, "arguments": c.arguments} for c in m.tool_calls]
                text = f"{text}\n{json.dumps({'tool_calls': calls}, ensure_ascii=False)}".strip()
            for image in m.images:
                if not self._reads_images:
                    text += "\n[A picture was taken. This model cannot see pictures.]"
                    continue
                name = f"picture_{len(files) + 1}"
                kind = image.get("media_type", "image/jpeg")
                files.append({"name": name, "uri": f"data:{kind};base64,{image.get('data', '')}"})
                text += f"\n[{name}]"
            who = f"result of {names.get(m.tool_call_id or '', 'a tool')}" if m.role == "tool" else m.role
            parts.append(f"## {who}\n{text}")
        parts.append("Write the next assistant message.")
        return "\n\n".join(p for p in parts if p), files


def split_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Separate the words of an answer from the tool calls in it.

    Raises:
        ValueError: The answer contains a call that is not valid JSON or has no name.
    """
    at = text.find('"tool_calls"')
    start = text.rfind("{", 0, at) if at >= 0 else -1
    if start < 0:
        return text, []
    try:
        value, _ = json.JSONDecoder(strict=False).raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        raise ValueError(str(exc)) from exc
    calls = value.get("tool_calls")
    if not isinstance(calls, list) or not all(isinstance(c, dict) and c.get("name") for c in calls):
        raise ValueError("tool_calls must be a list of objects with a name")
    return text[:start].removesuffix("```json\n").removesuffix("```\n").strip(), calls


def _add(usage: LLMUsage, tokens: dict[str, Any]) -> LLMUsage:
    cache = tokens.get("cache") or {}
    read = int(cache.get("read") or 0)
    sent = int(tokens.get("input") or 0) + read + int(cache.get("write") or 0)
    # Reasoning is counted apart from the answer.
    reasoning = int(tokens.get("reasoning") or 0)
    made = int(tokens.get("output") or 0) + reasoning
    if not sent and not made:
        return usage
    now = LLMUsage(
        input_tokens=sent,
        output_tokens=made,
        total_tokens=sent + made,
        cached_input_tokens=read,
        reasoning_tokens=reasoning,
        available=True,
    )
    return usage.add(now) if usage.available else now
