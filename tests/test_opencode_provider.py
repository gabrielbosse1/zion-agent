"""opencode as the service that runs the language model, against a stand-in for its server."""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from zion_agent.config import AppConfig, LLMConfig
from zion_agent.llm import LLMError, LLMManager, LLMMessage, LLMToolCall
from zion_agent.llm.opencode import OpencodeProvider, split_calls
from zion_agent.llm.providers import create_provider

TOOLS = [{"name": "move_home", "description": "Go home", "input_schema": {"type": "object", "properties": {}}}]
CALL = '{"tool_calls": [{"name": "move_home", "arguments": {"speed": 0.5}}]}'


def _model(name: str, *inputs: str, enabled: bool = True) -> dict:
    limit = {"context": 32000, "output": 4000}
    return {"id": name, "providerID": "local", "enabled": enabled, "capabilities": {"input": inputs}, "limit": limit}


class Server(ThreadingHTTPServer):
    """The part of opencode's server the provider uses, with its real paths, fields and errors."""

    def __init__(self, port: int = 0, password: str = "pw"):
        super().__init__(("127.0.0.1", port), Handler)
        self.password, self.requests, self.answers = password, [], []
        self.models = [_model("sees", "text", "image"), _model("blind", "text"), _model("off", "text", enabled=False)]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def sent(self, path: str) -> list:
        return [body for method, p, body in self.requests if f"{method} {p}" == path]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass

    def _answer(self) -> None:
        server: Server = self.server  # type: ignore[assignment]
        size = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(size)) if size else None
        server.requests.append((self.command, self.path, body))
        login = base64.b64encode(f"opencode:{server.password}".encode()).decode()
        if self.headers.get("Authorization") != f"Basic {login}":
            status, data = 401, {"_tag": "UnauthorizedError", "message": "Authentication required"}
        elif self.path == "/api/model":
            status, data = 200, {"data": server.models}
        elif self.path == "/api/session":
            status, data = 200, {"data": {"id": "ses_1"}}
        elif self.command == "DELETE":
            status, data = 204, None
        else:
            status, data = 200, server.answers.pop(0)
            if isinstance(data, tuple):
                status, data = data
            elif isinstance(data, str):
                cache = {"read": 100, "write": 0}
                tokens = {"input": 20, "output": 5, "reasoning": 3, "cache": cache}
                data = {"data": {"text": data, "tokens": tokens, "cost": 0}}
        raw = b"" if data is None else json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    do_GET = do_POST = do_DELETE = _answer


@pytest.fixture()
def server(monkeypatch):
    monkeypatch.setenv("OPENCODE_SERVER_PASSWORD", "pw")
    monkeypatch.delenv("OPENCODE_SERVER_USERNAME", raising=False)
    s = Server()
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()


def test_the_robot_tools_reach_the_model_and_its_calls_come_back(server):
    provider = OpencodeProvider("local/sees", server.url)
    server.answers = [f"I go home.\n```json\n{CALL}\n```", "Done."]
    history = [
        LLMMessage("system", "You control a robot."),
        LLMMessage("user", "Go home", images=[{"data": "AAAA", "media_type": "image/jpeg"}]),
    ]
    first = provider.complete(history, TOOLS)
    assert first.text == "I go home." and first.finish_reason == "tool_calls"
    assert (first.tool_calls[0].name, first.tool_calls[0].arguments) == ("move_home", {"speed": 0.5})
    assert (first.usage.input_tokens, first.usage.output_tokens) == (120, 8)
    history += [
        LLMMessage("assistant", first.text, tool_calls=first.tool_calls),
        LLMMessage("tool", '{"ok": true}', tool_call_id=first.tool_calls[0].id),
    ]
    last = provider.complete(history, TOOLS)
    assert last.text == "Done." and not last.tool_calls and last.finish_reason == "stop"

    sent = server.sent("POST /api/session/ses_1/generate")
    assert sent[0]["files"] == [{"name": "picture_1", "uri": "data:image/jpeg;base64,AAAA"}]
    assert "You control a robot." in sent[0]["prompt"] and '"name": "move_home"' in sent[0]["prompt"]
    assert "[picture_1]" in sent[0]["prompt"]
    assert "## result of move_home" in sent[1]["prompt"] and '{"ok": true}' in sent[1]["prompt"]
    assert len(server.sent("POST /api/session")) == 1  # one session carries every request
    assert provider.capabilities.context_window == 32000


def test_opencode_may_not_use_its_own_tools(server):
    provider = OpencodeProvider("local/sees", server.url)
    server.answers = ["Hello"]
    provider.complete([LLMMessage("user", "Hi")])
    session = server.sent("POST /api/session")[0]
    assert session["permissions"] == [{"action": "*", "resource": "*", "effect": "deny"}]
    folder = Path(session["location"]["directory"])
    agent = (folder / ".opencode" / "agents" / f"{session['agent']}.md").read_text(encoding="utf-8")
    assert "effect: deny" in agent
    provider.close()
    assert server.requests[-1][:2] == ("DELETE", "/api/session/ses_1") and not folder.exists()


def test_a_model_without_pictures_is_told_that_one_was_taken(server):
    provider = OpencodeProvider("local/blind", server.url)
    server.answers = ["Hello"]
    provider.complete([LLMMessage("user", "Look", images=[{"data": "AAAA"}])])
    sent = server.sent("POST /api/session/ses_1/generate")[0]
    assert sent["files"] == [] and "cannot see pictures" in sent["prompt"]


def test_a_broken_call_is_corrected_once_and_then_reported(server):
    provider = OpencodeProvider("local/sees", server.url)
    server.answers = ['{"tool_calls": [{"name": ', CALL]
    assert provider.complete([LLMMessage("user", "Go")], TOOLS).tool_calls[0].name == "move_home"
    assert "not a valid tool call" in server.sent("POST /api/session/ses_1/generate")[1]["prompt"]
    server.answers = ['{"tool_calls": [{"name": '] * 2
    with pytest.raises(LLMError) as wrong:
        provider.complete([LLMMessage("user", "Go")], TOOLS)
    assert wrong.value.code == "invalid_response"


def test_models_are_listed_with_their_service(server):
    assert OpencodeProvider("", server.url).models() == ["local/blind", "local/sees"]


def test_problems_say_what_to_do(server, monkeypatch):
    monkeypatch.setattr("zion_agent.llm.opencode.MODELS_TIMEOUT_S", 0.2)
    with pytest.raises(LLMError, match="no model named local/none"):
        OpencodeProvider("local/none", server.url).complete([LLMMessage("user", "Hi")])
    server.answers = [(503, {"_tag": "ServiceUnavailableError", "message": "Free usage limit reached."})]
    with pytest.raises(LLMError, match="Free usage limit reached"):
        OpencodeProvider("local/sees", server.url).complete([LLMMessage("user", "Hi")])
    server.password = "other"
    with pytest.raises(LLMError, match="OPENCODE_SERVER_PASSWORD") as refused:
        OpencodeProvider("local/sees", server.url).models()
    assert refused.value.code == "unauthorized" and "pw" not in refused.value.message.split()
    with pytest.raises(LLMError, match="No opencode server answers"):
        OpencodeProvider("local/sees", "http://127.0.0.1:9").complete([LLMMessage("user", "Hi")])
    monkeypatch.setenv("PATH", "")
    assert "not installed" in OpencodeProvider("local/sees").info().reason
    with pytest.raises(LLMError, match="not installed"):
        OpencodeProvider("local/sees").models()


def test_without_an_address_a_server_starts_and_ends_with_the_application(tmp_path, monkeypatch):
    program = tmp_path / "opencode"
    here = Path(__file__).parent
    program.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, threading\n"
        f"sys.path[:0] = [{str(here)!r}, {str(here.parent / 'src')!r}]\n"
        "from test_opencode_provider import Server\n"
        "assert sys.argv[1:] == ['serve', '--stdio', '--hostname', '127.0.0.1']\n"
        "server = Server(password=os.environ['OPENCODE_SERVER_PASSWORD'])\n"
        f"server.answers = [{CALL!r}]\n"
        "threading.Thread(target=server.serve_forever, daemon=True).start()\n"
        "print('{\"url\": \"' + server.url + '\"}', flush=True)\n"
        "sys.stdin.read()\n",
        encoding="utf-8",
    )
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    config = AppConfig()
    config.llm = LLMConfig(provider="opencode", model="local/sees")
    manager = LLMManager(config)
    provider = manager.provider
    assert isinstance(provider, OpencodeProvider) and provider._process is None  # nothing starts before it is used
    assert manager.status()["connected"]
    assert manager.complete([LLMMessage("user", "Go home")], TOOLS).tool_calls[0].name == "move_home"
    process = provider._process
    assert process is not None and process.poll() is None
    manager.close()
    assert process.poll() == 0


def test_calls_are_separated_from_words():
    assert split_calls("The cube is in the bin.") == ("The cube is in the bin.", [])
    text, calls = split_calls(f"Pose {{x}} is free. {CALL} trailing words")
    assert text == "Pose {x} is free." and calls[0]["name"] == "move_home"
    with pytest.raises(ValueError):
        split_calls('{"tool_calls": [{"arguments": {}}]}')


def test_the_service_is_chosen_by_name():
    provider = create_provider(LLMConfig(provider="opencode", model="ollama/qwen3.5:9b"))
    assert isinstance(provider, OpencodeProvider) and provider.base_url == ""
    history = [LLMMessage("assistant", tool_calls=[LLMToolCall("1", "move_home", {})])]
    prompt, _ = provider._encode(history, TOOLS, None)
    assert "## assistant" in prompt
