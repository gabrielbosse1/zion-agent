#!/usr/bin/env python3
"""Run a LeRobot policy for a Zion Agent on another computer.

The policy only suggests actions. The computer with the robot applies its limits and sends the commands.

Needs LeRobot's environment, not the application's::

    uv venv --python 3.12 .venv-lerobot
    uv pip install --no-config --python .venv-lerobot "lerobot[smolvla]==0.7.1"
    .venv-lerobot/bin/python scripts/vla_server.py --host 0.0.0.0 --token "$ZION_AGENT_VLA_TOKEN"

Endpoints, all JSON: ``GET /health``, ``POST /load`` (``path``, ``revision``, ``device``), ``/predict``
(``task``, ``images`` as base64 JPEG by policy key, ``state``), ``/reset`` and ``/unload``.

There is no encryption. Outside a trusted network, use it through an SSH tunnel.
"""

from __future__ import annotations

import argparse
import base64
import hmac
import io
import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "zion_agent" / "lerobot_bridge" / "worker"))
import zion_policy


class RequestError(Exception):
    """The request itself is wrong."""


def _load(runtime: Any, body: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(body.get("path"), str) or not body["path"]:
        raise RequestError("path is required")
    return {"spec": runtime.load(body["path"], str(body.get("revision") or ""), str(body.get("device") or "auto"))}


def _predict(runtime: Any, body: dict[str, Any]) -> dict[str, Any]:
    from PIL import Image

    try:
        images = {
            str(key): np.asarray(Image.open(io.BytesIO(base64.b64decode(data, validate=True))).convert("RGB"))
            for key, data in (body.get("images") or {}).items()
        }
        state = body.get("state")
        state = None if state is None else np.asarray(state, dtype=np.float32)
    except Exception as exc:
        raise RequestError(f"The observation could not be read: {exc}") from exc
    return {"actions": runtime.predict(images, state, str(body.get("task") or "")).tolist()}


def _reset(runtime: Any, body: dict[str, Any]) -> dict[str, Any]:
    runtime.reset()
    return {}


def _unload(runtime: Any, body: dict[str, Any]) -> dict[str, Any]:
    runtime.unload()
    return {}


ROUTES = {"/load": _load, "/predict": _predict, "/reset": _reset, "/unload": _unload}


def make_handler(runtime: Any, token: str, max_body_mb: int) -> type[BaseHTTPRequestHandler]:
    """HTTP handler around a :class:`zion_policy.PolicyRuntime`."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status: int, code: str, message: str) -> None:
            self.close_connection = True  # an unread body must not be taken for the next request
            self._send(status, {"error": {"code": code, "message": message}})

        def _allowed(self) -> bool:
            sent = self.headers.get("Authorization", "")
            if token and not hmac.compare_digest(sent.encode(), f"Bearer {token}".encode()):
                self._error(401, "unauthorized", "Wrong or missing token.")
                return False
            return True

        def do_GET(self) -> None:
            if not self._allowed():
                return
            if self.path != "/health":
                self._error(404, "not_found", self.path)
                return
            self._send(200, {"status": "ok", "loaded": runtime.loaded, "ram_mb": zion_policy.memory_mb()})

        def do_POST(self) -> None:
            if not self._allowed():
                return
            route = ROUTES.get(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            if route is None:
                self._error(404, "not_found", self.path)
                return
            if length > max_body_mb * 1_000_000:
                self._error(413, "too_large", f"Requests are limited to {max_body_mb} MB.")
                return
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise RequestError("The body must be an object.")
                self._send(200, route(runtime, body))
            except (RequestError, ValueError) as exc:
                self._error(400, "invalid_request", str(exc))
            except zion_policy.PolicyError as exc:
                self._error(500, exc.code, str(exc))
            except Exception as exc:
                traceback.print_exc()
                self._error(500, "policy_failed", f"{type(exc).__name__}: {exc}")

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--token", default=os.environ.get("ZION_AGENT_VLA_TOKEN", ""))
    parser.add_argument("--max-body-mb", type=int, default=32)
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.token:
        parser.error("set --token or ZION_AGENT_VLA_TOKEN to accept connections from other computers")
    runtime = zion_policy.PolicyRuntime()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime, args.token, args.max_body_mb))
    server.daemon_threads = True
    print(f"Listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        runtime.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
