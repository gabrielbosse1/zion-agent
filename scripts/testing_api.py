#!/usr/bin/env python3
"""Start the Zion Agent testing/inspection HTTP API for OpenCode.

Usage::

    PYTHONPATH=src .venv/bin/python scripts/testing_api.py \
        [--config data/config.yaml] [--data-dir DIR] [--robot ID] \
        [--host 127.0.0.1] [--port 8770] [--token-env ZION_AGENT_TESTING_TOKEN]

The server binds localhost by default, uses bearer auth when the token env var
is set, and exposes only the documented testing/inspection endpoints (tool
execution still goes through production validation and safety gates). No
simulator ground-truth coordinates are exposed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Zion Agent testing POV API server")
    ap.add_argument("--config", default=None, help="YAML config path (defaults to data/config.yaml if present)")
    ap.add_argument("--data-dir", default=None, help="Override storage.data_dir")
    ap.add_argument("--robot", default=None, help="Override robot id (default from config)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--token-env", default="ZION_AGENT_TESTING_TOKEN")
    args = ap.parse_args()

    from zion_agent.app import HarnessApp
    from zion_agent.config import AppConfig, load_config

    cfg = load_config(args.config) if args.config else AppConfig()
    if args.data_dir:
        cfg.storage.data_dir = args.data_dir
    if args.robot:
        cfg.robot = args.robot
    app = HarnessApp(cfg)
    try:
        app.start()
        status = app.testing.start_api(host=args.host, port=args.port, token_env=args.token_env)
        print(json.dumps({"ok": True, "api": status, "session_id": app.session_id}, indent=2), flush=True)
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            app.testing.stop_api()
        except Exception:
            pass
        app.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
