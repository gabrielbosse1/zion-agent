#!/usr/bin/env python3
"""Check which LeRobot benchmarks run on this computer, with a few steps of each.

    python scripts/check_lerobot_benchmarks.py                      # every one that LeRobot offers
    python scripts/check_lerobot_benchmarks.py libero metaworld
    python scripts/check_lerobot_benchmarks.py robocasa --server robocasa=tcp/127.0.0.1:7448
    python scripts/check_lerobot_benchmarks.py envhub --hub envhub=<owner>/<repository>@<commit>

Each run goes through the same code as the Benchmarks screen, with a tiny untrained policy. It shows
that a benchmark starts, steps, records and reports. Its success rate means nothing.

``--hub`` runs program code from the Hub. Read that code first, name the commit you read, and allow it
with the setting ``lerobot.trust_simulation_code``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# One task is enough. The LIBERO suites have ten or more.
FIRST_TASK = {name: {"task_ids": [0]} for name in ("libero", "libero_plus", "robocerebra")}


def check(runner, python: str, name: str, server: str, hub: str, steps: int, timeout_s: float) -> tuple[str, str]:
    """Run one benchmark briefly. Returns ``ran``, ``not set up`` or ``failed``, and why."""
    from zion_agent.lerobot_bridge.benchmarks import _reason
    from zion_agent.lerobot_bridge.client import WORKER, WorkerError

    options = {**FIRST_TASK.get(name, {}), **({"server.endpoint": server} if server else {})}
    if hub:
        if not runner.config.lerobot.trust_simulation_code:
            return "not set up", "Code from the Hub is not allowed under Settings, LeRobot."
        options.update(hub_path=hub, trust_remote_code=True)
    if name == "envhub" and not server and not hub:
        return "not set up", "Needs the name of a repository, see --hub."
    with tempfile.TemporaryDirectory(prefix="zion-benchmark-") as tmp:
        log, policy = Path(tmp) / "log.txt", str(Path(tmp) / "policy")
        command = [python, str(WORKER.with_name("zion_untrained.py")), policy, name, json.dumps(options)]
        with log.open("wb") as f:
            try:
                made = subprocess.run(command, stdout=f, stderr=f, stdin=subprocess.DEVNULL, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                return "failed", f"The simulation did not start within {timeout_s:.0f} s."
        if made.returncode:
            why = _reason(log)
            missing = "ModuleNotFoundError" in why or "Refusing to run" in why
            return ("not set up" if missing else "failed"), why
        try:
            run = runner.start(policy, name, device="cpu", episodes=1, options=options, max_steps=steps)
        except WorkerError as exc:
            return ("not set up" if exc.code in ("wrong_simulation", "untrusted_code") else "failed"), exc.message
        end = time.monotonic() + timeout_s
        while (record := runner.get(run["id"]))["state"] == "running":
            if time.monotonic() > end:
                runner.stop()
                return "failed", f"It did not finish within {timeout_s:.0f} s."
            time.sleep(0.5)
    if record["state"] != "finished":
        return "failed", record.get("message", "")
    if not record.get("episodes_run") or not record["videos"]:
        return "failed", "It finished without an episode or a video."
    return "ran", ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="benchmarks to check; none checks all")
    parser.add_argument("--config", default=None)
    parser.add_argument("--server", action="append", default=[], metavar="NAME=ADDRESS", help="simulation server")
    parser.add_argument("--hub", action="append", default=[], metavar="NAME=REPOSITORY@COMMIT", help="code to run")
    parser.add_argument("--steps", type=int, default=5, help="longest episode")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds allowed for each part of a check")
    parser.add_argument("--out", default="runtime/benchmark-check", help="folder for logs and videos")
    args = parser.parse_args()

    from zion_agent.config import load_config
    from zion_agent.lerobot_bridge.benchmarks import BenchmarkRunner
    from zion_agent.lerobot_bridge.client import close_shared_workers, find_python
    from zion_agent.rocm import configure_rocm_env

    configure_rocm_env()
    config = load_config(args.config)
    config.storage.data_dir = str(Path(args.out).resolve())
    servers, hubs = (dict(s.split("=", 1) for s in given) for given in (args.server, args.hub))
    runner = BenchmarkRunner(config)
    failed = 0
    try:
        offered = sorted(runner.environments()["types"])
        unknown = sorted({*args.names, *servers, *hubs} - set(offered))
        if unknown:
            parser.error(f"LeRobot offers no {', '.join(unknown)}; it has {', '.join(offered)}")
        for name in args.names or offered:
            state, why = check(
                runner,
                find_python(config.lerobot.python),
                name,
                servers.get(name, ""),
                hubs.get(name, ""),
                args.steps,
                args.timeout,
            )
            failed += state == "failed" or (state != "ran" and name in args.names)
            print(f"{name:20} {state:11} {why}", flush=True)
    finally:
        runner.close()
        close_shared_workers()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
