"""Fresh-process startup/idle memory probe used by the resource benchmark.

Run as a module in a clean interpreter so imports of the benchmark tooling do
not pollute the measurement::

    python -m zion_agent.benchmarks.startup_probe [--robot URI] [--idle SECONDS] [--no-connect]

Prints a single JSON object with RSS (MiB) before importing the harness, after
constructing :class:`HarnessApp`, after ``start()`` (importing MuJoCo and
connecting the simulation) and after idling.  The temporary data directory is
removed before exiting.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time


def _rss_mb() -> float:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            pages = int(fh.read().split()[1])
        return round(pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024), 1)
    except Exception:
        try:
            import resource

            return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        except Exception:
            return 0.0


def run(robot: str | None = None, idle_s: float = 1.0, connect: bool = True) -> dict:
    """Measure fresh-process startup/idle memory and return the result dict."""
    out: dict = {"rss_python_baseline_mb": _rss_mb()}
    work = tempfile.mkdtemp(prefix="zion_agent_probe_")
    try:
        t0 = time.perf_counter()
        from ..app import HarnessApp
        from ..config import AppConfig

        out["import_s"] = round(time.perf_counter() - t0, 3)
        out["rss_after_import_mb"] = _rss_mb()
        cfg = AppConfig()
        cfg.storage.data_dir = work
        if robot:
            cfg.robot = robot
        t1 = time.perf_counter()
        app = HarnessApp(cfg, connect=connect)
        out["construct_s"] = round(time.perf_counter() - t1, 3)
        out["rss_after_construct_mb"] = _rss_mb()
        t2 = time.perf_counter()
        app.start()
        out["start_s"] = round(time.perf_counter() - t2, 3)
        out["rss_after_start_mb"] = _rss_mb()
        out["robot_connected"] = bool(getattr(app.robot, "is_connected", False))
        out["robot_kind"] = getattr(app.robot, "kind", "")
        time.sleep(max(0.0, idle_s))
        out["idle_s"] = idle_s
        out["rss_idle_mb"] = _rss_mb()
        out["peak_rss_mb"] = getattr(app.monitor, "peak_rss_mb", out["rss_idle_mb"])
        app.shutdown()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fresh-process startup memory probe")
    parser.add_argument("--robot", default=None)
    parser.add_argument("--idle", type=float, default=1.0)
    parser.add_argument("--no-connect", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(run(robot=args.robot, idle_s=args.idle, connect=not args.no_connect)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
