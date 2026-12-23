#!/usr/bin/env python3
"""Calibrate a configured robot from the terminal, with a person holding the arm.

Examples::

    python scripts/calibrate_robot.py --list
    python scripts/calibrate_robot.py left
"""

from __future__ import annotations

import argparse
import select
import sys
import time

from zion_agent.config import load_config
from zion_agent.lerobot_bridge.client import WorkerError, close_shared_workers
from zion_agent.robots.base import RobotError
from zion_agent.robots.calibration import CalibrationManager


def enter_within(seconds: float) -> bool:
    ready, _, _ = select.select([sys.stdin], [], [], seconds)
    return bool(ready) and sys.stdin.readline() != ""


def run(manager: CalibrationManager, arm: str, restore: bool) -> int:
    state = manager.start(arm, restore=restore)
    shown, asked = 0, 0
    while state["status"] == "running":
        for line in state["messages"][shown:]:
            print(line)
        shown = len(state["messages"])
        if state["prompt"]:
            input(f"\n{state['prompt']}\n[Enter to continue, Ctrl+C to cancel] ")
            state = manager.answer(arm, state["prompt_id"])
            continue
        if state["recording"]:
            if asked != state["prompt_id"]:
                asked = state["prompt_id"]
                print("Move every joint through its whole range, then press Enter.")
            print("  ".join(f"{j} {v[0]:.0f}..{v[2]:.0f}" for j, v in state["table"].items()), end="\r")
            if enter_within(0.2):
                state = manager.answer(arm, state["prompt_id"])
                continue
        else:
            time.sleep(0.2)
        state = manager.state(arm)
    if state["status"] != "done":
        print(f"\nNot calibrated: {state['error'] or state['status']}", file=sys.stderr)
        return 1
    note = " LeRobot has no calibration procedure for this robot." if state["procedure"] == "none" else ""
    print(f"\n{arm} is calibrated.{note}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arm", nargs="?", help="arm_id of the robot in the configuration")
    parser.add_argument("--config", help="configuration file")
    parser.add_argument("--list", action="store_true", help="show the robots and whether they are calibrated")
    parser.add_argument("--restore", action="store_true", help="write the saved LeRobot calibration to the motors")
    args = parser.parse_args()
    manager = CalibrationManager(load_config(args.config), dict)
    try:
        if args.list or not args.arm:
            for arm, status in manager.status().items():
                print(f"{arm}: {status['message'] or 'calibrated'}")
            return 0
        return run(manager, args.arm, args.restore)
    except KeyboardInterrupt:
        print("\nCancelled. Nothing was saved.")
        return 130
    except (RobotError, WorkerError) as exc:
        print(exc.message, file=sys.stderr)
        return 1
    finally:
        manager.close()
        close_shared_workers()


if __name__ == "__main__":
    raise SystemExit(main())
