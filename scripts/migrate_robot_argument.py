"""Make ``robot`` an explicit argument in every recorded call that takes it.

Arm-capable tools now require ``robot`` in the model-facing schema. Before this change a call could leave it
out, which meant the primary arm. Each such successful call gets that arm written out, so the recorded
demonstration says what the runtime already did. Refused calls are kept exactly as recorded: a refusal is a
mistake the model is taught to recognise, so it is not rewritten.

Idempotent. Run from the repository root:

    python scripts/migrate_robot_argument.py [--dir trajectories]

Afterwards the dataset must be rebuilt (``python scripts/trajectories.py rebuild --out <dir>``): the tool
schema fingerprint changed, so every trajectory needs a replay.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import tempfile
from pathlib import Path

from zion_agent.training import trajectories as store
from zion_agent.training.qwen35_chat import deployed_registry
from zion_agent.training.recording import task_runner


def arm_taking_tools() -> set[str]:
    registry = deployed_registry()
    return {
        t.name
        for t in registry.list(include_hidden=True)
        if "robot" in registry.get(t.name).input_schema.get("properties", {})
    }


def primary_arm(task_id: str) -> str:
    with task_runner(task_id, tempfile.mkdtemp()) as runner:
        return str(runner.app.robot_system.primary_name)


def migrate(directory: Path) -> collections.Counter:
    takes = arm_taking_tools()
    counts: collections.Counter = collections.Counter()
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        task = record["task_id"]
        changed = False
        primary: str | None = None
        for turn in record["turns"]:
            for call in turn["calls"]:
                if call["name"] not in takes or "refused" in call:
                    continue
                args = call["arguments"]
                if isinstance(args.get("robot"), str):
                    counts["already explicit"] += 1
                    continue
                counts["made explicit" if "robot" not in args else "fixed type"] += 1
                if primary is None:
                    primary = primary_arm(task)
                args["robot"] = primary  # appended last, as the schema lists it
                changed = True
        if changed:
            store.save(record, directory)
            counts["trajectories changed"] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", default="trajectories", type=Path)
    args = parser.parse_args(argv)
    counts = migrate(args.dir)
    for key, value in sorted(counts.items()):
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
