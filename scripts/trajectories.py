#!/usr/bin/env python3
"""Record tool-call trajectories, or rebuild observations from the committed ones.

scripts/trajectories.py list                          # task ids as JSON (used by CI)
scripts/trajectories.py phrases --tasks pick_place --phrases "red cube" "red block"
scripts/trajectories.py record --tasks pick_place     # scripted experts + SAM 3.1; no LLM
scripts/trajectories.py rebuild --out runtime/dataset # MuJoCo + SAM 3.1 -> samples
scripts/trajectories.py vary --count 200 --out runtime/dataset  # short examples in changed scenes, SAM 3.1
scripts/trajectories.py target --count 200 --out runtime/targeted/dataset  # drawers, bins, sorting, recovery
scripts/trajectories.py takeover --attempts runtime/mined --model sft/step_000120  # from what a model got wrong
scripts/trajectories.py merge --out runtime/dataset   # combine parts rebuilt elsewhere
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _require_current_code() -> None:
    """Refuse simulation batches on a stale checkout, with the remedy in the message.

    On an old checkout every case used to die with "'NoneType' object has no
    attribute 'arm_names'"; say plainly that the code must be pulled instead.
    """
    import inspect

    from zion_agent.training.recording import scene_runner

    try:
        current = "robot_error_traceback" in inspect.getsource(scene_runner)
    except (OSError, TypeError):
        return
    if not current:
        print(
            "error: this checkout's simulation code is out of date (it predates the "
            "startup-failure guard). Run `git pull` in this repository and retry; "
            "if you already pulled, check that no stale copy shadows src/.",
            file=sys.stderr,
        )
        raise SystemExit(2)


def _require_mujoco() -> None:
    """Refuse simulation batches when MuJoCo is not importable in this Python.

    Running the script with a Python outside the synced environment used to
    fail every case with "'NoneType' object has no attribute 'arm_names'";
    name the remedy up front instead.
    """
    try:
        import mujoco  # noqa: F401
    except ImportError:
        print(
            "error: this Python has no MuJoCo installed, so no simulation can start. "
            "Run the batch inside the project environment (`uv run python scripts/trajectories.py ...` "
            "after `uv sync --locked --extra ai --extra sim`), or install into this Python with "
            "`bash scripts/setup_training.sh`.",
            file=sys.stderr,
        )
        raise SystemExit(2)


def _annotate(title: str, message: str) -> None:
    """Mirror a failure as a GitHub Actions error annotation (no-op outside Actions).

    CI's per-task replay jobs only surface their conclusion otherwise; the measured
    values behind a rejection would be buried in raw logs nobody can read back.
    """
    if not os.environ.get("GITHUB_ACTIONS"):
        return

    def esc(text: str) -> str:
        return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")

    print(f"::error title={esc(title)}::{esc(message)}", flush=True)


def load_sam(args: argparse.Namespace) -> Any:
    """The pinned SAM 3.1, loaded once for the whole command or answering from a server."""
    from zion_agent.perception.sam31 import ensure_weights
    from zion_agent.training.reconstruct import SharedSam
    from zion_agent.training.served import ServedSam

    if args.server:
        from zion_agent.config import AppConfig

        sam, wanted = ServedSam(args.server), AppConfig().perception.local_dtype
        if sam.dtype_name != wanted:
            sys.exit(f"The server runs SAM 3.1 in {sam.dtype_name}, the dataset needs --sam-dtype {wanted}.")
        return sam
    return SharedSam(ensure_weights(args.sam_dir))


def rebuild_dataset(args: argparse.Namespace) -> int:
    """Replay trajectories with SAM 3.1 and write training samples."""
    from zion_agent.training import trajectories as store
    from zion_agent.training.exporter_v2 import DatasetV2Error
    from zion_agent.training.reconstruct import ReconstructionError, merge_parts, rebuild_task
    from zion_agent.training.recording import RecordingError

    records = (
        [store.load(t, args.trajectories) for t in args.tasks] if args.tasks else store.load_all(args.trajectories)
    )
    sam = load_sam(args)
    parts, failed = Path(args.out) / "parts", 0
    for record in records:
        started = time.time()
        try:
            result = rebuild_task(record, parts, sam=sam, check_negatives=args.check_negatives)
            print(json.dumps({**result, "seconds": round(time.time() - started)}), flush=True)
        except (ReconstructionError, RecordingError, DatasetV2Error, RuntimeError) as exc:
            failed += 1
            print(f"FAILED {record['task_id']}: {exc}", file=sys.stderr, flush=True)
            _annotate(f"rebuild rejected: {record['task_id']}", str(exc))
    sam.release()
    if failed:
        return 1
    if not args.parts_only:
        print(json.dumps(merge_parts(parts, Path(args.out) / "sft", [r["task_id"] for r in records])))
    return 0


def vary_scenes(args: argparse.Namespace) -> int:
    """Let the scripted expert solve changed scenes and keep what the verifier accepts."""
    from zion_agent.training.varied import make_cases, plan_cases

    share, of = (int(n) for n in args.shard.split("/"))
    cases = plan_cases(args.count, args.first_seed, args.skills)[share - 1 :: of]
    sam = load_sam(args)
    started = time.time()

    def log(row: dict[str, Any]) -> None:
        print(json.dumps({**row, "minute": round((time.time() - started) / 60, 1)}, ensure_ascii=False), flush=True)

    counts = make_cases(cases, Path(args.out) / "parts", sam=sam, log=log)
    sam.release()
    print(json.dumps(counts))
    return 0 if counts["made"] + counts["there"] else 1


def target_tasks(args: argparse.Namespace) -> int:
    """Let the teacher solve targeted cases and keep those that verify and replay identically."""
    from zion_agent.training.targeted.cases import make_cases, plan_cases

    share, of = (int(n) for n in args.shard.split("/"))
    cases = plan_cases(args.count, args.first_seed, args.only)[share - 1 :: of]
    sam = load_sam(args)

    def log(row: dict[str, Any]) -> None:
        print(json.dumps(row, ensure_ascii=False), flush=True)

    counts = make_cases(cases, Path(args.out) / "parts", sam=sam, log=log)
    sam.release()
    print(json.dumps(counts))
    return 0 if counts["made"] + counts["there"] else 1


def take_over_attempts(args: argparse.Namespace) -> int:
    """Turn a model's failed attempts into recovery examples."""
    from zion_agent.training.targeted.takeover import take_over_all

    sam = load_sam(args)
    counts = take_over_all(args.attempts, Path(args.out) / "parts", sam, model=args.model)
    sam.release()
    print(json.dumps(counts))
    return 0


def merge_dataset(args: argparse.Namespace) -> int:
    """Combine rebuilt parts, for example from several machines, into the training file."""
    from zion_agent.training.reconstruct import merge_parts

    print(json.dumps(merge_parts(Path(args.out) / "parts", Path(args.out) / "sft")))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list")
    listing.add_argument("--recorded", action="store_true", help="only tasks with a committed trajectory")
    merge = sub.add_parser("merge")
    merge.add_argument("--out", default="runtime/dataset", help="directory that contains parts/")
    record = sub.add_parser("record")
    record.add_argument("--tasks", nargs="+", required=True)
    record.add_argument("--out", default=str(ROOT / "trajectories"))
    record.add_argument("--max-attempts", type=int, default=6)
    phrases = sub.add_parser("phrases")
    phrases.add_argument("--tasks", nargs="+", required=True)
    phrases.add_argument("--phrases", nargs="*", default=[], help="tried in addition to the task's own phrase")
    phrases.add_argument("--frames", help="also save the camera frames to this directory")
    rebuild = sub.add_parser("rebuild")
    rebuild.add_argument("--tasks", nargs="+", help="default: every committed trajectory")
    rebuild.add_argument("--trajectories", default=str(ROOT / "trajectories"))
    rebuild.add_argument("--out", default=str(ROOT / "runtime" / "dataset"))
    rebuild.add_argument("--parts-only", action="store_true", help="do not merge the per-task parts")
    rebuild.add_argument("--check-negatives", action="store_true", help="also prove incomplete runs are rejected")
    vary = sub.add_parser("vary")
    vary.add_argument("--count", type=int, default=200, help="how many cases to try; about one in ten fails")
    vary.add_argument("--first-seed", type=int, default=0, help="go on after the cases of an earlier run")
    vary.add_argument("--skills", nargs="*", default=[], help="only these, such as knob cover plug")
    vary.add_argument("--shard", default="1/1", help="2/3 makes the second third, to run three side by side")
    vary.add_argument("--out", default=str(ROOT / "runtime" / "dataset"))
    target = sub.add_parser("target")
    target.add_argument("--count", type=int, default=200, help="how many cases to try, taking the scenarios in turn")
    target.add_argument("--first-seed", type=int, default=0)
    target.add_argument("--only", nargs="*", default=[], help="families such as drawer, or scenarios such as tall_bin")
    target.add_argument("--shard", default="1/1", help="2/4 makes the second quarter")
    takeover = sub.add_parser("takeover")
    takeover.add_argument(
        "--attempts", required=True, help="folder that evaluate_tasks.py wrote with seeds from 5000 to 9999"
    )
    takeover.add_argument("--model", required=True, help="which model made the attempts")
    for command in (target, takeover):
        command.add_argument("--out", default=str(ROOT / "runtime" / "targeted" / "dataset"))
    for command in (record, phrases, rebuild, vary, target, takeover):
        command.add_argument("--sam-dir", default="models/sam3.1")
        command.add_argument("--server", default="", help="address of scripts/model_server.py, whose SAM 3.1 answers")
    args = parser.parse_args()

    from zion_agent.training.tasks_v2 import TASKS_V2

    if args.command not in ("list", "merge"):
        _require_current_code()
        _require_mujoco()
    if args.command == "list":
        recorded = {p.stem for p in (ROOT / "trajectories").glob("*.json")}
        trainable = {t for t, task in TASKS_V2.items() if not task.get("held_out")}
        print(json.dumps(sorted(recorded if args.recorded else trainable)))
        return 0
    if args.command == "merge":
        return merge_dataset(args)
    if args.command == "rebuild":
        return rebuild_dataset(args)
    if args.command == "vary":
        return vary_scenes(args)
    if args.command == "target":
        return target_tasks(args)
    if args.command == "takeover":
        return take_over_attempts(args)
    sam = load_sam(args)
    if args.command == "phrases":
        from zion_agent.training.reconstruct import probe_phrases

        for task_id in args.tasks:
            with tempfile.TemporaryDirectory(prefix="zion_phrases_") as work:
                wanted = list(dict.fromkeys([TASKS_V2[task_id]["target_prompt"], *args.phrases]))
                for row in probe_phrases(task_id, sam, wanted, work, args.frames):
                    print(json.dumps(row), flush=True)
        return 0
    from zion_agent.training.recording import RecordingError, record_trajectory
    from zion_agent.training.trajectories import save

    failed = 0
    for task_id in args.tasks:
        with tempfile.TemporaryDirectory(prefix="zion_record_") as work:
            try:
                print("wrote", save(record_trajectory(task_id, work, sam, max_attempts=args.max_attempts), args.out))
            except RecordingError as exc:
                failed += 1
                print(f"FAILED {exc}", file=sys.stderr)
                _annotate(f"record rejected: {task_id}", str(exc))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
