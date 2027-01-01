"""Dataset freshness stamp: force a dataset rebuild after dataset-affecting commits.

The committed trajectories in ``trajectories/`` are only tool calls; the training
dataset is rebuilt from them (MuJoCo replay + SAM 3.1, see
``scripts/trajectories.py rebuild``). Code, prompt or tool-schema changes can
silently invalidate that rebuild. This module is the gate against forgetting:

* :func:`dataset_code_fingerprints` hashes every input a rebuild depends on,
  reusing the exact source lists and AST digest of
  :mod:`zion_agent.training.trajectories` (so docstring/formatting-only edits do
  not count, exactly as for per-trajectory fingerprints).
* :func:`write_stamp` records those fingerprints, the commit they were taken
  at, and the rebuild command — ``configs/dataset_stamp.json``, committed.
* :func:`check_stamp` compares the committed stamp against the current tree.
  Any drift means the dataset must be rebuilt and the stamp rewritten
  (``python scripts/trajectories.py rebuild --out runtime/dataset`` followed by
  ``python scripts/check_dataset_freshness.py --write-stamp``), then both
  committed.

The stamp is enforced by CI (``basic.yml`` quality job on every PR and push to
``main``, plus ``dataset-freshness.yml`` on ``main``) and locally by the
``.githooks/pre-push`` hook. Nothing here runs MuJoCo or SAM: the gate is fast
enough for every push, while the rebuild it forces remains the existing
replay pipeline.
"""

from __future__ import annotations

import ast
import hashlib
import json
import platform
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from . import trajectories as _trajectories

STAMP_SCHEMA = "zion_agent.dataset_stamp.v1"
REBUILD_COMMAND = "python scripts/trajectories.py rebuild --out runtime/dataset"
STAMP_COMMAND = "python scripts/check_dataset_freshness.py --write-stamp"

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_STAMP_PATH = PROJECT_ROOT / "configs" / "dataset_stamp.json"


def _head_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.TimeoutExpired):  # pragma: no cover - git-less environments
        return "unknown"
    commit = out.stdout.strip()
    return commit if out.returncode == 0 and commit else "unknown"


def _registry_tools() -> list[dict[str, Any]]:
    """Model-facing tool definitions from a bare registry (no robot attached).

    Deterministic: ``ToolRegistry.list()`` sorts by category/name and the
    robot-selector enum injection only happens when a robot system is attached,
    so this is the same on every machine for the same code.
    """
    from ..tools import ToolRegistry, register_builtin_tools

    return [tool.to_dict() for tool in register_builtin_tools(ToolRegistry()).list()]


# AST fields that appear/disappear between Python versions (3.12 added
# ``type_params`` to def/class nodes) would make the same source hash
# differently on a contributor's 3.11 machine and CI's 3.12. The stamp is
# written locally but verified in CI, so the dump must be version-stable:
# serialize like ``ast.dump(include_attributes=False)`` but skip these fields.
_VOLATILE_AST_FIELDS = frozenset({"type_params", "type_comment"})


def _stable_dump(node: Any) -> str:
    if isinstance(node, ast.AST):
        fields = ",".join(
            f"{name}={_stable_dump(getattr(node, name, None))}"
            for name in node._fields
            if name not in _VOLATILE_AST_FIELDS
        )
        return f"{type(node).__name__}({fields})"
    if isinstance(node, list):
        return "[" + ",".join(_stable_dump(item) for item in node) + "]"
    return repr(node)


def _stable_code_digest(paths: Iterable[Path]) -> str:
    """Same contract as ``trajectories._code_digest`` (docstrings/formatting
    excluded) but stable across Python minor versions."""
    h = hashlib.sha256()
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if (
                isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                node.body = body[1:] or [ast.Pass()]
        h.update(path.name.encode() + _stable_dump(tree).encode())
    return h.hexdigest()[:20]


def dataset_code_fingerprints(tools: list[dict[str, Any]] | None = None) -> dict[str, str]:
    """Fingerprint every rebuild input that can be hashed without a simulation.

    Keys mirror the per-trajectory fingerprints in
    :meth:`zion_agent.training.trajectories.current_fingerprints` for the layers
    computable from source alone: ``control``, ``observation`` (code only),
    ``verifier``, ``sample_format``, ``prompt``, ``tool_text`` and
    ``tool_schema``. Physics/rendering/perception fingerprints need a compiled
    scene and SAM and stay per-trajectory, where they already live.
    """
    src = _trajectories._SRC
    digest = _trajectories.digest
    code_digest = _stable_code_digest
    from ..agent.prompt_files import load_prompt

    tool_list = _registry_tools() if tools is None else tools
    schemas = {str(t["name"]): t.get("input_schema") for t in tool_list if t.get("name")}
    return {
        "control": code_digest(src / p for p in _trajectories._CONTROL_SOURCES),
        "observation": code_digest(src / p for p in _trajectories._OBSERVATION_SOURCES),
        "verifier": code_digest(src / p for p in _trajectories._VERIFIER_SOURCES),
        "sample_format": digest(
            [_trajectories.SAMPLE_FORMAT_VERSION, code_digest(src / p for p in _trajectories._SAMPLE_SOURCES)]
        ),
        "prompt": digest(load_prompt("agent").text),
        "tool_text": digest(tool_list),
        "tool_schema": digest(schemas),
        # The harness episode/dataset layer records and replays trajectories, so it
        # is a rebuild input even though it sits outside trajectories.py's own lists.
        "harness": code_digest(sorted((src / "harness").rglob("*.py"))),
    }


def dataset_affecting_paths() -> list[str]:
    """Repo-relative paths whose change can invalidate a dataset rebuild.

    Used by docs and mirrored by the ``dataset-freshness`` workflow's path
    filter; the authoritative lists themselves live in
    :mod:`zion_agent.training.trajectories`.
    """
    paths = [f"src/zion_agent/{p}" for p in _trajectories._CONTROL_SOURCES]
    paths += [f"src/zion_agent/{p}" for p in _trajectories._OBSERVATION_SOURCES]
    paths += [f"src/zion_agent/{p}" for p in _trajectories._SAMPLE_SOURCES]
    paths += [f"src/zion_agent/{p}" for p in _trajectories._VERIFIER_SOURCES]
    paths += [
        "configs/prompts/**",
        "trajectories/**",
        "src/zion_agent/harness/**",
        "src/zion_agent/training/trajectories.py",
        "src/zion_agent/training/dataset_stamp.py",
        "src/zion_agent/training/reconstruct.py",
        "scripts/trajectories.py",
        "scripts/check_dataset_freshness.py",
        "configs/dataset_stamp.json",
    ]
    return sorted(set(paths))


@dataclass
class StampReport:
    """Outcome of comparing the committed stamp with the current tree."""

    fresh: bool
    changed: list[str] = field(default_factory=list)
    stamped: dict[str, str] = field(default_factory=dict)
    current: dict[str, str] = field(default_factory=dict)
    stamp_commit: str = ""
    head_commit: str = ""
    stamp_python: str = ""
    missing: bool = False
    malformed: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "fresh": self.fresh,
            "changed": self.changed,
            "missing": self.missing,
            "malformed": self.malformed,
            "stamp_commit": self.stamp_commit,
            "head_commit": self.head_commit,
            "stamp_python": self.stamp_python,
            "current_python": platform.python_version(),
            "stamped_fingerprints": self.stamped,
            "current_fingerprints": self.current,
        }


def _trajectory_count() -> int:
    return len(list(_trajectories.TRAJECTORY_DIR.glob("*.json")))


def write_stamp(path: str | Path | None = None, *, tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Record current fingerprints as the last-verified dataset baseline."""
    target = Path(path or DEFAULT_STAMP_PATH)
    stamp: dict[str, Any] = {
        "schema": STAMP_SCHEMA,
        "built_from_commit": _head_commit(),
        "python": platform.python_version(),
        "trajectory_count": _trajectory_count(),
        "fingerprints": dataset_code_fingerprints(tools),
        "rebuild_command": REBUILD_COMMAND,
        "stamp_command": STAMP_COMMAND,
        "notes": (
            "Written after rebuilding the dataset from trajectories/ (or verifying by replay). "
            "CI and the pre-push hook fail while these fingerprints differ from the tree: "
            "rebuild, rewrite this stamp, and commit both."
        ),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(stamp, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return stamp


def load_stamp(path: str | Path | None = None) -> dict[str, Any] | None:
    target = Path(path or DEFAULT_STAMP_PATH)
    if not target.is_file():
        return None
    return json.loads(target.read_text(encoding="utf-8"))


def check_stamp(path: str | Path | None = None, *, tools: list[dict[str, Any]] | None = None) -> StampReport:
    """Compare the committed stamp with the current tree (no simulation needed)."""
    current = dataset_code_fingerprints(tools)
    head = _head_commit()
    try:
        stamp = load_stamp(path)
    except (OSError, json.JSONDecodeError) as exc:
        return StampReport(fresh=False, current=current, head_commit=head, malformed=f"{type(exc).__name__}: {exc}")
    if stamp is None:
        return StampReport(fresh=False, current=current, head_commit=head, missing=True)
    if str(stamp.get("schema") or "") != STAMP_SCHEMA:
        return StampReport(
            fresh=False,
            current=current,
            head_commit=head,
            stamp_commit=str(stamp.get("built_from_commit") or ""),
            malformed=f"schema must be {STAMP_SCHEMA}",
        )
    stamped: dict[str, Any] = dict(stamp["fingerprints"]) if isinstance(stamp.get("fingerprints"), dict) else {}
    changed = sorted(k for k in set(stamped) | set(current) if stamped.get(k) != current.get(k))
    return StampReport(
        fresh=not changed,
        changed=changed,
        stamped={str(k): str(v) for k, v in stamped.items()},
        current=current,
        stamp_commit=str(stamp.get("built_from_commit") or ""),
        head_commit=head,
        stamp_python=str(stamp.get("python") or ""),
    )


def rebuild_instructions(report: StampReport) -> str:
    """The exact remedy printed by every failing gate."""
    lines = [
        "Dataset rebuild required: dataset-affecting inputs changed since the dataset was last built.",
        f"  changed fingerprints: {', '.join(report.changed) or '(stamp missing/malformed)'}",
    ]
    if report.stamp_python and report.stamp_python != platform.python_version():
        lines.append(
            f"  note: stamp was written under Python {report.stamp_python}, this is {platform.python_version()}; "
            "fingerprints are version-normalized AST digests, so this mismatch means real code drift."
        )
    lines += [
        "  1. Rebuild the dataset from the committed trajectories:",
        f"       {REBUILD_COMMAND}",
        "  2. Rewrite the freshness stamp and commit it with any trajectory changes:",
        f"       {STAMP_COMMAND}",
        "       git add trajectories configs/dataset_stamp.json",
    ]
    return "\n".join(lines)
