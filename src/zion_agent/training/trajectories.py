"""Version-controlled tool-call trajectories: format, provenance and validity.

``trajectories/<task_id>.json`` is the authoritative training source. A file holds the
seeds and the exact assistant turns (plan text + tool calls) of one verified episode,
never images or tool results: those are rebuilt by :mod:`zion_agent.training.reconstruct`.

Three validities are tracked separately, each from its own fingerprints:

* **trajectory** - does the recorded action sequence still solve the task? Depends on
  physics, task, tool schemas, control code and verifier.
* **observation** - are generated images / SAM outputs current? Depends on the
  trajectory plus rendering, camera settings and SAM revision.
* **sample** - is the final training row current? Depends on the observation plus the
  system prompt, tool descriptions and row format.

A changed fingerprint means "check", not "discard": trajectories are re-simulated, and
only a failed replay makes one invalid. No LLM is ever called from this module.
"""

from __future__ import annotations

import ast
import hashlib
import json
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TRAJECTORY_DIR = PROJECT_ROOT / "trajectories"
TRAJECTORY_SCHEMA = "zion_agent.tool_trajectory.v1"
# Bump when the layout of generated rows changes.
# v4: assistant plan text trains as reasoning_content inside <think> (thinking always on),
# instead of as plain visible content before the tool calls.
SAMPLE_FORMAT_VERSION = 4

VALID, NEEDS_REPLAY, STALE, INVALID = "valid", "needs_replay", "stale", "invalid"

TRAJECTORY_KEYS = ("physics", "task", "tool_schema", "control", "verifier")
OBSERVATION_KEYS = ("rendering", "observation", "perception")
SAMPLE_KEYS = ("prompt", "tool_text", "sample_format")

_SRC = PROJECT_ROOT / "src" / "zion_agent"
_CONTROL_SOURCES = (
    "mathutil.py",
    "sim/engine.py",
    "sim/compose.py",
    "sim/force_monitor.py",
    "sim/kinematics.py",
    "sim/contact_arm.py",
    "robots/simulation.py",
    "robots/contact_skills.py",
    "robots/closing.py",
    "perception/hand_eye.py",
    "perception/grip_watch.py",
    "perception/wrist_eye.py",
    "robots/end_effector.py",
    "robots/b601_kinematics.py",
    "robots/kinematics.py",
    "robots/cartesian.py",
    "tools/control.py",
    "tools/manipulation.py",
    "tools/geometry.py",
    "tools/end_effector_tools.py",
    "tools/recovery.py",
    "tools/contact_tools.py",
    "tools/visual_grasp.py",
    "tools/grip_views.py",
)
# What turns a scene into the tool results the model reads.
_OBSERVATION_SOURCES = (
    "tools/observation.py",
    "tools/perception_tools.py",
    "perception/base.py",
    "perception/colour_only.py",
    "perception/manager.py",
    "perception/overlay.py",
    "perception/sam31.py",
    "perception/spatial.py",
    "perception/tracker.py",
)
# What turns an episode into a row.
_SAMPLE_SOURCES = ("training/exporter_v2.py", "sim2real.py")
_VERIFIER_SOURCES = ("training/dataset_v2.py", "training/goals_v2.py")
# Errors that a recorded mistake may show. The tools give them before anything moves.
REFUSALS = ("invalid_arguments", "unknown_arm", "unknown_camera")
# Wording-only task fields: changing them cannot affect whether the calls solve the task.
_TASK_WORDING = {"prompt_variations", "prompt_variations_pt_br"}


# Python 3.13 leaves empty fields out unless asked; the same code must have the same hash from 3.12 on.
_DUMP: dict[str, Any] = {"show_empty": True} if sys.version_info >= (3, 13) else {}


class TrajectoryError(Exception):
    """A trajectory file is malformed or missing."""


def digest(obj: Any) -> str:
    """Short SHA-256 of a JSON-serialisable value."""
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def _code_digest(paths: Iterable[Path]) -> str:
    """Hash Python behaviour: comments, docstrings and formatting do not count."""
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
        h.update(path.name.encode() + ast.dump(tree, **_DUMP).encode())
    return h.hexdigest()[:20]


def _array_digest(model: Any, names: Iterable[str], rows: dict[str, np.ndarray] | None = None) -> str:
    h = hashlib.sha256()
    for name in names:
        arr = np.asarray(getattr(model, name))
        if rows and name in rows:
            arr = arr[rows[name]]
        if arr.dtype.kind == "f":
            # Compiled meshes differ in the last bits between CPUs; 1e-5 is far below any tolerance.
            arr = np.round(arr.astype(np.float64), 5) + 0.0
        h.update(f"{name}{arr.shape}".encode() + arr.tobytes())
    return h.hexdigest()[:20]


def physics_fingerprint(model: Any) -> str:
    """Hash only what moves: dynamics, joints, actuators and colliding geometry."""
    collides = (np.asarray(model.geom_contype) != 0) | (np.asarray(model.geom_conaffinity) != 0)
    geom_fields = (
        "geom_type",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_bodyid",
        "geom_friction",
        "geom_contype",
        "geom_conaffinity",
        "geom_condim",
        "geom_solref",
        "geom_solimp",
        "geom_margin",
        "geom_gap",
    )
    fields = (
        "body_parentid",
        "body_pos",
        "body_quat",
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_gravcomp",
        "jnt_type",
        "jnt_pos",
        "jnt_axis",
        "jnt_range",
        "jnt_stiffness",
        "dof_damping",
        "dof_armature",
        "dof_frictionloss",
        "qpos0",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_ctrlrange",
        "actuator_forcerange",
        "actuator_gear",
        "eq_type",
        "eq_data",
        *geom_fields,
    )
    arrays = _array_digest(model, fields, {name: collides for name in geom_fields})
    # Vertices of colliding meshes (type 7) define contact shape.
    mesh_ids = sorted(
        {int(i) for i in np.asarray(model.geom_dataid)[collides & (np.asarray(model.geom_type) == 7)] if i >= 0}
    )
    h = hashlib.sha256()
    for mid in mesh_ids:
        start, count = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        verts = np.round(np.asarray(model.mesh_vert[start : start + count], dtype=np.float64), 5) + 0.0
        h.update(verts.tobytes())
    opt = model.opt
    options = [
        float(opt.timestep),
        [round(float(g), 6) for g in opt.gravity],
        int(opt.integrator),
        int(opt.cone),
        int(opt.solver),
        int(opt.iterations),
        float(opt.impratio),
        int(opt.disableflags),
        int(opt.enableflags),
    ]
    return digest([arrays, h.hexdigest(), options])


def rendering_fingerprint(model: Any) -> str:
    """Hash what only the cameras see: visual geoms, materials, textures, lights, cameras."""
    fields = [
        "geom_rgba",
        "geom_matid",
        "geom_group",
        "geom_type",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "mat_rgba",
        "mat_texid",
        "mat_specular",
        "mat_shininess",
        "mat_reflectance",
        "mat_texrepeat",
        "light_pos",
        "light_dir",
        "light_diffuse",
        "light_ambient",
        "light_specular",
        "light_attenuation",
        "cam_pos",
        "cam_quat",
        "cam_fovy",
        "mesh_vert",
        "tex_data",
    ]
    return _array_digest(model, [f for f in fields if hasattr(model, f)])


def sam_fingerprint(perception_cfg: Any, provider_status: dict[str, Any]) -> dict[str, Any]:
    """Identity of the segmentation actually used (never claims SAM for another provider)."""
    from ..perception.sam31 import SAM31_REPO_ID, SAM31_REVISION

    is_sam = bool(provider_status.get("is_sam31"))
    return {
        "is_sam31": is_sam,
        "repo": SAM31_REPO_ID if is_sam else str(provider_status.get("name") or ""),
        "revision": SAM31_REVISION if is_sam else "",
        "dtype": str(getattr(perception_cfg, "local_dtype", "")),
        "box_threshold": float(perception_cfg.box_threshold),
        "mask_threshold": float(perception_cfg.mask_threshold),
        "max_masks": int(perception_cfg.max_masks),
    }


def current_fingerprints(
    app: Any, task: dict[str, Any], tools: list[dict[str, Any]], used_tools: Iterable[str]
) -> dict[str, str]:
    """Fingerprint every input that a trajectory, its observations or its row depends on."""
    from ..agent.prompt_files import load_prompt

    if getattr(app, "engine", None) is None:
        raise RuntimeError(f"simulation did not start: {getattr(app, 'robot_error', None) or 'no engine/robot system'}")
    used = set(used_tools)
    task_id = str(task["task_id"])
    plugins = _SRC / "training" / "task_plugins"
    plugin = str(task.get("variant_of") or task_id)
    # Tasks of one family share code: bench_knob.py and bench_plug.py both use _bench.py.
    own = [plugins / f"_{plugin.split('_')[0]}.py", plugins / f"{plugin}.py"]
    verifier_sources = [_SRC / p for p in _VERIFIER_SOURCES] + [p for p in own if p.is_file()]
    cfg = app.config
    model = app.engine.model
    schemas = {t["name"]: t.get("input_schema") for t in tools if t.get("name") in used}
    return {
        "physics": physics_fingerprint(model),
        "task": digest({k: v for k, v in task.items() if k not in _TASK_WORDING}),
        "tool_schema": digest(schemas),
        "control": _code_digest(_SRC / p for p in _CONTROL_SOURCES),
        "verifier": _code_digest(verifier_sources),
        "rendering": rendering_fingerprint(model),
        "observation": digest(
            [cfg.sim.render_width, cfg.sim.render_height, _code_digest(_SRC / p for p in _OBSERVATION_SOURCES)]
        ),
        "perception": digest(sam_fingerprint(cfg.perception, app.perception.status())),
        "prompt": digest(load_prompt("agent").text),
        "tool_text": digest(tools),
        "sample_format": digest([SAMPLE_FORMAT_VERSION, _code_digest(_SRC / p for p in _SAMPLE_SOURCES)]),
    }


def software_versions() -> dict[str, str]:
    """Versions of the packages that can change simulation or segmentation output."""
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": platform.python_version()}
    for name in ("mujoco", "numpy", "torch", "transformers", "pillow"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not installed"
    return out


@dataclass
class Validity:
    """Separate verdicts for the three layers, with the fingerprints that changed."""

    trajectory: str
    observation: str
    sample: str
    changed: list[str] = field(default_factory=list)


def assess(recorded: dict[str, str], current: dict[str, str]) -> Validity:
    """Compare fingerprints; each layer is affected only by its own and lower inputs."""
    changed = [k for k in (*TRAJECTORY_KEYS, *OBSERVATION_KEYS, *SAMPLE_KEYS) if recorded.get(k) != current.get(k)]
    trajectory = NEEDS_REPLAY if set(changed) & set(TRAJECTORY_KEYS) else VALID
    # Tool results are part of an observation, so anything that can alter them makes it stale.
    observation = STALE if trajectory != VALID or set(changed) & set(OBSERVATION_KEYS) else VALID
    sample = STALE if observation != VALID or set(changed) & set(SAMPLE_KEYS) else VALID
    return Validity(trajectory, observation, sample, changed)


def validate(record: dict[str, Any]) -> list[str]:
    """Structural problems of one trajectory record (empty list when well formed)."""
    problems = [
        f"missing {k}"
        for k in ("trajectory_id", "task_id", "objective", "seeds", "turns", "provenance")
        if not record.get(k)
    ]
    if record.get("schema") != TRAJECTORY_SCHEMA:
        problems.append(f"schema must be {TRAJECTORY_SCHEMA}")
    for i, turn in enumerate(record.get("turns") or []):
        if set(turn) - {"text", "calls"}:
            problems.append(f"turn {i} has unexpected keys {sorted(set(turn) - {'text', 'calls'})}")
        if not turn.get("calls"):
            problems.append(f"turn {i} has no tool calls")
        for call in turn.get("calls") or []:
            if set(call) - {"refused"} != {"name", "arguments"} or not isinstance(call.get("arguments"), dict):
                problems.append(f"turn {i} call must be {{name, arguments}}, and refused if the tool rejects it")
            if call.get("refused", REFUSALS[0]) not in REFUSALS:
                problems.append(f"turn {i}: a call may only be refused with one of {REFUSALS}")
    refused = any("refused" in c for t in record.get("turns") or [] for c in t.get("calls") or [])
    if (record.get("label") == "recovery") != refused:
        problems.append("a trajectory has the label recovery if, and only if, a call in it is refused")
    missing = [k for k in TRAJECTORY_KEYS if not (record.get("provenance") or {}).get("fingerprints", {}).get(k)]
    if missing:
        problems.append(f"provenance lacks fingerprints: {missing}")
    return problems


def load(task_id: str, directory: str | Path | None = None) -> dict[str, Any]:
    """Load and validate one trajectory."""
    path = Path(directory or TRAJECTORY_DIR) / f"{task_id}.json"
    if not path.is_file():
        raise TrajectoryError(f"No trajectory for {task_id!r} at {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    problems = validate(record)
    if problems:
        raise TrajectoryError(f"{path}: " + "; ".join(problems))
    return record


def load_all(directory: str | Path | None = None) -> list[dict[str, Any]]:
    """Load every trajectory, sorted by task id."""
    root = Path(directory or TRAJECTORY_DIR)
    records = [load(p.stem, root) for p in sorted(root.glob("*.json"))]
    if not records:
        raise TrajectoryError(f"No trajectories in {root}")
    return records


def save(record: dict[str, Any], directory: str | Path | None = None) -> Path:
    """Validate and write one trajectory."""
    problems = validate(record)
    if problems:
        raise TrajectoryError("; ".join(problems))
    root = Path(directory or TRAJECTORY_DIR)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{record['task_id']}.json"
    path.write_text(json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
