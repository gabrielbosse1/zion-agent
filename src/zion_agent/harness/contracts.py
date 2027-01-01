"""Invariant harness contracts: observations, actions, verification and raw episodes.

This module is the single canonical home for the episode-level types every target
(simulation, LeRobot benchmark, real robot, RL training) shares. It deliberately
reuses, never redefines, the existing canonical objects:

* tool definitions / validation / execution stay in :mod:`zion_agent.tools.base`
  (``Tool``, ``ToolRegistry``, ``ToolResult``, ``ToolError``);
* robot state stays in :mod:`zion_agent.robots.base` (``RobotInterface``) — IK is
  required of every robot *execution* adapter (see :func:`require_execution_ik`);
* camera frames stay in :mod:`zion_agent.cameras.base`.

What lives here is only the framing the older code repeated per environment:
what an observation is (with an arbitrary, dynamically discovered camera set),
what an action is (tool call or numeric env action, recorded raw), what
verification is, and the raw-episode record that decouples recordings from any
particular version of the tool-call surface (:class:`ToolView` projections).

A policy (WAM/VLA model, scripted policy, Python policy, language model, or a
human through the UI) is optional: nothing here requires one.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol, runtime_checkable

RAW_EPISODE_SCHEMA = "zion_agent.raw_episode.v1"

# Tool names whose arguments describe a Cartesian IK target (x/y/z + orientation).
POSE_TOOL_NAMES = frozenset({"solve_ik", "move_to_pose", "move_linear", "move_relative"})
JOINT_TOOL_NAMES = frozenset({"move_to_joints", "move_joint", "command_joints"})
GRIPPER_TOOL_NAMES = frozenset({"set_gripper", "grasp_object"})


class HarnessContractError(Exception):
    """Structured contract violation raised by harness adapters.

    Follows the repository convention: a machine-readable ``code``, a human
    ``message`` and JSON-serialisable ``details`` (``to_dict`` round-trips).
    """

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


def _jsonable(value: Any) -> Any:
    """Best-effort JSON-safe copy (numpy arrays become lists via ``tolist``)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return _jsonable(tolist())
        except Exception:  # pragma: no cover - exotic array-likes
            return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


# --------------------------------------------------------------------------- #
# Tool calls (one episode step's request; distinct from the registry's Tool)
# --------------------------------------------------------------------------- #


@dataclass
class ToolCall:
    """One requested tool invocation inside an episode."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "arguments": _jsonable(self.arguments)}
        if self.call_id:
            out["id"] = self.call_id
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCall":
        if not isinstance(data, dict) or not str(data.get("name") or "").strip():
            raise HarnessContractError("invalid_tool_call", f"Not a tool call: {data!r}")
        args = data.get("arguments") or {}
        if isinstance(args, str):  # some providers serialise arguments as JSON text
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        return cls(
            name=str(data["name"]),
            arguments=dict(args) if isinstance(args, dict) else {},
            call_id=str(data.get("id") or data.get("call_id") or ""),
        )


# --------------------------------------------------------------------------- #
# Cameras: dynamic, sensor-agnostic selection (never hard-coded indices)
# --------------------------------------------------------------------------- #


@dataclass
class CameraView:
    """Model-facing description of one camera, whatever its source.

    ``name`` is the source's own id/alias; there is no required ``overhead``,
    no wrist camera is assumed, and RGB-only / depth-only / missing views are
    all representable. ``role`` is descriptive only (never a routing key).
    """

    name: str
    alias: str = ""
    kind: str = ""
    has_rgb: bool = True
    has_depth: bool = False
    width: int = 0
    height: int = 0
    intrinsics: dict[str, Any] | None = None
    camera_pose: dict[str, Any] | None = None
    robot_id: str = ""

    @property
    def role(self) -> str:
        haystack = f"{self.name} {self.alias} {self.kind}".lower()
        if "wrist" in haystack or "pov" in haystack or "hand" in haystack:
            return "wrist"
        if "overhead" in haystack or "top" in haystack:
            return "overhead"
        return "static"

    @property
    def is_wrist(self) -> bool:
        return self.role == "wrist"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "alias": self.alias,
            "kind": self.kind,
            "role": self.role,
            "has_rgb": self.has_rgb,
            "has_depth": self.has_depth,
            "width": self.width,
            "height": self.height,
            "intrinsics": self.intrinsics,
            "camera_pose": self.camera_pose,
            "robot_id": self.robot_id,
        }

    @classmethod
    def from_dict(cls, meta: dict[str, Any]) -> "CameraView":
        """Build from ``CameraManager.list_cameras()``-style metadata."""
        name = str(meta.get("camera_id") or meta.get("name") or meta.get("id") or "")
        return cls(
            name=name,
            alias=str(meta.get("alias") or meta.get("display_name") or ""),
            kind=str(meta.get("kind") or meta.get("source_kind") or ""),
            has_rgb=bool(meta.get("has_rgb", meta.get("supports_rgb", True))),
            has_depth=bool(meta.get("has_depth", meta.get("supports_depth", False))),
            width=int(meta.get("width") or 0),
            height=int(meta.get("height") or 0),
            intrinsics=meta.get("intrinsics") if isinstance(meta.get("intrinsics"), dict) else None,
            camera_pose=meta.get("camera_pose") if isinstance(meta.get("camera_pose"), dict) else None,
            robot_id=str(meta.get("robot_id") or ""),
        )

    @classmethod
    def from_frame(cls, frame: Any) -> "CameraView":
        """Build from a ``CameraFrame``-like object (duck-typed)."""
        return cls(
            name=str(getattr(frame, "camera", "") or ""),
            kind=str(getattr(frame, "source_kind", "") or ""),
            has_rgb=getattr(frame, "rgb", None) is not None or bool(getattr(frame, "has_rgb", False)),
            has_depth=getattr(frame, "depth", None) is not None or bool(getattr(frame, "has_depth", False)),
            width=int(getattr(frame, "width", 0) or 0),
            height=int(getattr(frame, "height", 0) or 0),
            intrinsics=getattr(frame, "intrinsics", None),
            camera_pose=getattr(frame, "camera_pose", None),
        )


def _as_camera_view(item: Any) -> CameraView | None:
    if isinstance(item, CameraView):
        return item
    if isinstance(item, dict):
        view = CameraView.from_dict(item)
        return view if view.name else None
    if isinstance(item, str):
        return CameraView(name=item) if item.strip() else None
    # A CameraFrame (or anything frame-shaped) duck-types through from_frame.
    if hasattr(item, "camera") and (hasattr(item, "rgb") or hasattr(item, "depth")):
        view = CameraView.from_frame(item)
        return view if view.name else None
    return None


def select_cameras(
    cameras: Iterable[Any],
    *,
    prefer_keywords: Iterable[str] = (),
    require_depth: bool = False,
    kinds: Iterable[str] | None = None,
    limit: int | None = None,
) -> list[CameraView]:
    """Select and order cameras from whatever setup actually exists.

    Works for 3D (RGB+depth), 2D-only, wrist-only, static-only, mixed and
    empty setups: entries may be ``CameraView``, metadata dicts, frames or
    plain names. Duplicates are dropped by name. Ordering is stable input
    order, except that cameras matching an earlier ``prefer_keywords`` entry
    (case-insensitive substring of name/alias/kind) sort first. No camera
    index, name or stream is ever assumed to exist.
    """
    wanted_kinds = [str(k).lower() for k in kinds] if kinds else []
    views: list[CameraView] = []
    seen: set[str] = set()
    for item in cameras or []:
        view = _as_camera_view(item)
        if view is None or view.name in seen:
            continue
        if require_depth and not view.has_depth:
            continue
        if wanted_kinds and not any(k in view.kind.lower() or k == view.role for k in wanted_kinds):
            continue
        seen.add(view.name)
        views.append(view)
    keywords = [str(k).lower() for k in prefer_keywords if str(k).strip()]

    def rank(view: CameraView) -> int:
        haystack = f"{view.name} {view.alias} {view.kind}".lower()
        for i, kw in enumerate(keywords):
            if kw in haystack:
                return i
        return len(keywords)

    views.sort(key=rank)  # stable: keeps discovery order inside each rank
    return views[: int(limit)] if limit is not None else views


def cameras_from_manager(manager: Any) -> list[CameraView]:
    """All cameras of a camera-manager-like object (``list_cameras()`` duck type)."""
    if manager is None:
        return []
    list_cameras = getattr(manager, "list_cameras", None)
    if not callable(list_cameras):
        return []
    try:
        return select_cameras(list_cameras())
    except Exception:  # a broken manager must not hide the robot episode
        return []


# --------------------------------------------------------------------------- #
# Observation / verification
# --------------------------------------------------------------------------- #


@dataclass
class Observation:
    """One episode observation: robot state plus whatever cameras exist."""

    task_id: str = ""
    objective: str = ""
    robot_state: dict[str, Any] | None = None
    cameras: dict[str, CameraView] = field(default_factory=dict)
    step_index: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def camera_names(self) -> list[str]:
        return list(self.cameras)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe snapshot (metadata only; pixels are never retained here)."""
        return {
            "task_id": self.task_id,
            "objective": self.objective,
            "robot_state": _jsonable(self.robot_state),
            "cameras": {name: view.to_dict() for name, view in self.cameras.items()},
            "step_index": self.step_index,
            "extra": _jsonable(self.extra),
        }


@dataclass
class Verification:
    """Independent verifier outcome for one episode (never a model's claim)."""

    outcome: str = "failure"  # success | failure | unverified | unknown
    success: bool = False
    checks: list[Any] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "success": self.success,
            "verified": self.outcome not in ("unverified", "unknown"),
            "checks": _jsonable(self.checks),
            "evidence": _jsonable(self.evidence),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Verification":
        """Accept the verifier dict shapes already used across the repo."""
        data = dict(data) if isinstance(data, dict) else {}
        inner: dict[str, Any] = dict(data["verification"]) if isinstance(data.get("verification"), dict) else {}
        outcome = str(data.get("outcome") or inner.get("outcome") or "")
        checks = data.get("checks") or inner.get("checks") or []
        success = bool(data.get("success")) or outcome == "success"
        if not outcome:
            outcome = "success" if success else "failure"
        if isinstance(data.get("evidence"), dict):
            evidence = dict(data["evidence"])
        else:
            known = ("outcome", "success", "checks", "verification", "verified", "evidence")
            evidence = {k: v for k, v in data.items() if k not in known}
        if inner and "verification" not in evidence:
            evidence.setdefault("verification", inner)
        return cls(outcome=outcome, success=success, checks=list(checks), evidence=_jsonable(evidence))


# --------------------------------------------------------------------------- #
# Raw actions and steps (recorded independently of the tool-call surface)
# --------------------------------------------------------------------------- #


@dataclass
class RawAction:
    """One recorded action, kept raw so tool renames never invalidate it.

    For tool-driven episodes, ``tool_name``/``arguments`` are the *recorded*
    (canonical-at-record-time) call; the IK/joint/gripper projections are
    extracted once here so a later :class:`ToolView` can re-project the call
    without touching the recording. For numeric (RL/gym) episodes, ``kind``
    is ``"env_action"`` and ``raw_action`` holds the action values.
    """

    kind: str  # ik_pose | joints | gripper | tool | env_action
    tool_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    position_m: list[float] | None = None
    quaternion_wxyz: list[float] | None = None
    joint_positions_deg: dict[str, float] = field(default_factory=dict)
    gripper_open_percent: float | None = None
    raw_action: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "tool_name": self.tool_name,
            "arguments": _jsonable(self.arguments),
            "position_m": self.position_m,
            "quaternion_wxyz": self.quaternion_wxyz,
            "joint_positions_deg": _jsonable(self.joint_positions_deg),
            "gripper_open_percent": self.gripper_open_percent,
            "raw_action": _jsonable(self.raw_action),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RawAction":
        return cls(
            kind=str(data.get("kind") or "tool"),
            tool_name=str(data.get("tool_name") or ""),
            arguments=dict(data.get("arguments") or {}),
            position_m=list(data["position_m"]) if isinstance(data.get("position_m"), list) else None,
            quaternion_wxyz=list(data["quaternion_wxyz"]) if isinstance(data.get("quaternion_wxyz"), list) else None,
            joint_positions_deg={str(k): float(v) for k, v in (data.get("joint_positions_deg") or {}).items()},
            gripper_open_percent=(
                float(data["gripper_open_percent"]) if data.get("gripper_open_percent") is not None else None
            ),
            raw_action=data.get("raw_action"),
        )

    @classmethod
    def from_tool_call(cls, call: ToolCall | dict[str, Any]) -> "RawAction":
        tc = call if isinstance(call, ToolCall) else ToolCall.from_dict(call)
        args = tc.arguments
        position: list[float] | None = None
        if all(isinstance(args.get(k), (int, float)) and not isinstance(args.get(k), bool) for k in ("x", "y", "z")):
            position = [float(args["x"]), float(args["y"]), float(args["z"])]
        quat = args.get("quaternion") if isinstance(args.get("quaternion"), (list, tuple)) else None
        joints: dict[str, float] = {}
        for key in ("positions", "joint_positions_deg", "positions_deg"):
            raw = args.get(key)
            if isinstance(raw, dict):
                joints = {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}
                break
        gripper: float | None = None
        for key in ("open_percent", "gripper_open_percent"):
            if isinstance(args.get(key), (int, float)):
                gripper = float(args[key])
                break
        if tc.name in POSE_TOOL_NAMES:
            kind = "ik_pose"
        elif tc.name in JOINT_TOOL_NAMES:
            kind = "joints"
        elif tc.name in GRIPPER_TOOL_NAMES:
            kind = "gripper"
        else:
            kind = "tool"
        return cls(
            kind=kind,
            tool_name=tc.name,
            arguments=dict(args),
            position_m=position,
            quaternion_wxyz=[float(v) for v in quat] if quat is not None else None,
            joint_positions_deg=joints,
            gripper_open_percent=gripper,
        )

    @classmethod
    def from_value(cls, action: Any) -> "RawAction":
        """Record a numeric environment action (RL/gym flavour) verbatim."""
        return cls(kind="env_action", raw_action=_jsonable(action))

    def to_tool_call(self, view: "ToolView | None" = None) -> ToolCall | None:
        """The tool call this action projects to (``None`` for numeric actions)."""
        if self.kind == "env_action" or not self.tool_name:
            return None
        call = ToolCall(name=self.tool_name, arguments=dict(self.arguments))
        return view.project(call) if view is not None else call


@dataclass
class RawStep:
    """One recorded step: observation seen, action taken, result returned."""

    index: int
    action: RawAction
    turn_index: int = 0
    text: str = ""
    result: dict[str, Any] | None = None
    observation: dict[str, Any] | None = None
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "turn_index": self.turn_index,
            "text": self.text,
            "action": self.action.to_dict(),
            "result": _jsonable(self.result),
            "observation": _jsonable(self.observation),
            "ts": self.ts,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RawStep":
        return cls(
            index=int(data.get("index") or 0),
            action=RawAction.from_dict(data.get("action") or {}),
            turn_index=int(data.get("turn_index") or 0),
            text=str(data.get("text") or ""),
            result=data.get("result") if isinstance(data.get("result"), dict) else None,
            observation=data.get("observation") if isinstance(data.get("observation"), dict) else None,
            ts=float(data.get("ts") or 0.0),
        )


@dataclass
class RawEpisode:
    """A complete recorded episode, independent of any tool-surface version."""

    episode_id: str
    task_id: str = ""
    objective: str = ""
    robot_id: str = ""
    environment: str = ""
    seed: int | None = None
    steps: list[RawStep] = field(default_factory=list)
    verification: Verification | None = None
    final_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    schema: str = RAW_EPISODE_SCHEMA

    def add_step(
        self,
        action: RawAction,
        *,
        result: dict[str, Any] | None = None,
        observation: Observation | dict[str, Any] | None = None,
        turn_index: int | None = None,
        text: str = "",
    ) -> RawStep:
        step = RawStep(
            index=len(self.steps),
            action=action,
            turn_index=len(self.steps) if turn_index is None else int(turn_index),
            text=text,
            result=_jsonable(result),
            observation=observation.to_dict() if isinstance(observation, Observation) else _jsonable(observation),
        )
        self.steps.append(step)
        return step

    def tool_calls(self, view: "ToolView | None" = None) -> list[ToolCall]:
        """Project every recorded tool step to (possibly renamed) tool calls."""
        calls: list[ToolCall] = []
        for step in self.steps:
            call = step.action.to_tool_call(view)
            if call is not None:
                calls.append(call)
        return calls

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "episode_id": self.episode_id,
            "task_id": self.task_id,
            "objective": self.objective,
            "robot_id": self.robot_id,
            "environment": self.environment,
            "seed": self.seed,
            "steps": [s.to_dict() for s in self.steps],
            "verification": self.verification.to_dict() if self.verification else None,
            "final_text": self.final_text,
            "metadata": _jsonable(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RawEpisode":
        verification = data.get("verification")
        return cls(
            episode_id=str(data.get("episode_id") or ""),
            task_id=str(data.get("task_id") or ""),
            objective=str(data.get("objective") or ""),
            robot_id=str(data.get("robot_id") or ""),
            environment=str(data.get("environment") or ""),
            seed=data.get("seed") if isinstance(data.get("seed"), int) else None,
            steps=[RawStep.from_dict(s) for s in data.get("steps") or []],
            verification=Verification.from_dict(verification) if isinstance(verification, dict) else None,
            final_text=str(data.get("final_text") or ""),
            metadata=dict(data.get("metadata") or {}),
            schema=str(data.get("schema") or RAW_EPISODE_SCHEMA),
        )

    def to_json_file(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        return target

    @classmethod
    def from_json_file(cls, path: str | Path) -> "RawEpisode":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def new_episode_id(environment: str, task_id: str, seed: int | None) -> str:
    slug = f"{environment or 'episode'}_{task_id or 'task'}_{seed if seed is not None else 'noseed'}"
    return f"{slug}_{uuid.uuid4().hex[:8]}"


# --------------------------------------------------------------------------- #
# Tool views: versioned projections over raw recordings (no re-recording)
# --------------------------------------------------------------------------- #


@dataclass
class ToolView:
    """A versioned view of the tool-call surface applied over raw episodes.

    Renaming a tool or one of its arguments is a new view, not a new dataset:
    raw episodes keep the identifiers they were recorded with, and replay /
    training project them through the current view.
    """

    version: str = "v1"
    tool_renames: dict[str, str] = field(default_factory=dict)  # recorded name -> current name
    argument_renames: dict[str, dict[str, str]] = field(default_factory=dict)  # recorded tool -> {old: new}
    drop_arguments: dict[str, list[str]] = field(default_factory=dict)  # recorded tool -> [arguments to drop]

    def project(self, call: ToolCall) -> ToolCall:
        args = dict(call.arguments)
        for old in self.drop_arguments.get(call.name, []):
            args.pop(old, None)
        renames = self.argument_renames.get(call.name, {})
        if renames:
            args = {renames.get(k, k): v for k, v in args.items()}
        return ToolCall(name=self.tool_renames.get(call.name, call.name), arguments=args, call_id=call.call_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "tool_renames": dict(self.tool_renames),
            "argument_renames": {k: dict(v) for k, v in self.argument_renames.items()},
            "drop_arguments": {k: list(v) for k, v in self.drop_arguments.items()},
        }


# --------------------------------------------------------------------------- #
# Policies are optional; IK is not (for robot execution adapters)
# --------------------------------------------------------------------------- #


@runtime_checkable
class Policy(Protocol):
    """Anything that can choose the next tool calls from an observation.

    A WAM/VLA backend, an LLM agent, a scripted expert or a Python policy can
    all sit behind this. ``None`` is always acceptable to the harness: episodes
    can be driven by a person, the UI, or a recording, with no model at all.
    """

    def act(self, observation: Observation) -> list[ToolCall] | ToolCall | None:
        """Return the next tool call(s), or ``None``/``[]`` to stop the episode."""
        ...


def as_policy(policy: Any) -> Any:
    """Normalise a callable, a ``Policy`` object or ``None`` to ``act(observation)``."""
    if policy is None:
        return None
    act = getattr(policy, "act", None)
    if callable(act):
        return act
    if callable(policy):
        return policy
    raise HarnessContractError(
        "invalid_policy", "A policy must be callable or provide act(observation); None is also allowed."
    )


def require_execution_ik(robot: Any) -> Any:
    """Enforce the harness rule: robot execution adapters must provide IK.

    Raises :class:`HarnessContractError` (``ik_unavailable``) unless the robot
    both overrides ``solve_ik`` and advertises IK support. Jointless benchmark
    hands and the physics-free mock are not execution adapters and are exempt
    at their own adapter layer, where the exemption is recorded explicitly.
    """
    if robot is None:
        raise HarnessContractError("ik_unavailable", "No robot was given, so inverse kinematics cannot be checked.")
    from ..robots.base import RobotInterface

    if type(robot).solve_ik is RobotInterface.solve_ik:
        raise HarnessContractError(
            "ik_unavailable",
            f"{type(robot).__name__} does not implement solve_ik; IK is required for robot execution adapters.",
        )
    supports = None
    get_capabilities = getattr(robot, "get_capabilities", None)
    if callable(get_capabilities):
        try:
            supports = getattr(get_capabilities(), "supports_ik", None)
        except Exception:
            supports = None
    if supports is None:
        get_info = getattr(robot, "get_info", None)
        if callable(get_info):
            try:
                supports = bool(get_info().get("supports_cartesian"))
            except Exception:
                supports = False
    if not supports:
        raise HarnessContractError(
            "ik_unavailable",
            f"{type(robot).__name__} reports no IK support; IK is required for robot execution adapters.",
        )
    return robot
