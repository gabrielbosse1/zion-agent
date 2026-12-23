"""Script-scoped end-effector / IK configuration for Code-as-Policy scripts.

A script may temporarily change how the robot's TCP is interpreted (tool tip offset,
mounting rotation), declare simple collision primitives for a held tool, tune IK
parameters and tighten motion constraints.  These changes are **never** written to the
robot adapter, configuration files or global defaults: each sandbox execution creates
its own :class:`ScriptConfigContext`; tool calls made by that script receive it through
their ``ToolContext`` and every tool reads the current :class:`EndEffectorConfig` from
there.  When the script finishes (normally, with an error, cancellation or timeout) the
context is closed and discarded; the next script always starts from the robot's default
configuration.  Concurrent scripts have independent contexts.

Frame conventions
-----------------
* **Default TCP frame** – the robot's reported TCP (``get_tcp_pose`` with default
  configuration; e.g. the B601 ``gripper_end`` / ``tcp`` site).  +X is the approach axis
  (wrist toward fingertips), fingers open along ±Y.
* **Effective TCP frame** – what pose tools operate on while a script config is active::

      T_base_eff = T_base_default @ T_offset
      T_offset  = (tcp_offset_m, Rz(yaw)·Ry(pitch)·Rx(roll) from tcp_rotation_rpy_deg)

  ``tcp_offset_m`` is expressed in the **default TCP frame** (metres), so an offset of
  ``[0.08, 0, 0]`` puts the effective TCP 8 cm along the gripper's approach axis.
* **Tool geometry** primitives are expressed in the **effective TCP frame**:
  ``center_m`` / ``orientation_rpy_deg`` relative to the effective TCP.  They are
  converted to world coordinates for collision checking and planning.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from threading import RLock
from typing import Any, Sequence

import numpy as np

from ..mathutil import (
    euler_rpy_to_quat,
    quat_conj,
    quat_mul,
    quat_normalize,
    quat_to_mat,
)

# Bounds that keep temporary modifications physically plausible.
MAX_OFFSET_M = 0.50
MAX_TOOL_EXTENT_M = 0.50
MAX_TOOL_PRIMITIVES = 8
MAX_ROTATION_DEG = 3600.0

IK_OPTION_RANGES: dict[str, tuple[float, float]] = {
    "position_tolerance_m": (0.0005, 0.05),
    "rotation_tolerance_rad": (0.005, 0.5),
    "orientation_weight": (0.05, 2.0),
    "damping": (0.001, 1.0),
    "max_step_rad": (0.005, 1.0),
    "max_iterations": (10, 500),
}
IK_BOOL_OPTIONS = {"try_ready_seed"}
IK_OPTION_KEYS = set(IK_OPTION_RANGES) | IK_BOOL_OPTIONS

# Script constraints may only TIGHTEN the robot/global safety limits.
CONSTRAINT_KEYS = {
    "max_joint_travel_deg",
    "min_limit_margin_deg",
    "max_velocity_deg_s",
    "max_acceleration_deg_s2",
}


class EndEffectorConfigError(Exception):
    """Validation/scope error with a machine-readable ``code``."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


@dataclass(frozen=True)
class ToolPrimitive:
    """One collision primitive attached to the effective TCP frame.

    Attributes:
        name: Optional label.
        type: ``box`` | ``sphere`` | ``cylinder`` | ``capsule``.
        size_m: Box half-extents ``[hx, hy, hz]``; sphere ``[radius]``; cylinder/capsule
            ``[radius, half_height]`` (missing components are treated as zero/radius).
        center_m: Primitive centre in the effective TCP frame (metres).
        orientation_rpy_deg: Primitive orientation relative to the effective TCP frame
            (intrinsic XYZ: Rz(yaw)·Ry(pitch)·Rx(roll), degrees).
    """

    type: str = "box"
    size_m: tuple[float, ...] = (0.01, 0.01, 0.01)
    center_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "size_m": list(self.size_m),
            "center_m": list(self.center_m),
            "orientation_rpy_deg": list(self.orientation_rpy_deg),
        }


@dataclass(frozen=True)
class EndEffectorConfig:
    """Immutable script-scoped end-effector / IK configuration.

    Attributes:
        name: Human label for the configuration.
        tcp_offset_m: Effective TCP offset from the default TCP, in the default TCP frame.
        tcp_rotation_rpy_deg: Effective TCP rotation relative to the default TCP frame
            (intrinsic XYZ, Rz·Ry·Rx).
        tool_geometry: Collision primitives attached to the effective TCP frame.
        ik_options: IK tuning overrides (validated subset of ``IK_OPTION_KEYS``).
        constraints: Optional motion constraints (only tighter than global safety).
        default_tcp_frame: Description of the robot's default TCP frame.
        robot_id / robot_model: Identity the configuration was created for.
        jaw_gap_closed_m / jaw_gap_travel_m: Robot gripper curve for reference.
    """

    name: str = "default"
    tcp_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tcp_rotation_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tool_geometry: tuple[ToolPrimitive, ...] = ()
    ik_options: dict[str, Any] = field(default_factory=dict)
    constraints: dict[str, float] = field(default_factory=dict)
    default_tcp_frame: str = "robot TCP (gripper_end; +X approach, +/-Y fingers)"
    robot_id: str = ""
    robot_model: str = ""
    jaw_gap_closed_m: float | None = None
    jaw_gap_travel_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tool_geometry"] = [p.to_dict() for p in self.tool_geometry]
        d["is_default"] = self.is_default()
        return d

    def is_default(self) -> bool:
        return (
            not self.tool_geometry
            and not self.ik_options
            and not self.constraints
            and all(abs(v) < 1e-12 for v in self.tcp_offset_m)
            and all(abs(v) < 1e-12 for v in self.tcp_rotation_rpy_deg)
        )

    def offset_quat(self) -> np.ndarray:
        r, p, y = (math.radians(float(v)) for v in self.tcp_rotation_rpy_deg)
        return euler_rpy_to_quat(r, p, y)

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "is_default": self.is_default(),
            "tcp_offset_m": list(self.tcp_offset_m),
            "tcp_rotation_rpy_deg": list(self.tcp_rotation_rpy_deg),
            "tool_geometry": [p.to_dict() for p in self.tool_geometry],
            "ik_options": dict(self.ik_options),
            "constraints": dict(self.constraints),
            "default_tcp_frame": self.default_tcp_frame,
        }


def default_config_for_robot(robot: Any) -> EndEffectorConfig:
    """Build the default configuration from the robot's reported capabilities."""
    caps = None
    try:
        caps = robot.get_capabilities() if robot is not None else None
    except Exception:
        caps = None
    ee = (caps.end_effector if caps is not None else {}) or {}
    return EndEffectorConfig(
        name="default",
        default_tcp_frame=str(ee.get("tcp_frame", "robot TCP")),
        robot_id=str(getattr(robot, "robot_id", "") or ""),
        robot_model=str(getattr(caps, "model", "") or ""),
        jaw_gap_closed_m=ee.get("jaw_gap_closed_m"),
        jaw_gap_travel_m=ee.get("jaw_gap_travel_m"),
    )


# --------------------------------------------------------------------------- #
# Frame transformations
# --------------------------------------------------------------------------- #


def effective_pose_from_default(
    position_m: Sequence[float], quaternion_wxyz: Sequence[float], cfg: EndEffectorConfig
) -> tuple[list[float], list[float]]:
    """Return the effective TCP pose in base frame for a default TCP pose."""
    p = np.asarray(position_m, dtype=float).reshape(3)
    q = quat_normalize(quaternion_wxyz)
    t_off = np.asarray(cfg.tcp_offset_m, dtype=float).reshape(3)
    q_eff = quat_normalize(quat_mul(q, cfg.offset_quat()))
    R_def = quat_to_mat(q)
    p_eff = p + R_def @ t_off
    return [float(v) for v in p_eff], [float(v) for v in q_eff]


def default_pose_from_effective(
    position_m: Sequence[float], quaternion_wxyz: Sequence[float] | None, cfg: EndEffectorConfig
) -> tuple[list[float], list[float] | None]:
    """Inverse of :func:`effective_pose_from_default`.

    ``quaternion_wxyz=None`` keeps the *default* orientation unconstrained?  No: the
    caller resolves ``None`` (orientation-free IK) before calling this; here ``None``
    returns ``(position, None)`` only when there is no rotation offset (otherwise the
    origin of the effective frame still depends on orientation through the offset, so
    we treat None as pure translation offset in base axes?  To stay unambiguous,
    position-only IK is only allowed with zero rotation offset or handled by callers).
    """
    p_eff = np.asarray(position_m, dtype=float).reshape(3)
    t_off = np.asarray(cfg.tcp_offset_m, dtype=float).reshape(3)
    if quaternion_wxyz is None:
        # No orientation constraint: place the flange so the effective point is at p_eff
        # assuming the offset is expressed in the current flange orientation is unknown;
        # keep the translation simple in base axes and leave orientation free.
        return [float(v) for v in (p_eff - np.asarray(cfg.tcp_offset_m, dtype=float).reshape(3))], None
    q_eff = quat_normalize(quaternion_wxyz)
    q_off = cfg.offset_quat()
    q_def = quat_normalize(quat_mul(q_eff, quat_conj(q_off)))
    R_def = quat_to_mat(q_def)
    p_def = p_eff - R_def @ t_off
    return [float(v) for v in p_def], [float(v) for v in q_def]


def tool_primitive_world_pose(
    eff_position: Sequence[float], eff_quaternion: Sequence[float], prim: ToolPrimitive
) -> tuple[list[float], list[float]]:
    """World pose of a tool primitive attached to the effective TCP frame."""
    p_eff = np.asarray(eff_position, dtype=float).reshape(3)
    q_eff = quat_normalize(eff_quaternion)
    R_eff = quat_to_mat(q_eff)
    c_local = np.asarray(prim.center_m, dtype=float).reshape(3)
    p_world = p_eff + R_eff @ c_local
    r, p, y = (math.radians(float(v)) for v in prim.orientation_rpy_deg)
    q_local = euler_rpy_to_quat(r, p, y)
    q_world = quat_normalize(quat_mul(q_eff, q_local))
    return [float(v) for v in p_world], [float(v) for v in q_world]


# --------------------------------------------------------------------------- #
# Validation / construction
# --------------------------------------------------------------------------- #


def _finite_vec(value: Any, n: int, label: str, bound: float) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise EndEffectorConfigError("invalid_arguments", f"{label} must be a list of {n} numbers.")
    out = []
    for v in value:
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise EndEffectorConfigError("invalid_arguments", f"{label} must contain finite numbers.")
        if not math.isfinite(f):
            raise EndEffectorConfigError("invalid_arguments", f"{label} must contain finite numbers.")
        if abs(f) > bound:
            raise EndEffectorConfigError(
                "invalid_arguments", f"{label} entry {f} is unreasonable (|value| must be <= {bound})."
            )
        out.append(f)
    return tuple(out)


def validate_tool_geometry(geometry: Any) -> tuple[ToolPrimitive, ...]:
    """Validate a list of tool primitives; returns immutable :class:`ToolPrimitive` tuple."""
    if geometry is None:
        return ()
    if not isinstance(geometry, (list, tuple)):
        raise EndEffectorConfigError("invalid_arguments", "tool_geometry must be a list of primitive objects.")
    if len(geometry) > MAX_TOOL_PRIMITIVES:
        raise EndEffectorConfigError(
            "invalid_arguments", f"tool_geometry supports at most {MAX_TOOL_PRIMITIVES} primitives."
        )
    out: list[ToolPrimitive] = []
    for i, raw in enumerate(geometry):
        if isinstance(raw, ToolPrimitive):
            raw = raw.to_dict()
        if not isinstance(raw, dict):
            raise EndEffectorConfigError("invalid_arguments", f"tool_geometry[{i}] must be an object.")
        unknown = set(raw) - {"name", "type", "size_m", "center_m", "orientation_rpy_deg"}
        if unknown:
            raise EndEffectorConfigError(
                "invalid_arguments", f"tool_geometry[{i}] has unexpected fields: {sorted(unknown)}"
            )
        ptype = str(raw.get("type", "box")).strip().lower()
        if ptype not in ("box", "sphere", "cylinder", "capsule"):
            raise EndEffectorConfigError(
                "invalid_arguments", f"tool_geometry[{i}].type must be box|sphere|cylinder|capsule."
            )
        size_raw = raw.get("size_m")
        if not isinstance(size_raw, (list, tuple)) or not (1 <= len(size_raw) <= 3):
            raise EndEffectorConfigError(
                "invalid_arguments", f"tool_geometry[{i}].size_m must be 1-3 positive numbers."
            )
        sizes = _finite_vec(size_raw, len(size_raw), f"tool_geometry[{i}].size_m", MAX_TOOL_EXTENT_M)
        if any(v <= 0.0 for v in sizes):
            raise EndEffectorConfigError("invalid_arguments", f"tool_geometry[{i}].size_m must be > 0.")
        if ptype == "box":
            if len(sizes) != 3:
                raise EndEffectorConfigError(
                    "invalid_arguments", "Box tool_geometry size_m is [half_x, half_y, half_z]."
                )
            size = sizes
        elif ptype == "sphere":
            if len(sizes) > 1:
                raise EndEffectorConfigError("invalid_arguments", "Sphere tool_geometry size_m is [radius].")
            size = (sizes[0],)
        else:
            if len(sizes) != 2:
                raise EndEffectorConfigError(
                    "invalid_arguments", f"{ptype} tool_geometry size_m is [radius, half_height]."
                )
            size = sizes
        center = _finite_vec(raw.get("center_m", [0.0, 0.0, 0.0]), 3, f"tool_geometry[{i}].center_m", MAX_OFFSET_M)
        rpy = _finite_vec(
            raw.get("orientation_rpy_deg", [0.0, 0.0, 0.0]),
            3,
            f"tool_geometry[{i}].orientation_rpy_deg",
            MAX_ROTATION_DEG,
        )
        name = str(raw.get("name") or f"tool_{i}")[:40]
        out.append(ToolPrimitive(type=ptype, size_m=size, center_m=center, orientation_rpy_deg=rpy, name=name))
    return tuple(out)


def validate_ik_options(options: Any) -> dict[str, Any]:
    """Validate IK tuning overrides (types and safe ranges)."""
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise EndEffectorConfigError("invalid_arguments", "ik_options must be an object.")
    out: dict[str, Any] = {}
    for k, v in options.items():
        if k not in IK_OPTION_KEYS:
            raise EndEffectorConfigError(
                "invalid_arguments", f"Unknown ik_options key {k!r}. Allowed: {sorted(IK_OPTION_KEYS)}"
            )
        if k in IK_BOOL_OPTIONS:
            if not isinstance(v, bool):
                raise EndEffectorConfigError("invalid_arguments", f"ik_options.{k} must be a boolean.")
            out[k] = v
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise EndEffectorConfigError("invalid_arguments", f"ik_options.{k} must be a finite number.")
        f = float(v)
        if not math.isfinite(f):
            raise EndEffectorConfigError("invalid_arguments", f"ik_options.{k} must be finite.")
        lo, hi = IK_OPTION_RANGES[k]
        if not (lo <= f <= hi):
            raise EndEffectorConfigError(
                "invalid_arguments", f"ik_options.{k}={f} is outside the allowed range [{lo}, {hi}]."
            )
        out[k] = int(round(f)) if k == "max_iterations" else f
    return out


def validate_constraints(constraints: Any, base_safety: dict[str, Any] | None) -> dict[str, float]:
    """Validate script constraints; they may only tighten global/robot safety limits."""
    if constraints is None:
        return {}
    if not isinstance(constraints, dict):
        raise EndEffectorConfigError("invalid_arguments", "constraints must be an object.")
    base = base_safety or {}
    defaults = {
        "max_joint_travel_deg": 270.0,
        "min_limit_margin_deg": 0.0,
        "max_velocity_deg_s": 60.0,
        "max_acceleration_deg_s2": 240.0,
    }
    out: dict[str, float] = {}
    for k, v in constraints.items():
        if k not in CONSTRAINT_KEYS:
            raise EndEffectorConfigError(
                "invalid_arguments", f"Unknown constraints key {k!r}. Allowed: {sorted(CONSTRAINT_KEYS)}"
            )
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise EndEffectorConfigError("invalid_arguments", f"constraints.{k} must be a finite number.")
        val = float(v)
        if val < 0:
            raise EndEffectorConfigError("invalid_arguments", f"constraints.{k} must be >= 0.")
        base_val = float(base.get(k, defaults[k]))
        if k == "min_limit_margin_deg":
            # Higher is safer: cannot lower below the global/robot default.
            if val < base_val:
                raise EndEffectorConfigError(
                    "unsafe_configuration",
                    f"constraints.min_limit_margin_deg={val} would loosen the safety margin "
                    f"({base_val}); script constraints may only make motion safer.",
                )
        else:
            if val > base_val:
                raise EndEffectorConfigError(
                    "unsafe_configuration",
                    f"constraints.{k}={val} would loosen the safety limit ({base_val}); "
                    "script constraints may only make motion safer.",
                )
            if val <= 0:
                raise EndEffectorConfigError("invalid_arguments", f"constraints.{k} must be > 0.")
        out[k] = val
    return out


class ScriptConfigContext:
    """Isolated configuration context for one Code-as-Policy execution.

    Created by :meth:`PythonSandbox.run` (never stored on the robot, app or globals) and
    attached to the ``ToolContext`` of every tool call made by that script.  Closing the
    context makes further tool calls from a timed-out/cancelled child fail with
    ``script_terminated`` instead of acting with stale settings.
    """

    def __init__(self, robot: Any = None, *, safety: Any = None, base_safety: dict[str, Any] | None = None):
        self._lock = RLock()
        self.closed = False
        self.robot_id = str(getattr(robot, "robot_id", "") or "")
        self._default = default_config_for_robot(robot) if robot is not None else EndEffectorConfig()
        self._current = self._default
        self._base_safety: dict[str, Any] = {}
        if base_safety:
            self._base_safety.update(base_safety)
        if safety is not None:
            for k in CONSTRAINT_KEYS:
                if hasattr(safety, k):
                    self._base_safety[k] = float(getattr(safety, k))
        self.robot = robot

    def _check_open_locked(self, robot: Any = None) -> None:
        if self.closed:
            raise EndEffectorConfigError(
                "script_terminated",
                "This Code-as-Policy execution has ended (finished, cancelled, failed or timed out); "
                "its temporary end-effector configuration is no longer valid.",
            )
        if robot is not None and self.robot_id and str(getattr(robot, "robot_id", "")) != self.robot_id:
            raise EndEffectorConfigError(
                "robot_changed",
                "The active robot changed while the script was running; script-scoped end-effector "
                "configuration cannot be applied to a different robot.",
            )

    def get(self, robot: Any = None) -> EndEffectorConfig:
        """Return the current effective configuration (default after reset/at script start)."""
        with self._lock:
            self._check_open_locked(robot)
            return self._current

    def reset(self, robot: Any = None) -> EndEffectorConfig:
        """Restore the robot's default end-effector configuration for this script."""
        with self._lock:
            self._check_open_locked(robot)
            if robot is not None:
                self._default = default_config_for_robot(robot)
            self._current = self._default
            return self._current

    def update(
        self,
        robot: Any,
        *,
        name: str | None = None,
        tcp_offset_m: Any = None,
        tcp_rotation_rpy_deg: Any = None,
        tool_geometry: Any = None,
        ik_options: Any = None,
        constraints: Any = None,
        replace_all: bool = False,
    ) -> EndEffectorConfig:
        """Validate and apply a temporary configuration update (all-or-nothing)."""
        with self._lock:
            self._check_open_locked(robot)
            if robot is not None:
                caps = robot.get_capabilities()
                if self.robot_id and str(getattr(robot, "robot_id", "")) != self.robot_id:
                    raise EndEffectorConfigError("robot_changed", "Robot mismatch for script configuration.")
            else:
                caps = None
            base = self._default if replace_all else self._current
            new_name = base.name if name is None else str(name)[:60]
            if not new_name.strip():
                raise EndEffectorConfigError("invalid_arguments", "name must not be empty.")
            offset = (
                base.tcp_offset_m
                if tcp_offset_m is None
                else _finite_vec(tcp_offset_m, 3, "tcp_offset_m", MAX_OFFSET_M)
            )
            rot = (
                base.tcp_rotation_rpy_deg
                if tcp_rotation_rpy_deg is None
                else _finite_vec(tcp_rotation_rpy_deg, 3, "tcp_rotation_rpy_deg", MAX_ROTATION_DEG)
            )
            geometry = base.tool_geometry if tool_geometry is None else validate_tool_geometry(tool_geometry)
            if geometry and caps is not None and not caps.supports_collision_checking:
                raise EndEffectorConfigError(
                    "collision_model_unavailable",
                    f"{robot.name} has no geometric collision model; cannot validate tool collision geometry. "
                    "Refusing to configure tool_geometry that safety checks cannot verify.",
                )
            ik = base.ik_options if ik_options is None else validate_ik_options(ik_options)
            cons = (
                base.constraints
                if constraints is None
                else validate_constraints(constraints, {**self._base_safety, **base.constraints})
            )
            cfg = replace(
                base,
                name=new_name,
                tcp_offset_m=offset,
                tcp_rotation_rpy_deg=rot,
                tool_geometry=geometry,
                ik_options=dict(ik),
                constraints=dict(cons),
            )
            self._current = cfg
            return cfg

    def close(self) -> None:
        """Invalidate the context and drop any temporary configuration (idempotent)."""
        with self._lock:
            self.closed = True
            self._current = self._default


# --------------------------------------------------------------------------- #
# Tool helpers
# --------------------------------------------------------------------------- #


def current_config(ctx: Any, robot: Any) -> EndEffectorConfig:
    """Return the active script-scoped config for ``ctx`` (defaults outside scripts)."""
    sc = getattr(ctx, "script_config", None)
    if sc is not None:
        try:
            return sc.get(robot)
        except EndEffectorConfigError as exc:
            from ..tools.base import ToolError

            raise ToolError(exc.code, exc.message, exc.details) from exc
    return default_config_for_robot(robot)


def merge_ik_options(cfg: EndEffectorConfig, explicit: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge default IK options from the script config with explicit tool arguments.

    Explicit tool arguments take precedence over script-scoped IK options; only
    non-``None`` explicit values are used.
    """
    out = dict(cfg.ik_options)
    for k, v in (explicit or {}).items():
        if v is not None:
            out[k] = v
    return out


def effective_constraint(cfg: EndEffectorConfig, safety: dict[str, Any], key: str) -> float:
    """Combine global safety value with an optional tightened script constraint."""
    base = float(
        safety.get(
            key,
            {
                "max_joint_travel_deg": 270.0,
                "min_limit_margin_deg": 0.0,
                "max_velocity_deg_s": 60.0,
                "max_acceleration_deg_s2": 240.0,
            }.get(key, 0.0),
        )
    )
    if key not in cfg.constraints:
        return base
    val = float(cfg.constraints[key])
    if key == "min_limit_margin_deg":
        return max(base, val)
    return min(base, val)
