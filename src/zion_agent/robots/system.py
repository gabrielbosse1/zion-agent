"""Coordination of any number of named robot arms.

The harness historically assumed exactly one ``RobotInterface`` per process.
This module provides the multi-robot facade used by :class:`HarnessApp` while
keeping each individual arm a standard :class:`RobotInterface` adapter (so all
tools, sandbox code and UI paths still execute through the same interface).

Conventions
-----------
* Each arm has a stable ``arm_id`` (e.g. ``"left"``/``"right"`` or ``"main"``).
  Tool calls can select an arm with ``robot="<arm_id>"`` (or the robot's full
  id).  Omitting the selector uses the system's primary/first arm.
* A :class:`RobotSystem` holds one or more adapters.  It never synthesises joint
  state; every per-arm method delegates to that adapter.
* Dual simulation systems share one MuJoCo engine so inter-robot collisions and
  contacts are evaluated in the same physics world.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

from ..sim2real import scrub_model_text
from .base import RobotError

logger = logging.getLogger(__name__)


STOP_WAIT_S = 5.0


def stop_arms(robots: Mapping[str, Any], wait_s: float = STOP_WAIT_S) -> dict[str, str]:
    """Emergency stop every robot at once, so that a slow or failing one never delays the others.

    Returns:
        ``{arm_id: problem}`` for each arm whose motors may still have torque.
    """
    problems: dict[str, str] = {}

    def stop(arm_id: str, robot: Any) -> None:
        try:
            robot.emergency_stop()
        except Exception as exc:
            logger.exception("E-stop failed for %s", arm_id)
            problems[arm_id] = getattr(exc, "message", None) or f"{type(exc).__name__}: {exc}"

    threads = {
        arm_id: threading.Thread(target=stop, args=(arm_id, robot), name=f"estop-{arm_id}", daemon=True)
        for arm_id, robot in robots.items()
    }
    for thread in threads.values():
        thread.start()
    deadline = time.monotonic() + wait_s
    for thread in threads.values():
        thread.join(max(0.0, deadline - time.monotonic()))
    late = [arm_id for arm_id, thread in threads.items() if thread.is_alive()]
    return {**problems, **{arm_id: f"The robot did not answer within {wait_s:g} s." for arm_id in late}}


class RobotSystem:
    """Coordinate one or more named robot adapters.

    Args:
        robots: Ordered mapping/list of ``(arm_id, RobotInterface)`` pairs.
        engine: Optional shared MuJoCo engine (for dual simulated arms).
        robot_id: Canonical registry id of the system.
        label: Human readable system label.
        hardware_slots: Optional metadata records for configured USB/CAN slots
            (port, device_id, calibration, safety, camera_ids).

    Raises:
        RobotError: ``invalid_robot_count`` / ``duplicate_arm`` when the roster
            is empty or reuses an arm id.
    """

    def __init__(
        self,
        robots: OrderedDict[str, Any] | list[tuple[str, Any]],
        *,
        engine: Any = None,
        robot_id: str = "",
        label: str = "",
        hardware_slots: list[dict[str, Any]] | None = None,
    ):
        items = list(robots.items()) if isinstance(robots, OrderedDict) else list(robots)
        if not items:
            raise RobotError("invalid_robot_count", "A RobotSystem requires at least one robot.")
        arms: "OrderedDict[str, Any]" = OrderedDict()
        for arm_id, robot in items:
            key = str(arm_id or "").strip()
            if not key or key in arms:
                raise RobotError("duplicate_arm", f"Invalid or duplicate arm id {arm_id!r}.")
            if robot is None:
                raise RobotError("robot_unavailable", f"No adapter supplied for arm {key!r}.")
            arms[key] = robot
        self._robots = arms
        self.engine = engine
        self.robot_id = robot_id or arms[next(iter(arms))].robot_id
        self.arm_names = tuple(arms.keys())
        self.primary_name = self.arm_names[0]
        self.label = label or (
            f"Single robot ({self.primary_name})"
            if len(arms) == 1
            else f"{len(arms)} robots (" + ", ".join(self.arm_names) + ")"
        )
        self.hardware_slots = list(hardware_slots or [])
        self._lock = threading.RLock()
        self._stops = 0  # emergency stops so far
        self.stopped_by_model = False  # else a person or a fault stopped it, and only a person releases it

    # -- composition --------------------------------------------------------- #

    def __len__(self) -> int:
        return len(self._robots)

    def __iter__(self):
        return iter(self._robots.values())

    def items(self):
        return self._robots.items()

    @property
    def robots(self) -> dict[str, Any]:
        """Read-only view of arm_id -> adapter."""
        return dict(self._robots)

    @property
    def primary(self) -> Any:
        return self._robots[self.primary_name]

    @property
    def is_multi(self) -> bool:
        """More than one arm."""
        return len(self._robots) > 1

    @property
    def is_dual(self) -> bool:
        """Exactly two arms, as in the dual-arm simulations."""
        return len(self._robots) == 2

    @property
    def kind(self) -> str:
        kinds = {getattr(r, "kind", "") for r in self._robots.values()}
        if len(kinds) == 1:
            return f"multi_{next(iter(kinds))}" if self.is_multi else str(next(iter(kinds)))
        return "multi_robot"

    @property
    def name(self) -> str:
        return self.label

    @property
    def is_connected(self) -> bool:
        return bool(self._robots) and all(bool(getattr(r, "is_connected", False)) for r in self._robots.values())

    @property
    def estop_latched(self) -> bool:
        return any(bool(getattr(r, "estop_latched", False)) for r in self._robots.values())

    def resolve(self, selector: str | None = None) -> Any:
        """Return the adapter for an arm selector.

        Accepts an ``arm_id``, an adapter's full ``robot_id``, or ``None`` for
        the primary arm.  Raises ``RobotError('unknown_arm')`` when a selector
        does not match.
        """
        if selector is None or str(selector).strip() == "":
            return self.primary
        key = str(selector).strip()
        if key in self._robots:
            return self._robots[key]
        low = key.lower()
        for arm_id, robot in self._robots.items():
            if arm_id.lower() == low or str(getattr(robot, "robot_id", "")).lower() == low:
                return robot
        # Models see a robot's id without the address behind it, such as rebot_b601_rs.
        named = [r for r in self._robots.values() if scrub_model_text(getattr(r, "robot_id", "")).lower() == low]
        if len(named) == 1:
            return named[0]
        raise RobotError(
            "unknown_arm",
            f"Unknown robot/arm selector {selector!r}. Available arms: {', '.join(self.arm_names)}.",
            {
                "available_arms": list(self.arm_names),
                "robot_ids": [getattr(r, "robot_id", "") for r in self._robots.values()],
            },
        )

    # -- lifecycle ----------------------------------------------------------- #

    def connect_all(self) -> dict[str, dict[str, Any]]:
        """Connect every arm in order; on failure disconnect already-connected arms."""
        results: dict[str, dict[str, Any]] = {}
        connected: list[Any] = []
        with self._lock:
            for robot in self._robots.values():
                robot.check_ready()
            stops = self._stops
            try:
                for arm_id, robot in self._robots.items():
                    if self._stops == stops:
                        robot.connect()
                        connected.append(robot)
                    if self._stops != stops:
                        raise RobotError("estop_latched", "Emergency stop was pressed while the robots connected.")
                    results[arm_id] = {
                        "robot_id": robot.robot_id,
                        "name": robot.name,
                        "kind": robot.kind,
                        "connected": bool(robot.is_connected),
                        "arm_id": arm_id,
                    }
            except Exception as exc:
                for r in reversed(connected):
                    try:
                        if getattr(r, "is_connected", False):
                            r.disconnect()
                    except Exception:  # pragma: no cover
                        pass
                if isinstance(exc, RobotError):
                    raise
                raise RobotError("connect_failed", f"Could not connect robot system: {exc}") from exc
        return results

    def disconnect_all(self) -> None:
        """Disconnect every arm (best effort, reverse order)."""
        with self._lock:
            for robot in reversed(list(self._robots.values())):
                try:
                    if getattr(robot, "is_connected", False):
                        robot.disconnect()
                except Exception:  # pragma: no cover
                    logger.exception("Error disconnecting arm %s", getattr(robot, "robot_id", "?"))

    def emergency_stop(self) -> dict[str, str]:
        """Latch emergency stop on every arm at the same time.

        Simulation arms hold position; physical arms disable torque and fall.

        Returns:
            ``{arm_id: problem}`` for each arm whose motors may still have torque.
        """
        self._stops += 1  # also ends a connection in progress
        return stop_arms(self._robots)

    def release_emergency_stop(self) -> dict[str, str]:
        """Clear the latch on every arm. Returns ``{arm_id: problem}`` for the arms that stay stopped."""
        problems: dict[str, str] = {}
        for arm_id, robot in self._robots.items():
            try:
                robot.release_emergency_stop()
            except Exception as exc:
                logger.exception("E-stop release failed for %s", getattr(robot, "robot_id", "?"))
                problems[arm_id] = getattr(exc, "message", None) or str(exc)
        return problems

    def stop_motion(self) -> None:
        """Request cooperative stop on every arm."""
        for robot in self._robots.values():
            try:
                robot.stop_motion()
            except Exception:  # pragma: no cover
                pass

    # -- state / telemetry --------------------------------------------------- #

    def get_states(self) -> dict[str, dict[str, Any]]:
        """Return ``{arm_id: state_dict}`` for connected arms (errors included per arm)."""
        out: dict[str, dict[str, Any]] = {}
        for arm_id, robot in self._robots.items():
            try:
                state = robot.get_state()
                entry = {"arm_id": arm_id, "robot_id": robot.robot_id, **state.to_dict()}
                try:
                    entry["force_telemetry"] = robot.get_force_telemetry()
                except Exception:  # pragma: no cover
                    pass
                out[arm_id] = entry
            except Exception as exc:
                out[arm_id] = {
                    "arm_id": arm_id,
                    "robot_id": getattr(robot, "robot_id", ""),
                    "connected": False,
                    "error": str(exc),
                }
        return out

    def get_force_telemetry(self) -> dict[str, dict[str, Any]]:
        """Per-arm force/torque/damage telemetry keyed by ``arm_id``."""
        out: dict[str, dict[str, Any]] = {}
        for arm_id, robot in self._robots.items():
            try:
                tel = robot.get_force_telemetry()
            except Exception as exc:  # pragma: no cover
                tel = {"force_source": "none", "error": str(exc)}
            out[arm_id] = {"arm_id": arm_id, "robot_id": getattr(robot, "robot_id", ""), **tel}
        return out

    def check_inter_robot_collision(
        self,
        configurations: dict[str, dict[str, float]] | None = None,
        *,
        margin_m: float = 0.005,
    ) -> dict[str, Any]:
        """Check collisions/clearance between the arms.

        Args:
            configurations: Optional ``{arm_id: joint_positions_deg}`` override
                (same convention as ``check_collision``); omitted arms use the
                current configuration.
            margin_m: Minimum desired clearance between arm links.

        Returns:
            Structured collision report.  Single-arm systems return
            ``supported=False, collision_free=True``.
        """
        if not self.is_multi:
            return {
                "supported": False,
                "collision_free": True,
                "reason": "single-arm system",
                "inter_robot_collisions": [],
                "min_distance_m": None,
                "checked_arms": list(self.arm_names),
            }
        if self.engine is None or not hasattr(self.engine, "check_inter_robot_collision"):
            return {
                "supported": False,
                "collision_free": None,
                "reason": "adapters do not share a collision-capable simulation engine",
                "inter_robot_collisions": [],
                "min_distance_m": None,
                "checked_arms": list(self.arm_names),
            }
        return self.engine.check_inter_robot_collision(configurations, margin_m=margin_m)

    def camera_bindings(self) -> list[dict[str, Any]]:
        """Per-robot camera association records derived from slots/adapters."""
        out = []
        slot_by_arm = {str(s.get("arm_id", "")): s for s in self.hardware_slots}
        for arm_id, robot in self._robots.items():
            slot = slot_by_arm.get(arm_id, {})
            cams = list(slot.get("camera_ids") or [])
            if hasattr(robot, "camera_names"):
                try:
                    cams += [c for c in robot.camera_names() if c not in cams]
                except Exception:
                    pass
            out.append({"arm_id": arm_id, "robot_id": robot.robot_id, "camera_ids": cams})
        return out

    def describe(self) -> dict[str, Any]:
        """Compact JSON description for UI/environment snapshots/tests."""
        arms = []
        for arm_id, robot in self._robots.items():
            entry: dict[str, Any] = {
                "arm_id": arm_id,
                "robot_id": robot.robot_id,
                "name": robot.name,
                "kind": robot.kind,
                "connected": bool(getattr(robot, "is_connected", False)),
                "estop_latched": bool(getattr(robot, "estop_latched", False)),
            }
            try:
                entry["info"] = robot.get_info()
            except Exception as exc:  # pragma: no cover
                entry["info_error"] = str(exc)
            arms.append(entry)
        return {
            "robot_id": self.robot_id,
            "label": self.label,
            "kind": self.kind,
            "robot_count": len(self._robots),
            "dual": self.is_dual,
            "primary_arm": self.primary_name,
            "arm_names": list(self.arm_names),
            "connected": self.is_connected,
            "estop_latched": self.estop_latched,
            "arms": arms,
            "hardware_slots": list(self.hardware_slots),
        }
