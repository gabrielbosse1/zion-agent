"""Connect a policy's inputs and outputs to the robots and cameras in use.

A policy is a list of numbers in and a list of numbers out. Sending them to the wrong joints moves the
robot in unexpected ways, so joints are matched by name. Anything that cannot be matched is an error
that says what to set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config import PolicyProfile
from ..robots.base import RobotError
from .base import VLAError

# SO-101 policies on the reBot B601, which has one more joint. That joint is held.
_SO101_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
_SUFFIXES = (".pos", ".position", "_pos")


@dataclass(frozen=True)
class Channel:
    """One number of a policy: a joint of one robot."""

    arm: str
    joint: str
    sign: float = 1.0


@dataclass
class Binding:
    """How a policy reads and moves the robots."""

    robots: dict[str, Any]
    state: list[Channel]
    action: list[Channel]
    cameras: dict[str, str]
    sizes: dict[str, tuple[int, int]]
    units: str = "robot"
    notes: list[str] = field(default_factory=list)

    @property
    def arms(self) -> list[str]:
        return list(dict.fromkeys(c.arm for c in self.action))

    def read_state(self) -> np.ndarray | None:
        """Joint positions of every arm, in the policy's order and units."""
        if not self.state:
            return None
        values = {arm: self.robots[arm].get_state().joint_positions_deg for arm in {c.arm for c in self.state}}
        return np.array([self._to_policy(c, float(values[c.arm][c.joint])) for c in self.state], dtype=np.float32)

    def targets(self, action: Any) -> dict[str, dict[str, float]]:
        """Joint targets by arm for one action."""
        if len(action) != len(self.action):
            raise VLAError("execution_failed", f"The policy returned {len(action)} values, not {len(self.action)}.")
        out: dict[str, dict[str, float]] = {arm: {} for arm in self.arms}
        for channel, value in zip(self.action, action):
            out[channel.arm][channel.joint] = self._to_robot(channel, float(value))
        return out

    def _is_gripper(self, c: Channel) -> bool:
        return c.joint == "gripper" or c.joint.endswith("_gripper")

    def _range(self, c: Channel) -> tuple[float, float]:
        robot = self.robots[c.arm]
        ranges = getattr(robot, "calibrated_range_deg", None) or robot.get_joint_limits()
        return ranges[c.joint]

    def _to_policy(self, c: Channel, value: float) -> float:
        if self.units == "robot":
            return c.sign * value
        if self._is_gripper(c):
            return float(self.robots[c.arm].gripper_raw_to_percent(value))
        if self.units == "gripper_percent":
            return c.sign * value
        lo, hi = self._range(c)
        return c.sign * ((value - lo) / (hi - lo) * 200.0 - 100.0)

    def _to_robot(self, c: Channel, value: float) -> float:
        if self.units == "robot":
            return c.sign * value
        if self._is_gripper(c):
            return float(self.robots[c.arm].gripper_percent_to_raw(value))
        if self.units == "gripper_percent":
            return c.sign * value
        lo, hi = self._range(c)
        return lo + (c.sign * value + 100.0) / 200.0 * (hi - lo)


def _channel(name: str, robots: dict[str, Any], default_arm: str) -> Channel | None:
    """Find the joint a name means: ``elbow_flex.pos``, ``left_elbow_flex`` or ``left.elbow_flex``."""
    text = name.strip()
    sign = -1.0 if text.startswith("-") else 1.0
    text = text.lstrip("-")
    for suffix in _SUFFIXES:
        text = text.removesuffix(suffix)
    candidates = [(default_arm, text)] if default_arm else []
    for arm in robots:
        for separator in (".", "_", "/"):
            if text.startswith(arm + separator):
                candidates.insert(0, (arm, text[len(arm) + 1 :]))
    if not default_arm:
        # Without an arm in the name, the joint must exist on one robot only.
        candidates += [(arm, text) for arm in robots]
    found = []
    for arm, joint in candidates:
        try:
            found.append(Channel(arm, robots[arm].normalize_joint_name(joint), sign))
        except RobotError:
            continue
        if joint != text or arm == default_arm:
            return found[-1]
    return found[0] if len(found) == 1 else None


def _channels(
    what: str, count: int, names: list[str], robots: dict[str, Any], default_arm: str, notes: list[str]
) -> list[Channel]:
    if names:
        if len(names) != count:
            raise VLAError(
                "invalid_binding", f"The policy has {count} {what} values and {len(names)} joints are listed for them."
            )
        out = [_channel(n, robots, default_arm) for n in names]
        unknown = [n for n, c in zip(names, out) if c is None]
        if unknown:
            raise VLAError(
                "invalid_binding",
                f"The policy's {what} uses {', '.join(unknown)}, which no connected robot has. List the joints of this "
                "policy in its settings, in order, such as left.shoulder_pan.",
            )
        channels = [c for c in out if c is not None]
        if len(set((c.arm, c.joint) for c in channels)) != len(channels):
            raise VLAError("invalid_binding", f"The policy's {what} uses the same joint twice.")
        return channels
    arms = [default_arm] if default_arm else list(robots)
    joints = [Channel(arm, j) for arm in arms for j in robots[arm].get_joint_limits()]
    if len(joints) == count:
        notes.append(f"The policy does not name its {what} joints, so the robot's own order is used.")
        return joints
    if count == len(_SO101_JOINTS) and len(arms) == 1:
        available = robots[arms[0]].get_joint_limits()
        if all(j in available for j in _SO101_JOINTS):
            held = ", ".join(j for j in available if j not in _SO101_JOINTS)
            notes.append(f"The policy has the six joints of an SO-101. This robot's {held} is held.")
            return [Channel(arms[0], j) for j in _SO101_JOINTS]
    raise VLAError(
        "invalid_binding",
        f"The policy has {count} {what} values and the robot has {len(joints)} joints. List the joints of this policy "
        "in its settings.",
    )


def _cameras(
    images: dict[str, list[int]], profile: PolicyProfile, requested: list[str] | None, manager: Any, notes: list[str]
) -> dict[str, str]:
    """Choose a camera for each picture the policy needs."""
    chosen: dict[str, str] = {}
    short = {key: key.removeprefix("observation.").removeprefix("images.") for key in images}
    for key, name in short.items():
        camera = profile.cameras.get(key) or profile.cameras.get(name)
        if camera:
            chosen[key] = manager.resolve(camera)
    pool = [manager.resolve(c) for c in requested or []]
    if not pool:
        pool = [c["camera_id"] for c in manager.list_cameras() if c.get("enabled", True)]
    pool = [c for c in pool if c not in chosen.values()]
    meta = {c["camera_id"]: str(c.get("alias") or c["camera_id"]).lower() for c in manager.list_cameras()}
    for key, name in short.items():
        match = next((c for c in pool if name.lower() in (c.lower(), meta.get(c, ""))), None)
        if key not in chosen and match:
            chosen[key] = match
            pool.remove(match)
    for key, name in short.items():
        if key not in chosen and pool:
            chosen[key] = pool.pop(0)
            notes.append(f"No camera is called {name}, so {meta.get(chosen[key], chosen[key])} is used for it.")
    missing = [short[k] for k in images if k not in chosen]
    if missing:
        raise VLAError(
            "invalid_binding",
            f"The policy needs {len(images)} cameras and there is none left for {', '.join(missing)}. Add a camera, or "
            "assign one in the policy's settings.",
        )
    return {k: chosen[k] for k in images}


def bind(
    spec: dict[str, Any], profile: PolicyProfile, robots: dict[str, Any], manager: Any, cameras: list[str] | None = None
) -> Binding:
    """Match a policy with the connected robots and cameras.

    Raises:
        VLAError: ``invalid_binding`` with what to change.
    """
    ready = {arm: r for arm, r in robots.items() if getattr(r, "is_connected", False)}
    if not ready:
        raise VLAError("unavailable", "No robot is connected.")
    if spec.get("other_inputs"):
        raise VLAError(
            "unsupported", f"The policy needs {', '.join(spec['other_inputs'])}, which the robot does not provide."
        )
    if profile.arm and profile.arm not in ready:
        raise VLAError("invalid_binding", f"The policy is set to move {profile.arm!r}, which is not connected.")
    if not spec["action_dim"]:
        raise VLAError("unsupported", "The policy does not say how many values its actions have.")
    default = profile.arm or (next(iter(ready)) if len(ready) == 1 else "")
    notes: list[str] = []
    action = _channels(
        "action", spec["action_dim"], profile.joints or spec.get("action_names") or [], ready, default, notes
    )
    state: list[Channel] = []
    if spec["state_dim"]:
        names = profile.joints or spec.get("state_names") or []
        if len(names) != spec["state_dim"] and spec["state_dim"] == len(action):
            state = action
        else:
            state = _channels("state", spec["state_dim"], names, ready, default, notes)
    chosen = _cameras(spec["images"], profile, cameras, manager, notes)
    sizes = {k: (int(shape[2]), int(shape[1])) for k, shape in spec["images"].items()}
    return Binding(ready, state, action, chosen, sizes, profile.units, list(dict.fromkeys(notes)))
