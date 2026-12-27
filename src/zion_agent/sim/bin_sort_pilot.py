"""Evaluation-only MuJoCo pilot for sorting the red cube and blue cylinder.

Not a registered scene or a task plugin. Capture the reset before any action
or settling; never expose it to a policy or observation path. Floor load,
release and speed are measured in one final snapshot, not over a time window.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import mujoco

PILOT_XML = Path(__file__).with_name("assets") / "bin_sort_two_step_pilot.xml"

# (Payload collision geom, assigned bin floor geom, assigned bin rim geom).
_ASSIGNMENTS = (
    ("scene_geom_06", "scene_geom_02", "scene_geom_03"),
    ("scene_geom_07", "scene_geom_04", "scene_geom_05"),
)

_FLOOR_PENETRATION_TOL_M = 0.001  # Soft MuJoCo contacts may sink a fraction of a millimetre.
_MIN_FLOOR_NORMAL_UP = 0.90
_MIN_FLOOR_WEIGHT_FRACTION = 0.80
_MAX_LINEAR_SPEED_M_S = 0.005
_MAX_ANGULAR_SPEED_RAD_S = 0.10


@dataclass(frozen=True)
class PayloadCheck:
    inside_footprint: bool
    inside_height: bool
    floor_supported: bool
    released: bool
    stationary: bool
    started_outside: bool
    floor_load_n: float

    @property
    def ok(self) -> bool:
        return (
            self.inside_footprint
            and self.inside_height
            and self.floor_supported
            and self.released
            and self.stationary
            and self.started_outside
        )


@dataclass(frozen=True)
class SortCheck:
    cube: PayloadCheck
    cylinder: PayloadCheck

    @property
    def ok(self) -> bool:
        return self.cube.ok and self.cylinder.ok


class BinSortVerifier:
    """Both pieces must finish wholly inside and supported by their assigned bins."""

    def __init__(self, model: mujoco.MjModel, reset: mujoco.MjData):
        self._model = model
        self._cube, self._cylinder = (
            (model.geom(payload).id, model.geom(floor).id, model.geom(rim).id) for payload, floor, rim in _ASSIGNMENTS
        )
        # Ignore reset height: a preplaced payload can start above the rim and
        # fall straight in without being sorted.
        self._cube_started_outside = not self._inside(reset, *self._cube)[0]
        self._cylinder_started_outside = not self._inside(reset, *self._cylinder)[0]

    def evaluate(self, final: mujoco.MjData) -> SortCheck:
        """Read a synchronized final state (call mj_forward after manual edits)."""
        return SortCheck(
            self._check_payload(final, *self._cube, started_outside=self._cube_started_outside),
            self._check_payload(final, *self._cylinder, started_outside=self._cylinder_started_outside),
        )

    def _inside(self, data: mujoco.MjData, payload: int, floor: int, rim: int) -> tuple[bool, bool]:
        import mujoco

        model = self._model
        # Coordinates in the floor frame, aligned to the bin. The floor's own
        # box defines the inside opening; use the rim top for the upper bound.
        to_bin = data.geom_xmat[floor].reshape(3, 3).T
        center = to_bin @ (data.geom_xpos[payload] - data.geom_xpos[floor])
        axes = to_bin @ data.geom_xmat[payload].reshape(3, 3)
        size = model.geom_size[payload]
        if model.geom_type[payload] == mujoco.mjtGeom.mjGEOM_BOX:
            half_extent = np.abs(axes) @ size
        elif model.geom_type[payload] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            # The exact support of the circular cross-section plus the support
            # of the finite axial segment, on each bin axis.
            half_extent = size[0] * np.hypot(axes[:, 0], axes[:, 1]) + size[1] * np.abs(axes[:, 2])
        else:
            raise ValueError("unsupported pilot payload geom")
        rim_top = float(to_bin[2] @ (data.geom_xpos[rim] - data.geom_xpos[floor]) + model.geom_size[rim, 2])
        footprint = np.all(np.abs(center[:2]) + half_extent[:2] <= model.geom_size[floor, :2])
        height = (
            center[2] - half_extent[2] >= model.geom_size[floor, 2] - _FLOOR_PENETRATION_TOL_M
            and center[2] + half_extent[2] <= rim_top
        )
        return bool(footprint), bool(height)

    def _check_payload(
        self, data: mujoco.MjData, payload: int, floor: int, rim: int, *, started_outside: bool
    ) -> PayloadCheck:
        import mujoco

        model = self._model
        body = int(model.geom_bodyid[payload])
        bin_body = int(model.geom_bodyid[floor])
        up = data.geom_xmat[floor].reshape(3, 3)[:, 2]
        floor_load = 0.0
        released = True
        force = np.zeros(6)
        for idx in range(data.ncon):
            c = data.contact[idx]
            g1, g2 = int(c.geom1), int(c.geom2)
            if c.efc_address < 0 or payload not in (g1, g2):
                continue
            other = g1 if g2 == payload else g2
            # No external contact, including a possible robot finger. Contacts
            # with the assigned bin walls are OK but do not count as support.
            if model.geom_bodyid[other] != bin_body:
                released = False
            if other == floor:
                # MuJoCo's contact normal points from geom1 toward geom2.
                direction = 1 if g2 == payload else -1
                up_dot = float(direction * (c.frame[:3] @ up))
                if up_dot >= _MIN_FLOOR_NORMAL_UP:
                    mujoco.mj_contactForce(model, data, idx, force)
                    floor_load += max(float(force[0]), 0.0) * up_dot

        weight_up = float(model.body_mass[body] * -(model.opt.gravity @ up))
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
        footprint, height = self._inside(data, payload, floor, rim)
        return PayloadCheck(
            inside_footprint=footprint,
            inside_height=height,
            floor_supported=weight_up > 0 and floor_load >= _MIN_FLOOR_WEIGHT_FRACTION * weight_up,
            released=released,
            stationary=bool(
                np.linalg.norm(velocity[3:]) <= _MAX_LINEAR_SPEED_M_S
                and np.linalg.norm(velocity[:3]) <= _MAX_ANGULAR_SPEED_RAD_S
            ),
            started_outside=started_outside,
            floor_load_n=floor_load,
        )
