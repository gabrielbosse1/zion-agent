from __future__ import annotations

import math
from dataclasses import replace
from xml.etree import ElementTree

import mujoco
import numpy as np
import pytest

from zion_agent.sim.bin_sort_pilot import PILOT_XML, BinSortVerifier

pytestmark = pytest.mark.integration

_CUBE = "scene_object_03"
_CYLINDER = "scene_object_04"
_RED_BIN = "scene_object_01"
_BLUE_BIN = "scene_object_02"


def _settle(model, data):
    mujoco.mj_step(model, data, nstep=500)
    mujoco.mj_forward(model, data)


def _place(model, data, payload, target, offset, *, yaw_deg=0, tilt_deg=0):
    jnt = model.body(payload).jntadr[0]
    start = model.jnt_qposadr[jnt]
    dest = data.body(target)
    data.qpos[start : start + 3] = dest.xpos + dest.xmat.reshape(3, 3) @ offset
    yaw = math.radians(yaw_deg) / 2
    tilt = math.radians(tilt_deg) / 2
    local = np.array(
        [
            math.cos(yaw) * math.cos(tilt),
            -math.sin(yaw) * math.sin(tilt),
            math.cos(yaw) * math.sin(tilt),
            math.sin(yaw) * math.cos(tilt),
        ]
    )
    mujoco.mju_mulQuat(data.qpos[start + 3 : start + 7], dest.xquat, local)
    dof = model.jnt_dofadr[jnt]
    data.qvel[dof : dof + 6] = 0


def _drop_both(model, data):
    _place(model, data, _CUBE, _RED_BIN, (0.041, 0, 0.09), yaw_deg=28)
    _place(model, data, _CYLINDER, _BLUE_BIN, (0, 0, 0.09))
    _settle(model, data)


@pytest.fixture
def pilot():
    model = mujoco.MjModel.from_xml_path(str(PILOT_XML))
    data = mujoco.MjData(model)
    _settle(model, data)
    return model, data, BinSortVerifier(model, data)


def test_compact_bin_collision_dimensions_and_reset_scene_settle(pilot):
    model, data, verifier = pilot
    visual_colors = []
    for name in (_RED_BIN, _BLUE_BIN):
        body = model.body(name)
        ids = range(int(body.geomadr[0]), int(body.geomadr[0] + body.geomnum[0]))
        (visual,) = (g for g in ids if model.geom_group[g] == 1)
        assert model.geom_type[visual] == mujoco.mjtGeom.mjGEOM_MESH
        assert model.geom_contype[visual] == model.geom_conaffinity[visual] == 0
        assert model.geom_dataid[visual] == model.mesh("scene_mesh_01").id
        visual_colors.append(tuple(model.geom_rgba[visual]))
        sizes = sorted(tuple(model.geom_size[g]) for g in ids if model.geom_group[g] == 3)
        assert sizes == [(0.002, 0.058, 0.034)] * 2 + [(0.069, 0.002, 0.034)] * 2 + [(0.069, 0.054, 0.0035)]
        ids = [g for g in ids if model.geom_group[g] == 3]
        assert np.min(model.geom_pos[ids] - model.geom_size[ids], axis=0) == pytest.approx((-0.073, -0.058, 0))
        assert np.max(model.geom_pos[ids] + model.geom_size[ids], axis=0) == pytest.approx((0.073, 0.058, 0.068))
    assert len(set(visual_colors)) == 2
    assert model.opt.timestep == pytest.approx(0.001)
    initial = verifier.evaluate(data)
    assert not initial.ok
    for check in (initial.cube, initial.cylinder):
        assert check.stationary
        assert check.started_outside
        assert not check.inside_footprint
    assert data.body(_CUBE).xpos[2] == pytest.approx(0.017, abs=0.001)
    assert data.body(_CYLINDER).xpos[2] == pytest.approx(0.015, abs=0.001)


def test_accepts_both_payloads_after_real_floor_settling(pilot):
    model, data, verifier = pilot
    _drop_both(model, data)
    result = verifier.evaluate(data)
    assert result.ok
    for name, check in ((_CUBE, result.cube), (_CYLINDER, result.cylinder)):
        weight = model.body(name).mass[0] * -model.opt.gravity[2]
        assert check.floor_load_n == pytest.approx(weight, rel=0.02)


def test_rejects_motionless_hover_inside_the_assigned_bin(pilot):
    model, data, verifier = pilot
    _drop_both(model, data)
    good = verifier.evaluate(data)
    _place(model, data, _CUBE, _RED_BIN, (0, 0, 0.040))
    mujoco.mj_forward(model, data)
    result = verifier.evaluate(data)
    assert result.cylinder.ok and not result.ok
    assert result.cube.floor_load_n == 0
    assert replace(result.cube, floor_supported=True, floor_load_n=good.cube.floor_load_n) == good.cube


def test_rejects_cube_supported_by_wrong_bin_with_other_payload_correct(pilot):
    model, data, verifier = pilot
    _place(model, data, _CUBE, _BLUE_BIN, (-0.03, 0, 0.09))
    _place(model, data, _CYLINDER, _BLUE_BIN, (0.03, 0, 0.09))
    _settle(model, data)
    result = verifier.evaluate(data)
    assert result.cylinder.ok and not result.ok
    assert result.cube.stationary
    assert not result.cube.inside_footprint
    assert result.cube.floor_load_n == 0
    assert data.body(_CUBE).xpos[2] == pytest.approx(0.024, abs=0.001)


def test_rejects_payload_perched_on_the_rim(pilot):
    model, data, verifier = pilot
    _drop_both(model, data)
    _place(model, data, _CUBE, _RED_BIN, (0.071, 0, 0.092))
    _settle(model, data)
    result = verifier.evaluate(data)
    assert result.cylinder.ok and not result.ok
    assert result.cube.stationary
    assert not result.cube.inside_height
    assert result.cube.floor_load_n == 0
    assert data.body(_CUBE).xpos[2] == pytest.approx(0.085, abs=0.001)


def test_floor_contact_from_below_is_not_upward_support(pilot):
    model, data, verifier = pilot
    model.body(_RED_BIN).pos[2] = 0.15
    mujoco.mj_forward(model, data)
    _place(model, data, _CUBE, _RED_BIN, (0, 0, -0.0169))
    _place(model, data, _CYLINDER, _BLUE_BIN, (0, 0, 0.09))
    data.xfrc_applied[model.body(_CUBE).id, 2] = 1.0
    _settle(model, data)
    floor_id = model.geom("scene_geom_02").id
    cube_id = model.geom("scene_geom_06").id
    force = np.zeros(6)
    downward_load = 0.0
    for idx in range(data.ncon):
        contact = data.contact[idx]
        if {contact.geom1, contact.geom2} == {floor_id, cube_id}:
            mujoco.mj_contactForce(model, data, idx, force)
            downward_load += float(force[0])
    assert downward_load > 0.5
    result = verifier.evaluate(data)
    assert result.cylinder.ok and not result.ok
    assert not result.cube.floor_supported
    assert result.cube.floor_load_n == 0


def test_rejects_single_completed_placement(pilot):
    model, data, verifier = pilot
    _place(model, data, _CYLINDER, _BLUE_BIN, (0, 0, 0.09))
    _settle(model, data)
    result = verifier.evaluate(data)
    assert result.cylinder.ok and not result.ok
    assert not result.cube.inside_footprint


def test_rejects_an_already_correct_payload_at_reset(pilot):
    model, data, _ = pilot
    _place(model, data, _CUBE, _RED_BIN, (0, 0, 0.09))
    _settle(model, data)
    verifier = BinSortVerifier(model, data)
    _place(model, data, _CYLINDER, _BLUE_BIN, (0, 0, 0.09))
    _settle(model, data)
    result = verifier.evaluate(data)
    assert result.cylinder.ok and not result.ok
    assert not result.cube.started_outside
    assert replace(result.cube, started_outside=True).ok


def test_rejects_passive_fall_when_payload_spawns_above_its_bin(pilot):
    model, data, _ = pilot
    _place(model, data, _CUBE, _RED_BIN, (0, 0, 0.12))
    mujoco.mj_forward(model, data)
    verifier = BinSortVerifier(model, data)
    reset = verifier.evaluate(data)
    assert reset.cube.inside_footprint and not reset.cube.inside_height
    _place(model, data, _CYLINDER, _BLUE_BIN, (0, 0, 0.09))
    _settle(model, data)
    result = verifier.evaluate(data)
    assert result.cylinder.ok and not result.ok
    assert not result.cube.started_outside
    assert replace(result.cube, started_outside=True).ok


def test_checks_corners_not_just_box_center_in_yawed_bin(pilot):
    model, data, verifier = pilot
    _place(model, data, _CUBE, _RED_BIN, (0.050, 0, 0.050))
    mujoco.mj_forward(model, data)
    assert verifier.evaluate(data).cube.inside_footprint
    _place(model, data, _CUBE, _RED_BIN, (0.050, 0, 0.050), yaw_deg=45)
    mujoco.mj_forward(model, data)
    assert not verifier.evaluate(data).cube.inside_footprint


def test_checks_entire_tilted_cylinder_height(pilot):
    model, data, verifier = pilot
    _place(model, data, _CYLINDER, _BLUE_BIN, (0, 0, 0.052))
    mujoco.mj_forward(model, data)
    assert verifier.evaluate(data).cylinder.inside_height
    _place(model, data, _CYLINDER, _BLUE_BIN, (0, 0, 0.052), tilt_deg=50)
    mujoco.mj_forward(model, data)
    check = verifier.evaluate(data).cylinder
    assert check.inside_footprint and not check.inside_height


@pytest.mark.parametrize("axis", [0, 5], ids=["linear", "angular"])
def test_rejects_moving_payload_that_is_still_supported(pilot, axis):
    model, data, verifier = pilot
    _drop_both(model, data)
    jnt = model.body(_CUBE).jntadr[0]
    data.qvel[model.jnt_dofadr[jnt] + axis] = 0.2
    mujoco.mj_forward(model, data)
    result = verifier.evaluate(data)
    assert result.cylinder.ok and not result.ok
    assert not result.cube.stationary
    assert replace(result.cube, stationary=True).ok


def test_rejects_external_contact_even_with_floor_support():
    root = ElementTree.parse(PILOT_XML).getroot()
    world = root.find("worldbody")
    assert world is not None
    body = ElementTree.SubElement(world, "body", name="probe", mocap="true", pos="0.4 0.4 0.3")
    ElementTree.SubElement(body, "geom", type="sphere", size="0.003", friction="0 0 0")
    model = mujoco.MjModel.from_xml_string(
        ElementTree.tostring(root, encoding="unicode"),
        assets={"roadmap_sorting_bin.obj": PILOT_XML.with_name("roadmap_sorting_bin.obj").read_bytes()},
    )
    data = mujoco.MjData(model)
    _settle(model, data)
    verifier = BinSortVerifier(model, data)
    _place(model, data, _CUBE, _RED_BIN, (0, 0, 0.09))
    _place(model, data, _CYLINDER, _BLUE_BIN, (0, 0, 0.09))
    _settle(model, data)
    assert verifier.evaluate(data).ok
    cube = data.body(_CUBE)
    data.mocap_pos[0] = cube.xpos + 0.0199 * cube.xmat.reshape(3, 3)[:, 0]
    mujoco.mj_forward(model, data)
    result = verifier.evaluate(data)
    assert result.cylinder.ok and not result.ok
    assert not result.cube.released
    assert replace(result.cube, released=True).ok
