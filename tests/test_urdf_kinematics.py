"""URDF parsing, the generic IK solver, and the catalogue of LeRobot arms. No simulator, no downloads."""

from __future__ import annotations

import hashlib
import os

import numpy as np
import pytest

from zion_agent.mathutil import approach_quat, quat_angle_between, quat_rotate
from zion_agent.robots import urdf_catalog
from zion_agent.robots.b601_kinematics import default_b601_kinematics
from zion_agent.robots.urdf import JointMap, UrdfError, build_kinematics, load_urdf
from zion_agent.robots.urdf_catalog import ARM_MODELS, UrdfSource, fetch_urdf, load_arm

# A five-joint arm shaped like a SO-101: pan, three parallel pitch joints, roll.
FIVE = [
    ("pan", "0 0 0.1", "0 0 1", 3.0),
    ("lift", "0 0 0.05", "0 1 0", 1.8),
    ("elbow", "0 0 0.2", "0 1 0", 2.2),
    ("flex", "0.2 0 0", "0 1 0", 1.8),
    ("roll", "0.05 0 0", "1 0 0", 3.0),
]


def write(tmp_path, body, name="arm.urdf"):
    path = tmp_path / name
    path.write_text(f'<robot name="arm">{body}</robot>')
    return path


def joint(name, parent, child, xyz="0 0 0", axis="0 0 1", limit=3.0, kind="revolute", extra=""):
    return (
        f'<joint name="{name}" type="{kind}"><parent link="{parent}"/><child link="{child}"/>'
        f'<origin xyz="{xyz}"/><axis xyz="{axis}"/><limit lower="{-limit}" upper="{limit}"/>{extra}</joint>'
    )


@pytest.fixture
def five(tmp_path):
    links = ["base", *[f"l{i}" for i in range(1, 6)]]
    body = "".join(joint(n, links[i], links[i + 1], xyz, ax, lim) for i, (n, xyz, ax, lim) in enumerate(FIVE))
    return write(tmp_path, body + joint("tool", "l5", "tcp", "0.1 0 0", kind="fixed"))


def test_vendored_urdf_and_mjcf_describe_the_same_arm():
    model = load_urdf(urdf_catalog.VENDORED_B601)
    reference = default_b601_kinematics()
    names = list(reference.joint_names)
    moving = [j.name for j in model.joints if j.moves][:6]
    tip = next(j.child for j in model.joints if j.name == moving[-1])
    kin = build_kinematics(model, tip=tip, joints=[JointMap(n, u) for n, u in zip(names, moving)])
    rng = np.random.default_rng(3)
    flange_to_tool = None
    for _ in range(10):
        q = [float(rng.uniform(lo, hi)) for lo, hi in reference.get_joint_limits_deg().values()]
        relative = np.linalg.inv(kin.forward_matrix(q)) @ reference.forward_matrix(q)
        if flange_to_tool is None:
            flange_to_tool = relative
        np.testing.assert_allclose(relative, flange_to_tool, atol=2e-3)


def test_analytic_jacobian_matches_finite_differences():
    kin = default_b601_kinematics()
    q = np.radians([10.0, 45.0, 60.0, -15.0, 20.0, 5.0])
    jp, _, _, _ = kin.jacobian(q)
    for i in range(6):
        step = np.zeros(6)
        step[i] = 1e-6
        diff = kin.forward(np.degrees(q + step))[0] - kin.forward(np.degrees(q - step))[0]
        np.testing.assert_allclose(jp[:, i], diff / 2e-6, atol=1e-6)


def test_five_joint_arm_reaches_position_pitch_and_roll_and_reports_its_yaw(five):
    kin = build_kinematics(load_urdf(five), tip="tcp")
    assert kin.free_yaw
    target = [0.22, 0.12, 0.12]
    asked = approach_quat(135.0, 0.0, 0.0)
    ik = kin.solve_ik(target, asked, position_tolerance_m=0.002, rotation_tolerance_rad=0.02)
    assert ik.converged
    pos, quat = kin.forward(ik.joint_positions_deg)
    assert np.linalg.norm(pos - target) < 0.002
    # The arm leans where its base points; the pitch is the one that was asked for.
    bearing = np.degrees(np.arctan2(target[1], target[0]))
    assert ik.yaw_offset_deg == pytest.approx(bearing, abs=1.5)
    assert quat_angle_between(quat, approach_quat(135.0, ik.yaw_offset_deg)) < 0.03
    assert "yaw_offset_deg" in ik.to_dict()


def test_unreachable_target_does_not_converge(five):
    kin = build_kinematics(load_urdf(five), tip="tcp")
    assert not kin.solve_ik([2.0, 0.0, 0.1]).converged
    with pytest.raises(ValueError):
        kin.solve_ik([float("nan"), 0.0, 0.1])


def test_joint_map_applies_sign_and_zero_to_motion_and_limits(tmp_path):
    path = write(tmp_path, joint("j", "base", "l1", limit=1.0) + joint("t", "l1", "tcp", "1 0 0", kind="fixed"))
    plain = build_kinematics(load_urdf(path), tip="tcp")
    mapped = build_kinematics(load_urdf(path), tip="tcp", joints=[JointMap("robot_j", "j", sign=-1.0, offset_deg=30.0)])
    np.testing.assert_allclose(mapped.forward_matrix([10.0]), plain.forward_matrix([20.0]), atol=1e-12)
    lo, hi = mapped.get_joint_limits_deg()["robot_j"]
    limit = np.degrees(1.0)
    assert (lo, hi) == (pytest.approx(30.0 - limit), pytest.approx(30.0 + limit))


def test_prismatic_joint_is_in_millimetres(tmp_path):
    path = write(tmp_path, joint("slide", "base", "tcp", axis="1 0 0", limit=0.1, kind="prismatic"))
    kin = build_kinematics(load_urdf(path), tip="tcp")
    assert kin.forward([50.0])[0] == pytest.approx([0.05, 0.0, 0.0])
    assert kin.solve_ik([0.08, 0.0, 0.0]).joint_positions_deg["slide"] == pytest.approx(80.0, abs=4.0)


@pytest.mark.parametrize(
    "body, tip, code",
    [
        ("<joint name='j' type='revolute'/>", "tcp", "invalid_urdf"),
        (joint("j", "base", "tcp", axis="0 0 0"), "tcp", "invalid_urdf"),
        (joint("j", "base", "tcp", xyz="0 nan 0"), "tcp", "invalid_urdf"),
        (joint("j", "base", "tcp", limit=0.0), "tcp", "invalid_urdf"),
        (joint("j", "base", "tcp", kind="floating"), "tcp", "unsupported_joint"),
        (joint("j", "base", "tcp", kind="fixed"), "tcp", "invalid_urdf"),
        (joint("j", "base", "tcp"), "hand", "unknown_frame"),
    ],
)
def test_unusable_models_are_refused(tmp_path, body, tip, code):
    with pytest.raises(UrdfError) as err:
        build_kinematics(load_urdf(write(tmp_path, body)), tip=tip)
    assert err.value.code == code


def test_unmapped_moving_joint_is_refused(five):
    with pytest.raises(UrdfError) as err:
        build_kinematics(load_urdf(five), tip="tcp", joints=[JointMap("pan", "pan")])
    assert err.value.code == "unknown_joint"


def test_files_that_are_not_a_urdf_are_refused(tmp_path):
    bad = tmp_path / "bad.urdf"
    for text in ("not xml", "<mujoco/>", '<!DOCTYPE r [<!ENTITY a "b">]><robot name="x">&a;</robot>'):
        bad.write_text(text)
        with pytest.raises(UrdfError) as err:
            load_urdf(bad)
        assert err.value.code == "invalid_urdf"
    with pytest.raises(UrdfError) as err:
        load_urdf(tmp_path / "missing.urdf")
    assert err.value.code == "urdf_not_found"


class Reply:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass


def test_download_is_checked_cached_and_never_kept_when_wrong(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(urdf_catalog.requests, "get", lambda url, timeout: calls.append(url) or Reply(b"<robot/>"))
    good = UrdfSource("https://example.org/a.urdf", hashlib.sha256(b"<robot/>").hexdigest(), "MIT")
    assert fetch_urdf(good, tmp_path).read_bytes() == b"<robot/>"
    fetch_urdf(good, tmp_path)
    assert len(calls) == 1
    with pytest.raises(UrdfError) as err:
        fetch_urdf(UrdfSource("https://example.org/b.urdf", "0" * 64, "MIT"), tmp_path)
    assert err.value.code == "checksum_mismatch"
    assert len(list(tmp_path.iterdir())) == 1


def test_offline_download_says_what_to_do(tmp_path, monkeypatch):
    def offline(url, timeout):
        raise urdf_catalog.requests.ConnectionError("no route")

    monkeypatch.setattr(urdf_catalog.requests, "get", offline)
    with pytest.raises(UrdfError) as err:
        fetch_urdf(ARM_MODELS["so101_follower"].source, tmp_path)
    assert err.value.code == "download_failed" and "URDF file" in err.value.message


@pytest.mark.skipif(not os.environ.get("ZION_TEST_DOWNLOADS"), reason="downloads the published URDFs")
@pytest.mark.parametrize("name", sorted(ARM_MODELS))
def test_every_catalogue_arm_solves_ik(name, tmp_path_factory):
    model = ARM_MODELS[name]
    kin = load_arm(model, tmp_path_factory.getbasetemp() / "urdf")
    assert kin.joint_names == tuple(j.robot for j in model.joints)
    rng = np.random.default_rng(1)
    solved = 0
    for _ in range(10):
        limits = [(max(lo, -180.0), min(hi, 180.0)) for lo, hi in kin.get_joint_limits_deg().values()]
        q = [float((lo + hi) / 2 + rng.uniform(-0.35, 0.35) * (hi - lo)) for lo, hi in limits]
        pos, quat = kin.forward(q)
        ik = kin.solve_ik(pos, quat)
        solved += ik.converged
        if ik.converged:
            assert np.linalg.norm(kin.forward(ik.joint_positions_deg)[0] - pos) <= 0.0041
    assert solved >= 9
    if name in ("so101_follower", "omx_follower"):
        # At zero these arms reach forward, so the tool's approach axis must be +X.
        np.testing.assert_allclose(quat_rotate(kin.forward([0.0] * 5)[1], [1, 0, 0]), [1, 0, 0], atol=0.02)
