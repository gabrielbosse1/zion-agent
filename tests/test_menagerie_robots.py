"""Robot-agnostic Menagerie integration.

All robot assets used here are vendored under ``sim/assets/menagerie`` (no
network access in tests).  Each test verifies a reusable architectural layer:
loading/introspection, IK, TCP/gripper/camera interfaces and robot substitution
across substantially different kinematic chains.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.integration

VENDORED_MODELS = [
    "rebot_b601_rs",
    "franka_emika_panda",
    "universal_robots_ur5e",
    "kuka_iiwa_14",
    "kinova_gen3",
    "robotstudio_so101",
    "trs_so_arm100",
    "trossen_wx250s",
    "dynamixel_2r",
    "ufactory_lite6",
]


def _close(engine):
    try:
        engine.close()
    except Exception:
        pass


def test_menagerie_catalog_vendored_and_manifest_provenance():
    from zion_agent.sim.menagerie import (
        DEFAULT_REF,
        MENAGERIE_ROBOTS,
        get_catalog_info,
        local_model_dir,
        model_manifest,
        vendored_root,
    )
    from zion_agent.sim.menagerie import VENDORED_MODELS as VENDORED_CATALOG

    assert len(MENAGERIE_ROBOTS) >= 20
    for mid in ("franka_emika_panda", "universal_robots_ur5e", "robotstudio_so101", "dynamixel_2r"):
        assert mid in MENAGERIE_ROBOTS
        path = local_model_dir(mid)
        assert path is not None and path.is_dir(), mid
        info = get_catalog_info(mid)
        assert (path / info.entry_xml).is_file()
        manifest = model_manifest(path)
        assert manifest["schema"] == "zion_agent.menagerie_model.v1"
        assert manifest["repo"] == "google-deepmind/mujoco_menagerie"
        assert manifest["ref"] == DEFAULT_REF
        assert manifest["retrieved_via"].startswith("github_tree_api")
        assert manifest["files"]
    # Vendored subset has no .git directory (never cloned).
    for d in vendored_root().iterdir():
        if d.is_dir():
            assert not (d / ".git").exists()
    assert set(VENDORED_CATALOG) <= set(MENAGERIE_ROBOTS)


def test_menagerie_fetcher_selects_only_requested_directory_without_clone(tmp_path, monkeypatch):
    from zion_agent.sim import menagerie

    tree = [
        {"type": "blob", "path": "fake_arm/fake_arm.xml", "sha": "sha-xml"},
        {"type": "blob", "path": "fake_arm/assets/mesh.stl", "sha": "sha-mesh"},
        {"type": "blob", "path": "fake_arm/LICENSE", "sha": "sha-lic"},
        {"type": "blob", "path": "other_robot/other.xml", "sha": "sha-other"},
    ]
    requested: list[str] = []

    monkeypatch.setattr(menagerie, "fetch_tree", lambda ref=None, **kw: tree)

    def fake_download(path, ref, expected_sha, **kw):
        requested.append(path)
        assert path.startswith("fake_arm/")
        return f"data:{path}".encode()

    monkeypatch.setattr(menagerie, "_download_blob", fake_download)
    dest = menagerie.fetch_menagerie_model("fake_arm", ref="testref", cache_dir=tmp_path)
    assert dest == tmp_path / "testref" / "fake_arm"
    assert (dest / "fake_arm.xml").is_file()
    assert (dest / "assets" / "mesh.stl").is_file()
    assert (dest / "LICENSE").is_file()
    assert not (tmp_path / "testref" / "other_robot").exists()
    assert sorted(requested) == sorted(
        [
            "fake_arm/fake_arm.xml",
            "fake_arm/assets/mesh.stl",
            "fake_arm/LICENSE",
        ]
    )
    manifest = json.loads((dest / menagerie.MANIFEST_NAME).read_text())
    assert manifest["repo_dir"] == "fake_arm"
    assert manifest["entry_xml"] == "fake_arm.xml"
    assert set(manifest["files"]) == {"fake_arm.xml", "assets/mesh.stl", "LICENSE"}
    # Missing robot directory is reported structurally.
    with pytest.raises(menagerie.MenagerieError) as exc:
        menagerie.fetch_menagerie_model("missing_robot", ref="testref", cache_dir=tmp_path)
    assert exc.value.code == "not_found"


def test_menagerie_cache_refetches_when_xml_referenced_asset_is_missing(tmp_path, monkeypatch):
    from zion_agent.sim import menagerie

    xml = b'<mujoco><compiler meshdir="assets"/><asset><mesh file="link2.stl"/></asset></mujoco>'
    tree = [
        {"type": "blob", "path": "ufactory_xarm7/xarm7.xml", "sha": "sha-xml"},
        {"type": "blob", "path": "ufactory_xarm7/assets/link2.stl", "sha": "sha-mesh"},
    ]
    stale = tmp_path / "testref" / "ufactory_xarm7"
    (stale / "assets").mkdir(parents=True)
    (stale / "xarm7.xml").write_bytes(xml)
    (stale / "assets" / "link2.stl").unlink(missing_ok=True)
    (stale / menagerie.MANIFEST_NAME).write_text(json.dumps({"files": {"xarm7.xml": "sha-xml"}}), encoding="utf-8")
    monkeypatch.setattr(menagerie, "fetch_tree", lambda ref=None, **kw: tree)
    requested: list[str] = []

    def fake_download(path, ref, expected_sha, **kw):
        requested.append(path)
        return xml if path.endswith(".xml") else b"mesh"

    monkeypatch.setattr(menagerie, "_download_blob", fake_download)
    # A manifest that omits a mesh referenced by the XML is not a usable cache.
    assert not menagerie._manifest_valid(stale, "xarm7.xml")
    dest = menagerie.fetch_menagerie_model("ufactory_xarm7", ref="testref", cache_dir=tmp_path)
    assert dest == stale
    assert (dest / "assets" / "link2.stl").read_bytes() == b"mesh"
    assert sorted(requested) == ["ufactory_xarm7/assets/link2.stl", "ufactory_xarm7/xarm7.xml"]


def test_concurrent_menagerie_fetch_produces_one_complete_cache(tmp_path, monkeypatch):
    import threading

    from zion_agent.sim import menagerie

    xml = b'<mujoco><compiler meshdir="assets"/><asset><mesh file="mesh.stl"/></asset></mujoco>'
    tree = [
        {"type": "blob", "path": "fake_arm/fake_arm.xml", "sha": "sha-xml"},
        {"type": "blob", "path": "fake_arm/assets/mesh.stl", "sha": "sha-mesh"},
    ]
    monkeypatch.setattr(menagerie, "fetch_tree", lambda ref=None, **kw: tree)
    downloads: list[str] = []
    lock = threading.Lock()

    def slow_download(path, ref, expected_sha, **kw):
        import time

        with lock:
            downloads.append(path)
        time.sleep(0.05)
        return xml if path.endswith(".xml") else b"mesh"

    monkeypatch.setattr(menagerie, "_download_blob", slow_download)
    results: list[object] = []

    def fetch():
        try:
            results.append(menagerie.fetch_menagerie_model("fake_arm", ref="testref", cache_dir=tmp_path))
        except Exception as exc:  # pragma: no cover - assertion below reports it
            results.append(exc)

    threads = [threading.Thread(target=fetch) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 2 and all(isinstance(r, Path) for r in results)
    assert results[0] == results[1] == tmp_path / "testref" / "fake_arm"
    assert (results[0] / "fake_arm.xml").is_file() and (results[0] / "assets" / "mesh.stl").is_file()
    assert sorted(downloads) == ["fake_arm/assets/mesh.stl", "fake_arm/fake_arm.xml"]


def test_registry_discovers_and_builds_menagerie_robot(tmp_path):
    from zion_agent.config import AppConfig
    from zion_agent.robots.registry import RobotRegistry

    cfg = AppConfig()
    entries = {d.robot_id: d for d in RobotRegistry.discover(cfg)}
    for mid in ("franka_emika_panda", "kinova_gen3", "robotstudio_so101"):
        rid = f"sim://{mid}/pick_place"
        assert rid in entries
        assert entries[rid].available is True
        assert "menagerie" in entries[rid].label.lower()
    system, engine = RobotRegistry.create_system("sim://franka_emika_panda/pick_place", cfg)
    try:
        assert engine is not None and engine.robot_model.name == "franka_emika_panda"
        system.connect_all()
        assert system.primary.is_connected
        caps = system.primary.get_capabilities()
        assert caps.arm_dof == 7 and caps.dof == 8
        assert caps.model == "franka_emika_panda"
        info = system.primary.get_info()
        assert info["model_source"] == "menagerie"
        assert "wrist_rgb" in info["cameras"]
    finally:
        system.disconnect_all()
        _close(engine)


@pytest.mark.parametrize("model_id", VENDORED_MODELS)
def test_robot_loading_ik_cameras_state_and_control(model_id):
    from zion_agent.mathutil import quat_normalize
    from zion_agent.robots.base import RobotError
    from zion_agent.robots.simulation import SimRobot
    from zion_agent.sim.engine import MuJoCoEngine

    engine = MuJoCoEngine("pick_place", robot_model=model_id, width=48, height=32)
    try:
        spec = engine.robot_model
        info = engine.get_info()
        assert info["robot_model"] == model_id
        assert len(engine.arm_joints) == len(spec.arm_joints) >= 2
        assert len(engine.joint_names) == len(spec.all_joints)
        # Joint and actuator discovery is complete and limits are finite.
        limits = engine.get_joint_limits_deg()
        assert set(limits) == set(engine.joint_names)
        for j, (lo, hi) in limits.items():
            assert math.isfinite(lo) and math.isfinite(hi) and hi > lo, (model_id, j, lo, hi)
        # End-effector identification: TCP site + gripper metadata.
        tcp = engine.get_tcp_pose()
        assert len(tcp["position"]) == 3 and len(tcp["quaternion"]) == 4
        assert abs(float(np.linalg.norm(tcp["quaternion"])) - 1.0) < 1e-3
        if spec.gripper_name:
            assert spec.gripper_type in ("parallel_jaw", "dexterous_hand", "unknown")
            assert engine._has_gripper
        else:
            assert spec.gripper_type == "none" and not engine._has_gripper
        # Cameras initialize and produce RGB-D observations.
        cams = engine.camera_names()
        assert "overhead_rgb" in cams and "wrist_rgb" in cams
        ci = engine.camera_info("wrist_rgb", 48, 32)
        assert ci["fx"] > 0 and len(ci["position_m"]) == 3
        rgb, depth = engine.render("overhead_rgb", width=48, height=32, depth=True)
        assert rgb.shape == (32, 48, 3) and rgb.dtype == np.uint8
        assert depth.shape == (32, 48) and float(np.nanmin(depth)) > 0.0
        rgb_w, _ = engine.render("wrist_rgb", width=48, height=32)
        assert rgb_w.shape == (32, 48, 3)
        # IK from a reachable FK sample (position + orientation constrained).
        rng = np.random.RandomState(3)
        arm = list(engine.arm_joints)
        q = {j: float(rng.uniform(*limits[j])) for j in arm}
        fk = engine.forward_kinematics(q)
        assert fk["supported"]
        target = fk["position_m"]
        ik = engine.solve_ik(target, q_init_deg=q, max_iterations=150)
        assert ik.converged and ik.position_error_m < 0.006, (model_id, ik.to_dict())
        assert set(ik.joint_positions_deg) == set(arm)
        q_ori = np.asarray(fk["quaternion_wxyz"], dtype=float)
        ik_ori = engine.solve_ik(target, quat_normalize(q_ori), q_init_deg=q, max_iterations=180)
        assert ik_ori.position_error_m < 0.015
        # RobotInterface state/control through the same path as B601.
        robot = SimRobot(engine, f"sim://{model_id}/pick_place")
        robot.connect()
        try:
            st = robot.get_state()
            assert set(st.joint_positions_deg) == set(engine.joint_names)
            assert st.tcp_pose is not None
            assert robot.health_check().ok
            caps = robot.get_capabilities()
            assert caps.model == model_id
            assert caps.arm_dof == len(engine.arm_joints)
            # Small joint command uses model-specific names/aliases.
            j0 = engine.arm_joints[0]
            lo, hi = limits[j0]
            delta = max(-1.0, min(1.0, (hi - lo) * 0.02))
            target_j = float(np.clip(st.joint_positions_deg[j0] + delta, lo, hi))
            res = robot.command_joints({j0: target_j}, duration_s=0.25, timeout_s=5.0)
            assert res.ok, res.message
            assert abs(robot.get_state().joint_positions_deg[j0] - target_j) < 4.0
            if spec.gripper_name:
                g_open = robot.set_gripper(100.0, duration_s=0.35)
                assert g_open.ok
                p100 = robot.get_state().gripper_open_percent
                g_close = robot.set_gripper(0.0, duration_s=0.35)
                assert g_close.ok
                p0 = robot.get_state().gripper_open_percent
                assert p100 > p0 + 40.0, (model_id, p100, p0)
            else:
                with pytest.raises(RobotError) as exc:
                    robot.set_gripper(50.0)
                assert exc.value.code == "unsupported"
            robot.reset_simulation()
            assert robot.get_state().tcp_pose is not None
        finally:
            robot.disconnect()
    finally:
        _close(engine)
