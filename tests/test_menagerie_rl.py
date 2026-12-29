"""Robot-agnostic Menagerie integration + RL environment compatibility tests.

All robot assets used here are vendored under ``sim/assets/menagerie`` (no
network access in tests).  Each test verifies a reusable architectural layer:
loading/introspection, IK, TCP/gripper/camera interfaces, robot substitution
and RL environment contracts across substantially different kinematic chains.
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
        except Exception as exc:  # pragma: no cover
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


@pytest.mark.parametrize(
    "model_id", ["rebot_b601_rs", "franka_emika_panda", "universal_robots_ur5e", "robotstudio_so101", "dynamixel_2r"]
)
def test_rl_env_robot_substitution_reach_contract(model_id):
    from zion_agent.rl import RandomPolicy, collect_rollout, make_env

    env = make_env("reach", model_id, width=48, height=32, include_camera=False, max_episode_steps=6, seed=11)
    try:
        obs, info = env.reset(seed=11)
        assert env.observation_space.contains(obs)
        assert set(obs) == {"joint_positions", "joint_velocities", "tcp_pose", "tcp_velocity", "goal"}
        assert env.action_space.shape == (env.action_dim,)
        assert env.action_dim == len(env.engine.arm_joints) + (1 if env.engine._has_gripper else 0)
        assert info["task"] == "reach" and info["step"] == 0
        # Same generic policy code works for every robot/DOF.
        pol = RandomPolicy(env.action_space, seed=5)
        roll = collect_rollout(env, pol, steps=14, seed=12)
        assert len(roll["rewards"]) == 14
        assert all(math.isfinite(r) for r in roll["rewards"])
        assert all("reward_terms" in i for i in roll["infos"])
        # Truncation works.
        assert any(i["truncated"] for i in roll["infos"])
        assert any(ep["length"] <= 6 for ep in roll["episodes"])
    finally:
        env.close()


def test_rl_env_success_termination_randomization_initial_states_and_cameras():
    from zion_agent.rl import make_env

    # Reach task: target given via reset options allows deterministic success termination.
    env = make_env("reach", "franka_emika_panda", width=48, height=32, include_camera=False, max_episode_steps=10)
    try:
        obs, _ = env.reset(seed=1)
        tcp = np.asarray(env.get_ground_truth_state()["tcp_pose"]["position"], dtype=float)
        obs, info = env.reset(seed=1, options={"reach_target": tcp.tolist()})
        obs, reward, terminated, truncated, info = env.step(np.zeros(env.action_dim, dtype=np.float32))
        assert info["success"] is True and terminated is True
        assert reward > 4.0, reward
    finally:
        env.close()

    # Pick-and-place task: camera/depth observations, randomization, configurable state.
    env = make_env(
        "pick_place",
        "franka_emika_panda",
        width=48,
        height=32,
        include_camera=True,
        include_depth=True,
        include_privileged_state=False,
        max_episode_steps=3,
    )
    try:
        obs1, _ = env.reset(seed=101)
        assert env.observation_space.contains(obs1)
        assert obs1["camera_overhead_rgb"].shape == (32, 48, 3)
        assert obs1["camera_overhead_rgb"].dtype == np.uint8
        assert obs1["depth_overhead_rgb"].shape == (32, 48)
        assert "camera_wrist_rgb" in obs1
        # No ground-truth object coordinates in default observations.
        assert not any("privileged" in k or "object" in k for k in obs1)
        obj1 = env.get_ground_truth_state()["objects"]["red_cube"]
        obs2, _ = env.reset(seed=202)
        obj2 = env.get_ground_truth_state()["objects"]["red_cube"]
        assert np.linalg.norm(np.asarray(obj1) - np.asarray(obj2)) > 1e-4
        # Reproducible with same seed.
        env.reset(seed=101)
        obj1b = env.get_ground_truth_state()["objects"]["red_cube"]
        assert np.allclose(obj1, obj1b, atol=1e-6)
        # Configurable initial state (object pose + joint state).
        obs3, _ = env.reset(
            seed=5,
            options={
                "object_poses": {"red_cube": [0.42, -0.25, 0.1225]},
                "joint_positions_deg": {"joint1": 12.0},
            },
        )
        obj3 = env.get_ground_truth_state()["objects"]["red_cube"]
        assert abs(obj3[0] - 0.42) < 0.04 and abs(obj3[1] + 0.25) < 0.04
        assert abs(env.get_robot_state()["joint_positions_deg"]["joint1"] - 12.0) < 0.5
        # Reward, truncation and task-success termination via placed object pose.
        _, r, term, trunc, info = env.step(np.zeros(env.action_dim, dtype=np.float32))
        assert math.isfinite(r) and not term
        _, r, term, trunc, info = env.step(np.zeros(env.action_dim, dtype=np.float32))
        _, r, term, trunc, info = env.step(np.zeros(env.action_dim, dtype=np.float32))
        assert trunc is True and info["truncated"] is True
        # Place object directly in bin to verify success termination condition.
        bin_pos = env.engine.body_position("bin") + np.array([0.0, 0.0, 0.04])
        env.reset(seed=5, options={"object_poses": {"red_cube": bin_pos.tolist()}, "randomize": False})
        env._lifted.add("red_cube")  # injected pose stands in for a lifted-and-placed cube
        _, r, term, trunc, info = env.step(np.zeros(env.action_dim, dtype=np.float32))
        assert term is True and info["success"] is True and r > 4.0
    finally:
        env.close()


def test_rl_env_privileged_observation_is_opt_in():
    from zion_agent.rl import make_env

    env = make_env(
        "pick_place",
        "kinova_gen3",
        width=32,
        height=24,
        include_camera=False,
        include_privileged_state=True,
        max_episode_steps=2,
    )
    try:
        obs, _ = env.reset(seed=4)
        assert "privileged_object_positions" in obs
        assert obs["privileged_object_positions"].shape == (3,)
        assert env.observation_space.contains(obs)
    finally:
        env.close()


def test_robot_agnostic_env_factory_and_available_environments():
    from zion_agent.rl import available_environments, make_env

    envs = available_environments()
    ids = {e["env_id"] for e in envs}
    assert "pick_place/rebot_b601_rs" in ids
    assert "sorting/franka_emika_panda" in ids
    assert "reach/dynamixel_2r" in ids
    # Different task implementations run unchanged on a substituted robot.
    env = make_env("sorting", "robotstudio_so101", width=32, height=24, include_camera=False, max_episode_steps=2)
    try:
        obs, _ = env.reset(seed=3)
        assert obs["joint_positions"].shape == (6,)
        _, r, term, trunc, info = env.step(np.zeros(env.action_dim, dtype=np.float32))
        assert math.isfinite(r) and info["task"] == "sorting"
    finally:
        env.close()
