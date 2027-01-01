"""Invariant harness contracts: camera-agnostic selection, raw episodes,
tool views, thin adapters over fake worlds, IK requirement, optional policy.

These tests use fakes/stand-ins only (no MuJoCo rendering, no LeRobot, no
model weights) so they run in the fast CI job everywhere.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from zion_agent.harness import (
    CameraView,
    HarnessContractError,
    Observation,
    RawAction,
    RawEpisode,
    ToolCall,
    ToolView,
    Verification,
    flattened_calls,
    raw_episode_from_dict,
    raw_episode_from_file,
    require_execution_ik,
    select_cameras,
    trajectory_dict_from_raw_episode,
)
from zion_agent.harness.adapters import (
    LeRobotBenchmarkEpisodeAdapter,
    LeRobotRobotEpisodeAdapter,
    RLEpisodeAdapter,
    SimulationEpisodeAdapter,
    probe_lerobot,
)
from zion_agent.harness.episode import BaseEpisodeAdapter
from zion_agent.tools.base import Services, Tool, ToolContext, ToolRegistry, prop, tool_schema

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Camera selection: arbitrary setups, no assumed indices or streams
# --------------------------------------------------------------------------- #


def _meta(camera_id, *, depth=False, kind="simulation", alias=""):
    return {"camera_id": camera_id, "supports_depth": depth, "kind": kind, "alias": alias, "width": 320, "height": 240}


def test_select_cameras_any_setup():
    names = lambda views: [v.name for v in views]  # noqa: E731
    # 3D static + wrist, 2D-only, wrist-only, static-only, mixed, empty.
    both = [_meta("deck_cam", depth=True), _meta("arm_eye", depth=True)]
    assert names(select_cameras(both)) == ["deck_cam", "arm_eye"]
    assert names(select_cameras([_meta("only_cam")])) == ["only_cam"]
    assert names(select_cameras([_meta("wrist_rgb")])) == ["wrist_rgb"]
    assert names(select_cameras([_meta("bench")])) == ["bench"]
    assert select_cameras([]) == []
    assert select_cameras(None) == []


def test_select_cameras_prefer_and_depth_filter():
    cams = [_meta("wrist_rgb", depth=True), _meta("overhead_rgb"), _meta("side_cam", depth=True)]
    ordered = select_cameras(cams, prefer_keywords=("overhead", "wrist"))
    assert [v.name for v in ordered] == ["overhead_rgb", "wrist_rgb", "side_cam"]
    depth_only = select_cameras(cams, require_depth=True)
    assert [v.name for v in depth_only] == ["wrist_rgb", "side_cam"]
    wrist_only = select_cameras(cams, kinds=("wrist",))
    assert [v.name for v in wrist_only] == ["wrist_rgb"]
    assert [v.name for v in select_cameras(cams, limit=1)] == ["wrist_rgb"]


def test_select_cameras_dedupes_and_accepts_frames_and_names():
    assert [v.name for v in select_cameras(["a", "a", _meta("a"), _meta("b")])] == ["a", "b"]
    view = CameraView(name="x", has_depth=True)
    assert select_cameras([view])[0] is view


def test_camera_view_from_manager_dict():
    view = CameraView.from_dict(
        {
            "camera_id": "sim:pick_place:overhead_rgb",
            "alias": "overhead",
            "kind": "simulation",
            "supports_depth": True,
            "width": 640,
            "height": 480,
            "intrinsics": {"fx": 300.0},
        }
    )
    assert view.name == "sim:pick_place:overhead_rgb"
    assert view.role == "overhead" and view.has_depth
    assert view.to_dict()["width"] == 640


# --------------------------------------------------------------------------- #
# Raw actions / episodes / tool views (dataset decoupling)
# --------------------------------------------------------------------------- #


def test_raw_action_classifies_ik_joint_and_gripper_targets():
    pose = RawAction.from_tool_call(
        ToolCall(
            "move_linear",
            {"x": 0.3, "y": 0.1, "z": 0.2, "quaternion": [1, 0, 0, 0]},
        )
    )
    assert pose.kind == "ik_pose" and pose.position_m == [0.3, 0.1, 0.2]
    joints = RawAction.from_tool_call(ToolCall("move_to_joints", {"positions": {"shoulder_pan": 10}}))
    assert joints.kind == "joints" and joints.joint_positions_deg == {"shoulder_pan": 10.0}
    grip = RawAction.from_tool_call(ToolCall("set_gripper", {"open_percent": 50}))
    assert grip.kind == "gripper" and grip.gripper_open_percent == 50.0
    numeric = RawAction.from_value([0.1, -0.2])
    assert numeric.kind == "env_action" and numeric.to_tool_call() is None


def test_raw_episode_json_round_trip(tmp_path):
    episode = RawEpisode(
        episode_id="ep1", task_id="t", objective="pick", robot_id="r", environment="simulation", seed=7
    )
    episode.add_step(RawAction.from_tool_call(ToolCall("get_robot_state", {})), result={"ok": True})
    episode.verification = Verification(outcome="success", success=True, checks=["moved"])
    path = episode.to_json_file(tmp_path / "raw.json")
    loaded = RawEpisode.from_json_file(path)
    assert loaded.to_dict() == episode.to_dict()
    assert [c.name for c in loaded.tool_calls()] == ["get_robot_state"]


def test_tool_view_renames_without_touching_raw():
    episode = RawEpisode(episode_id="ep1")
    episode.add_step(RawAction.from_tool_call(ToolCall("move_to_joints", {"positions": {"a": 1}, "speed": 2})))
    view = ToolView(
        tool_renames={"move_to_joints": "move_joints"},
        argument_renames={"move_to_joints": {"positions": "joint_positions_deg"}},
        drop_arguments={"move_to_joints": ["speed"]},
    )
    projected = episode.tool_calls(view)
    assert projected[0].name == "move_joints"
    assert projected[0].arguments == {"joint_positions_deg": {"a": 1}}
    # The raw recording is untouched: identity projection still returns the original call.
    assert episode.tool_calls()[0].arguments == {"positions": {"a": 1}, "speed": 2}


@pytest.mark.parametrize("name", ["bench_cover.json", "pick_place.json", "audio_35mm_insert.json"])
def test_existing_trajectories_convert_losslessly(name):
    original = json.loads((ROOT / "trajectories" / name).read_text())
    episode = raw_episode_from_file(ROOT / "trajectories" / name)
    assert episode.task_id == original["task_id"]
    assert episode.objective == original["objective"]
    assert episode.seed == original["seeds"]["scene_seed"]
    assert episode.verification is not None and episode.verification.success
    assert flattened_calls(trajectory_dict_from_raw_episode(episode)) == flattened_calls(original)


def test_trajectory_projection_under_new_tool_names():
    episode = raw_episode_from_file(ROOT / "trajectories" / "bench_cover.json")
    view = ToolView(
        tool_renames={"move_to_joints": "move_joints"},
        argument_renames={"move_to_joints": {"positions": "joint_positions_deg"}},
    )
    projected = trajectory_dict_from_raw_episode(episode, view)
    renamed = [c for c in flattened_calls(projected) if c[0] == "move_joints"]
    assert renamed and "joint_positions_deg" in renamed[0][1]
    # Raw episode still projects to the recorded names.
    assert any(c.name == "move_to_joints" for c in episode.tool_calls())


def test_tool_rl_record_converts():
    record = {
        "schema": "zion_agent.rl_tool_trajectory.v1",
        "episode_id": "ep9",
        "task_id": "pick",
        "environment": "simulation",
        "robot": "rebot_b601_rs",
        "seed": 3,
        "turns": [
            {
                "assistant_text": "go",
                "tool_calls": [{"name": "move_to_joints", "arguments": {"positions": {"a": 1}}}],
                "results": [{"ok": True}],
            }
        ],
        "verification": {"outcome": "success", "success": True, "checks": ["held"]},
    }
    episode = raw_episode_from_dict(record)
    assert episode.episode_id == "ep9" and episode.seed == 3
    assert episode.steps[0].action.kind == "joints"
    assert episode.verification is not None and episode.verification.success


# --------------------------------------------------------------------------- #
# Verification shape compatibility
# --------------------------------------------------------------------------- #


def test_verification_from_existing_shapes():
    assert Verification.from_dict({"outcome": "success", "checks": [1]}).success
    assert Verification.from_dict({"verification": {"outcome": "success"}, "success": True}).success
    assert Verification.from_dict({"success": False}).outcome == "failure"
    assert Verification.from_dict(None).outcome == "failure"


# --------------------------------------------------------------------------- #
# Fake adapters: invariant loop, optional policy, registry execution
# --------------------------------------------------------------------------- #


class _EchoRegistryEnv(BaseEpisodeAdapter):
    """Fake tool-flavour world executing through the real ToolRegistry."""

    environment = "fake_tools"

    def __init__(self, registry, ctx):
        super().__init__(task_id="echo_task", objective="echo", robot_id="fake")
        self.registry = registry
        self.ctx = ctx
        self.calls_seen = 0

    def _reset(self, seed, **options):
        return Observation(
            task_id=self.task_id,
            objective=self.objective,
            cameras={v.name: v for v in select_cameras([_meta("any_cam", depth=True)])},
        )

    def _execute_tool_calls(self, calls, *, assistant_text=""):
        self.calls_seen += len(calls)
        return self.execute_via_registry(self.registry, self.ctx, calls)

    def _verify(self):
        return {
            "outcome": "success" if self.calls_seen else "failure",
            "success": bool(self.calls_seen),
            "checks": ["echoed"],
        }

    def _close(self):
        pass


def _echo_registry():
    registry = ToolRegistry()

    def _echo(ctx, message=""):
        return {"echo": message}

    registry.register(
        Tool(
            "echo_tool",
            "Echo.",
            "meta",
            _echo,
            input_schema=tool_schema({"message": prop("string", "text")}),
        )
    )
    return registry, ToolContext(Services(), origin="direct")


def test_base_adapter_run_episode_with_policy_and_registry():
    registry, ctx = _echo_registry()
    adapter = _EchoRegistryEnv(registry, ctx)
    seen = []

    def policy(observation):
        seen.append(observation)
        if len(seen) == 1:
            return [ToolCall("echo_tool", {"message": "hi"})]
        return None

    episode = adapter.run_episode(policy, seed=5)
    adapter.close()
    assert episode.verification is not None and episode.verification.success
    assert len(episode.steps) == 1
    assert episode.steps[0].result == {
        "ok": True,
        "tool": "echo_tool",
        "data": {"echo": "hi"},
        "error": None,
        "duration_ms": episode.steps[0].result["duration_ms"],
        "started_at": episode.steps[0].result["started_at"],
        "finished_at": episode.steps[0].result["finished_at"],
    }
    assert episode.steps[0].observation["cameras"]["any_cam"]["has_depth"] is True
    assert episode.seed == 5 and episode.environment == "fake_tools"


def test_base_adapter_without_policy_records_episode():
    # No WAM/VLA/model at all: reset + verify is a valid (empty) episode.
    registry, ctx = _echo_registry()
    adapter = _EchoRegistryEnv(registry, ctx)
    episode = adapter.run_episode(None, seed=1)
    assert episode.steps == []
    assert episode.verification is not None and not episode.verification.success


def test_adapter_contract_errors():
    registry, ctx = _echo_registry()
    adapter = _EchoRegistryEnv(registry, ctx)
    with pytest.raises(HarnessContractError) as excinfo:
        adapter.step_tool_calls([ToolCall("echo_tool", {})])
    assert excinfo.value.code == "not_reset"
    with pytest.raises(HarnessContractError) as excinfo:
        adapter.run_episode(lambda obs: [0.1], mode="actions", seed=1)
    assert excinfo.value.code == "unsupported_action_mode"


# --------------------------------------------------------------------------- #
# Thin adapters over existing env shapes (fakes with the real signatures)
# --------------------------------------------------------------------------- #


class _FakeToolEnv:
    """Shape of ToolTaskEnvironment / SimulationToolAdapter."""

    task_id = "pick_place"
    robot_model = "rebot_b601_rs"

    def __init__(self):
        self.turns = 0
        self.closed = False

    def reset(self, *, seed=None, **options):
        return {
            "task_id": self.task_id,
            "objective": "pick it",
            "messages": [],
            "tools": [],
            "seeds": {"scene_seed": seed},
        }

    def step(self, tool_calls, *, assistant_text="", metadata=None):
        self.turns += 1
        return {"results": [{"ok": True, "tool": c["name"], "data": {}} for c in tool_calls], "turn_index": self.turns}

    def verify(self):
        return {"outcome": "success", "verified": True, "success": True, "checks": [{"id": "held", "passed": True}]}

    def close(self):
        self.closed = True


def test_simulation_adapter_over_tool_env():
    env = _FakeToolEnv()
    adapter = SimulationEpisodeAdapter(env)
    episode = adapter.run_episode(
        lambda obs: [ToolCall("get_robot_state", {})] if obs.step_index == 0 else None, seed=2
    )
    assert episode.verification is not None and episode.verification.success
    assert episode.steps[0].action.tool_name == "get_robot_state"
    adapter.close()
    assert env.closed


class _FakeBenchmarkEnv:
    """Shape of benchmarks.tool_play.BenchmarkToolEnvironment."""

    name = "FakeBench"

    def __init__(self):
        self.closed = False

    def reset(self, *, task_id, seed, **options):
        return {"task_id": task_id, "objective": "bench task", "messages": [], "tools": []}

    def step(self, tool_calls, *, assistant_text="", **options):
        return {"results": [{"ok": True} for _ in tool_calls]}

    def verify(self):
        return {
            "verification": {"outcome": "success", "verified": True},
            "outcome": "success",
            "success": True,
            "checks": [],
        }

    def close(self):
        self.closed = True


def test_lerobot_benchmark_adapter():
    env = _FakeBenchmarkEnv()
    adapter = LeRobotBenchmarkEpisodeAdapter(env, task_id="reach-v3", benchmark="Meta-World")
    episode = adapter.run_episode(
        lambda obs: [ToolCall("move_relative", {"x": 0.1})] if obs.step_index == 0 else None, seed=1000
    )
    assert episode.environment == "lerobot_benchmark"
    assert episode.steps[0].action.kind == "ik_pose" and episode.steps[0].action.position_m is None  # only x given
    assert episode.verification is not None and episode.verification.success
    adapter.close()
    assert env.closed


class _FakeGymEnv:
    """Gym-style env with arbitrary camera keys (some missing depth)."""

    task = "fake/reach"
    robot_model = "fake_arm"

    def __init__(self):
        self.closed = False
        self.steps = 0

    def reset(self, *, seed=None):
        return (
            {
                "observation.state": [0.0, 1.0],
                "observation.images.deck": [[0]],
                "observation.images.wrist_depth": [[0]],
                "depth_extra": [[0]],
            },
            {},
        )

    def step(self, action):
        self.steps += 1
        done = self.steps >= 2
        return (
            {"observation.state": [1.0, 1.0], "observation.images.deck": [[0]]},
            1.0 if done else 0.0,
            done,
            False,
            {"success": done, "is_success": done},
        )

    def close(self):
        self.closed = True


def test_rl_adapter_dynamic_cameras_and_actions():
    env = _FakeGymEnv()
    adapter = RLEpisodeAdapter(env)
    episode = adapter.run_episode(lambda obs: [0.0, 0.5], seed=3, mode="actions")
    assert episode.environment == "rl"
    assert len(episode.steps) == 2
    assert all(s.action.kind == "env_action" for s in episode.steps)
    first_obs = episode.steps[0].observation
    assert set(first_obs["cameras"]) == {"observation.images.deck", "observation.images.wrist_depth", "depth_extra"}
    assert first_obs["cameras"]["observation.images.wrist_depth"]["has_depth"] is True
    assert first_obs["cameras"]["observation.images.deck"]["has_depth"] is False
    assert episode.verification is not None and episode.verification.success
    adapter.close()
    assert env.closed


def test_rl_adapter_without_policy():
    adapter = RLEpisodeAdapter(_FakeGymEnv())
    episode = adapter.run_episode(None, seed=1, mode="actions")
    assert episode.steps == []


# --------------------------------------------------------------------------- #
# Real-robot adapter: IK required, verifier required for success
# --------------------------------------------------------------------------- #


class _FakeIKRobot:
    robot_id = "fake://arm"
    kind = "hardware"

    def get_capabilities(self):
        return type("Caps", (), {"supports_ik": True})()

    def solve_ik(self, *args, **kwargs):  # pragma: no cover - marker only
        raise AssertionError("not called")

    def get_state(self):
        return type("State", (), {"to_dict": lambda self: {"joint_positions_deg": {}}})()


class _FakeApp:
    def __init__(self, robot):
        self.robot = robot
        self.cameras = None
        self.calls = []
        registry, ctx = _echo_registry()
        self._registry, self._ctx = registry, ctx

    def get_robot(self, selector=None):
        return self.robot

    def call_tool(self, name, arguments=None, origin="ui"):
        self.calls.append((name, arguments or {}))
        return self._registry.execute(name, arguments or {}, self._ctx)


def test_require_execution_ik():
    assert require_execution_ik(_FakeIKRobot()) is not None
    from zion_agent.robots.mock import MockReBot

    with pytest.raises(HarnessContractError) as excinfo:
        require_execution_ik(MockReBot())
    assert excinfo.value.code == "ik_unavailable"
    with pytest.raises(HarnessContractError):
        require_execution_ik(None)


def test_lerobot_robot_adapter_without_verifier_is_unverified():
    app = _FakeApp(_FakeIKRobot())
    adapter = LeRobotRobotEpisodeAdapter.from_app(app, task_id="pick", objective="pick")
    episode = adapter.run_episode(
        lambda obs: [ToolCall("echo_tool", {"message": "x"})] if obs.step_index == 0 else None, seed=1
    )
    assert app.calls == [("echo_tool", {"message": "x"})]
    assert episode.verification is not None and episode.verification.outcome == "unverified"
    assert not episode.verification.success


def test_lerobot_robot_adapter_with_verifier():
    app = _FakeApp(_FakeIKRobot())
    adapter = LeRobotRobotEpisodeAdapter.from_app(
        app, task_id="pick", verifier=lambda obs: {"outcome": "success", "success": True, "checks": ["held"]}
    )
    episode = adapter.run_episode(None, seed=1)
    assert episode.verification is not None and episode.verification.success


def test_lerobot_robot_adapter_rejects_mock_without_ik():
    from zion_agent.robots.mock import MockReBot

    with pytest.raises(HarnessContractError) as excinfo:
        LeRobotRobotEpisodeAdapter.from_app(_FakeApp(MockReBot()))
    assert excinfo.value.code == "ik_unavailable"


def test_probe_lerobot_never_loads():
    probe = probe_lerobot()
    assert probe["validated_version"] == "0.7.1"
    assert set(probe["features"]) == {"metaworld_sim", "robocasa_sim", "envs_make_env", "datasets", "policies"}
    assert isinstance(probe["installed"], bool)


def test_harness_public_api():
    import zion_agent.harness as harness

    for name in harness.__all__:
        assert hasattr(harness, name), name
