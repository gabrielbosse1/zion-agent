"""Every tool keeps working when a capability is missing: no force, no hand-force sensor, no collision model.

The robots here are small fakes (no rendering): a gripper around an object of known width, an arm
that is blocked by a wall with one hole in it, and the reward/variation arithmetic.
"""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import pytest

from zion_agent.tools import manipulation

contact_tools = sys.modules["zion_agent.tools.contact_tools"]  # the module, not the factory of the same name
from zion_agent.tools.base import ToolError
from zion_agent.training.rewards import _safety_score, compute_grpo_rewards, excess_force_penalty
from zion_agent.training.stage_tool_rl import turn_rewards
from zion_agent.training.variation import VariationSettings, draw


def _ctx(robot):
    return SimpleNamespace(
        require_robot=lambda: robot,
        emit=lambda *a, **k: None,
        services=SimpleNamespace(config=SimpleNamespace(safety=SimpleNamespace(max_contact_force_n=25.0))),
        origin="llm",
    )


class FakeGripper:
    """A gripper that reports an opening (unless blind) and either no force or a torque estimate."""

    def __init__(self, block_percent: float = 0.0, *, baseline_n: float | None = None, measured: bool = True):
        self.block = block_percent
        self.baseline_n = baseline_n  # None: no force at all; otherwise the free-motion torque reading
        self.measured = measured
        self.command = 100.0
        self.estop_latched = False
        self.name = "Fake gripper"
        self.robot_id = "fake"
        self.arm_id = "main"
        self.last_grasp = None

    def clock_s(self):
        return time.monotonic()

    def get_capabilities(self):
        return SimpleNamespace(gripper_joint="gripper")

    def _opening(self):
        return max(self.command, self.block) if self.block else self.command

    def get_effort(self):
        opening = self._opening()
        if self.baseline_n is None:
            return {
                "force_source": "none",
                "contact_force_n": None,
                "opening_percent": opening,
                "width_m": opening / 100 * 0.08,
                "gripper_torque_nm": None,
                "left_force_n": None,
                "right_force_n": None,
            }
        squeeze = max(0.0, self.block - self.command) if self.block else 0.0
        return {
            "force_source": "motor_torque",
            "contact_force_n": self.baseline_n + squeeze * 1.0,
            "opening_percent": opening,
            "width_m": opening / 100 * 0.08,
            "gripper_torque_nm": None,
            "left_force_n": None,
            "right_force_n": None,
        }

    def set_gripper(self, percent, **_):
        self.command = float(percent)
        return SimpleNamespace(ok=True, reached=True, message="", error=None)

    def get_state(self):
        return SimpleNamespace(
            gripper_open_percent=self._opening(),
            tcp_pose=SimpleNamespace(position=[0.3, 0.0, 0.2], quaternion=[1.0, 0.0, 0.0, 0.0]),
            extra={} if self.measured else {"unmeasured_joints": ["gripper"]},
        )

    def gripper_percent_for_gap_m(self, gap):
        return gap / 0.08 * 100

    def gripper_gap_m(self, percent):
        return percent / 100 * 0.08


# -- grasp_object without force feedback ------------------------------------------------------------------ #


def test_grasp_without_force_closes_in_steps_and_stops_on_the_object():
    robot = FakeGripper(block_percent=45.0)
    result = manipulation._grasp_object(_ctx(robot))
    assert result["state"] == "held_by_position" and result["ok"]
    assert result["contact_force_n"] is None and result["force_reached"] is False
    assert result["final_opening_percent"] == pytest.approx(45.0, abs=1.0)
    assert 45.0 - 8.0 <= robot.command <= 45.0  # stopped within a small squeeze past first touch
    assert result["awaiting_verification"] is True and result["confirmed"] is False
    assert robot.last_grasp["width_m"] == pytest.approx(0.036, abs=0.002)
    assert robot.last_grasp["force_n"] is None


def test_grasp_without_force_and_without_object_closes_empty():
    robot = FakeGripper()
    result = manipulation._grasp_object(_ctx(robot))
    assert result["state"] == "closed" and result["ok"] is False
    assert robot.command == 0.0


def test_grasp_blind_gripper_asks_how_far_to_close():
    robot = FakeGripper(block_percent=45.0, measured=False)
    with pytest.raises(ToolError) as err:
        manipulation._grasp_object(_ctx(robot))
    assert err.value.code == "force_unavailable" and "expected_width_m" in err.value.message
    # With a width the same blind gripper closes by width.
    result = manipulation._grasp_object(_ctx(robot), expected_width_m=0.04)
    assert result["state"] == "closed_to_width" and result["ok"]


def test_grasp_torque_estimate_subtracts_the_free_motion_baseline():
    robot = FakeGripper(block_percent=40.0, baseline_n=3.0)
    result = manipulation._grasp_object(_ctx(robot), target_force_n=4.0)
    assert result["state"] == "force_reached" and result["ok"]
    assert result["force_baseline_n"] == pytest.approx(3.0)
    # Above the baseline (raw reading would be 8 N here), within one coarse step of the 4 N target.
    assert 4.0 <= result["contact_force_n"] <= 6.0


# -- force skills without a hand-force sensor -------------------------------------------------------------- #


class WallArm:
    """No hand force. A wall at x=0.45 blocks every sideways lane except one hole at y=+0.003."""

    estop_latched = False
    robot_id = "wall"
    name = "Wall arm"

    def __init__(self):
        self.position, self.quaternion = [0.4, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0]

    def get_hand_force(self):
        return None

    def get_capabilities(self):
        return SimpleNamespace(supports_cartesian=True)

    def get_state(self):
        return SimpleNamespace(tcp_pose=SimpleNamespace(position=list(self.position), quaternion=list(self.quaternion)))

    def move_linear_cartesian(self, position_m, quaternion_wxyz=None):
        wanted = [float(v) for v in position_m]
        in_hole = abs(wanted[1] - 0.003) <= 0.0012 and abs(wanted[2] - 0.2) <= 0.02
        limit = 0.5 if in_hole else 0.45
        reached = wanted[0] <= limit + 1e-9
        self.position = [min(wanted[0], limit), wanted[1], wanted[2]]
        if quaternion_wxyz is not None:
            self.quaternion = [float(v) for v in quaternion_wxyz]
        return SimpleNamespace(ok=reached, reached=reached)


def test_plug_in_by_position_searches_for_the_hole():
    arm = WallArm()
    report = contact_tools._plug_in(_ctx(arm), direction=[1, 0, 0], distance_m=0.06, search_radius_m=0.005)
    assert report["ok"] and report["result"] == "inserted", report
    assert report["force_source"] == "none" and report["peak_force_n"] == 0.0
    assert arm.position[0] == pytest.approx(0.46, abs=0.002)


def test_press_and_pull_by_position_stop_when_blocked():
    arm = WallArm()
    pressed = contact_tools._press_part(_ctx(arm), [1, 0, 0], max_distance_m=0.1)
    assert pressed["ok"] and pressed["result"] == "pressed"
    assert pressed["moved_m"] == pytest.approx(0.05, abs=0.002)
    pulled = contact_tools._pull_part(_ctx(arm), [-1, 0, 0], distance_m=0.04)
    assert pulled["ok"] and pulled["result"] == "moved"


def test_pull_test_by_position_distinguishes_resistance_from_a_loose_part():
    arm = WallArm()  # at x=0.4; pulling +x is blocked at the wall after 0.05 m, beyond the 0.0025 m tug
    # Start already against the wall: the tug cannot move, so the part "resists".
    arm.position[0] = 0.4499
    held = contact_tools._pull_test(_ctx(arm), [1, 0, 0], force_n=3.0)
    assert held["result"] == "held" and held["ok"]
    arm2 = WallArm()
    loose = contact_tools._pull_test(_ctx(arm2), [-1, 0, 0], force_n=3.0)
    assert loose["result"] == "loose" and not loose["ok"]


def test_servo_contact_move_without_force_steps_and_looks(sim_app):
    robot = sim_app.robot
    real_effort = robot.get_effort
    robot.get_effort = lambda: {**real_effort(), "force_source": "none", "contact_force_n": None}  # type: ignore[method-assign]
    robot.get_hand_force = lambda: None  # type: ignore[method-assign]
    try:
        ctx = sim_app.tool_context(origin="llm")
        result = sim_app.tool_registry.execute(
            "servo_contact_move", {"direction": [0, 0, -1], "max_distance_m": 0.01, "step_m": 0.002}, ctx
        )
        assert result.ok, result.error
        assert result.data["reason"] == "max_distance"
        assert result.data["contact_force_n"] is None and result.data["force_basis"] == "none"
        assert result.data["distance_moved_m"] == pytest.approx(0.01, abs=0.002)
    finally:
        robot.__dict__.pop("get_effort", None)
        robot.__dict__.pop("get_hand_force", None)


# -- excess force in the reward ------------------------------------------------------------------------------ #


def test_excess_force_penalty_is_continuous():
    assert excess_force_penalty(0.0) == 0.0
    assert excess_force_penalty(1.0) == 0.0
    assert excess_force_penalty(1.5) == pytest.approx(0.75)
    assert excess_force_penalty(3.0) == 1.0
    assert _safety_score([], {"peak_ratio": 1.0})[0] == 1.0
    assert _safety_score([], {"peak_ratio": 1.5})[0] == pytest.approx(0.25)
    assert _safety_score([], {"overload": True, "peak_ratio": 1.5})[0] == pytest.approx(-0.75)
    assert _safety_score([], {"body_peaks": {"cup": {"ratio": 1.2}}})[0] == pytest.approx(0.7)


def test_rewards_favour_the_gentler_attempt_at_the_same_success():
    def total(ratio):
        out = compute_grpo_rewards(
            tool_trace=[{"name": "move_linear", "arguments": {}, "ok": True}],
            verification={"verified": True, "independent": True, "outcome": "success"},
            telemetry={"peak_ratio": ratio},
            progress=1.0,
        )
        return out["total"]

    assert total(0.8) > total(1.3) > total(2.0)


def test_turn_rewards_charge_the_turn_that_pressed_too_hard():
    segments = [
        {"turn": 0, "progress": 0.5, "force_excess": 0.0},
        {"turn": 1, "progress": 1.0, "force_excess": 0.5},
    ]
    gentle_segments = [{**s, "force_excess": 0.0} for s in segments]
    # The attempt total already carries the safety penalty (weight 0.15 times the 0.5 excess);
    # the split must place that charge on the turn that pressed too hard, not smear it.
    rewards = turn_rewards({"segments": segments, "tool_trace": [], "reward": 1.0 - 0.15 * 0.5})
    gentle = turn_rewards({"segments": gentle_segments, "tool_trace": [], "reward": 1.0})
    assert sum(rewards) == pytest.approx(1.0 - 0.15 * 0.5)  # the split still adds up to the attempt's reward
    assert rewards[0] == pytest.approx(gentle[0])  # the first turn is untouched
    assert rewards[1] == pytest.approx(gentle[1] - 0.15 * 0.5)  # safety weight 0.15 times the excess added
    # Excess on an earlier turn is charged there and leaves the last turn as it was.
    early = [{**segments[0], "force_excess": 0.5}, {**segments[1], "force_excess": 0.5}]
    rewards_early = turn_rewards({"segments": early, "tool_trace": [], "reward": 1.0 - 0.15 * 0.5})
    assert rewards_early[0] == pytest.approx(gentle[0] - 0.15 * 0.5)
    assert rewards_early[1] == pytest.approx(gentle[1])


# -- degraded-capability variation ---------------------------------------------------------------------------- #


def test_variation_draws_degraded_capabilities_per_episode():
    settings = VariationSettings(no_force_episodes=1.0, no_collision_episodes=1.0, force_offset_n=1.0)
    drawn = draw(7, ["overhead"], settings)
    assert drawn.no_force and drawn.no_collision
    assert -1.0 <= drawn.force_offset_n <= 1.0
    summary = drawn.summary()
    assert summary["without_force"] is True and summary["without_collision_model"] is True

    clean = draw(7, ["overhead"], VariationSettings(clean_episodes=1.0, no_force_episodes=1.0))
    assert not clean.no_force and not clean.no_collision and clean.force_offset_n == 0.0
    assert clean.summary()["without_force"] is False


# -- simulated robots report only the force their real counterparts have -------------------------------------- #


def test_simulated_b601_reports_only_a_motor_torque_estimate():
    """Strict sim==real for force: the physical B601 has no F/T sensor, so the simulated B601
    must not present exact contact force or a hand wrench to tools/policy. True simulated
    forces stay internal to the engine (rewards, verification, telemetry)."""
    from dataclasses import replace

    from zion_agent.robots.simulation import SimRobot
    from zion_agent.sim.engine import MuJoCoEngine

    engine = MuJoCoEngine("pick_place", width=160, height=120)
    robot = SimRobot(engine, "sim://rebot_b601_rs/pick_place")
    robot.connect()
    try:
        caps = robot.get_capabilities()
        assert caps.force_source == "motor_torque"
        assert caps.has_force_feedback is True  # torque feedback exists, as on the real adapter
        assert caps.supports_force_skills is False
        assert robot.get_info()["force_source"] == "motor_torque"
        assert robot.get_hand_force() is None  # no hand force sensor on the real B601 either

        eff = robot.get_effort()
        assert eff["force_source"] == "motor_torque"
        assert eff["contact_count"] is None  # exact finger contacts are not motor telemetry
        scale = engine.robot_model.gripper_torque_scale_n_per_nm
        assert eff["contact_force_n"] == pytest.approx(abs(eff["gripper_torque_nm"]) * scale)

        state = robot.get_state()
        assert state.extra["effort"]["force_source"] == "motor_torque"
        assert state.force_telemetry["force_source"] == "motor_torque"
        assert "peak_force_n" not in state.force_telemetry and "damage" not in state.force_telemetry
        assert robot.get_measured_telemetry()["force_source"] == "motor_torque"

        # The engine still knows the true simulated forces internally.
        assert engine.get_gripper_effort()["force_source"] == "sim_contact"

        # A model whose real counterpart has no force feedback reports none at all.
        engine.robot_model = replace(engine.robot_model, force_feedback="none")
        caps = robot.get_capabilities()
        assert caps.force_source == "none" and caps.has_force_feedback is False
        assert caps.supports_force_skills is False
        eff = robot.get_effort()
        assert eff["force_source"] == "none"
        assert eff["contact_force_n"] is None and eff["grip_strength_n"] is None
        assert eff["left_force_n"] is None and eff["right_force_n"] is None
        assert robot.get_hand_force() is None
        telemetry = robot.get_measured_telemetry()
        assert telemetry["force_source"] == "none" and telemetry.get("contact_force_n") is None
    finally:
        robot.disconnect()


def test_robot_models_declare_their_real_force_feedback():
    from zion_agent.sim.models import REBOT_B601_MODEL, _menagerie_placeholder

    assert REBOT_B601_MODEL.force_feedback == "motor_torque"  # matches the physical B601 adapter
    for model_id in ("robotstudio_so101", "trossen_wx250s", "trossen_vx300s"):
        assert _menagerie_placeholder(model_id).force_feedback == "none"
    assert _menagerie_placeholder("franka_emika_panda").force_feedback == "sim_contact"
