"""Force skills: the fast loop on a small stand-in, and the tools on the simulated arm."""

from __future__ import annotations

import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from zion_agent.config import AppConfig
from zion_agent.mathutil import approach_quat
from zion_agent.robots.contact_skills import (
    CONTACT_SKILLS,
    Insert,
    Press,
    Pull,
    PullTest,
    Reading,
    Search,
    plug_in,
    run_skill,
)

LIMITS = {"max_force_n": 15.0, "max_travel_m": 0.03, "time_limit_s": 30.0}
DOWN = [0.0, 0.0, -1.0]


class SpringArm:
    """A point on a spring above a flat surface at z = 0 with one round hole."""

    tick_s = 0.01
    stiffness = 2000.0  # N/m, about what the simulated arm shows

    def __init__(self, hole=(0.0, 0.0), radius=0.0005, bottom=-0.01, start_z=0.002, stop_at=None):
        self.hole, self.radius, self.bottom = np.asarray(hole), radius, bottom
        self.position = np.array([0.0, 0.0, start_z])
        self.quaternion = np.array([1.0, 0.0, 0.0, 0.0])
        self.force, self.weight = np.zeros(3), np.zeros(3)
        self.ticks, self.stop_at, self.relaxed = 0, stop_at, False

    def read(self):
        return Reading(self.position.copy(), self.quaternion.copy(), self.force + self.weight, np.zeros(3), 0.02)

    def command(self, position, quaternion):
        self.ticks += 1
        self.quaternion = np.asarray(quaternion)
        inside = np.linalg.norm(position[:2] - self.hole) <= self.radius
        floor = self.bottom if inside else 0.0
        self.position = np.array([position[0], position[1], max(floor, position[2])])
        self.force = np.array([0.0, 0.0, self.stiffness * (self.position[2] - position[2])])
        return True

    def interrupted(self):
        return "estop" if self.stop_at is not None and self.ticks >= self.stop_at else None

    def relax(self):
        self.relaxed = True


def test_press_reaches_its_force_and_ignores_the_weight_of_the_held_part():
    arm = SpringArm()
    arm.weight = np.array([0.0, 0.0, -4.0])
    report = run_skill(arm, Press(DOWN, force_n=5.0, hold_s=0.2, **LIMITS), bias=arm.weight)
    assert report["result"] == "pressed" and arm.relaxed
    assert report["push_n"] == pytest.approx(5.0, abs=0.6)
    assert report["peak_force_n"] < 6.0


def test_press_in_free_air_reports_no_contact():
    report = run_skill(SpringArm(start_z=0.2), Press(DOWN, force_n=5.0, hold_s=0.2, **LIMITS))
    assert not report["ok"] and report["result"] == "no_contact"


def test_an_interrupted_skill_stops_pushing():
    arm = SpringArm(stop_at=20)
    report = run_skill(arm, Press(DOWN, force_n=5.0, hold_s=0.2, **LIMITS))
    assert report["result"] == "estop" and arm.ticks == 20 and arm.relaxed


def test_the_force_limit_ends_a_skill():
    limits = {**LIMITS, "max_force_n": 3.0}
    report = run_skill(SpringArm(), Press(DOWN, force_n=8.0, hold_s=0.2, **limits))
    assert report["result"] == "force_limit" and report["peak_force_n"] < 4.0


def test_straight_insertion_jams_beside_the_hole_and_the_search_finds_it():
    hole = (0.002, -0.0015)
    blocked = run_skill(SpringArm(hole), Insert(DOWN, depth_m=0.01, push_n=3.0, wiggle=False, **LIMITS))
    assert blocked["result"] == "jammed"
    arm = SpringArm(hole)
    arm.position[2] = 0.0
    search = Search(DOWN, press_n=2.0, radius_m=0.005, step_m=0.0008, drop_m=0.0012, **LIMITS)
    assert run_skill(arm, search)["result"] == "found"
    report = plug_in(SpringArm(hole), DOWN, distance_m=0.011, press_n=2.0, push_n=4.0, radius_m=0.005, **LIMITS)
    assert report["ok"], report
    assert report["steps"][:2] == ["insert:jammed", "search:found"]


def test_plug_in_gives_up_when_there_is_no_hole():
    arm = SpringArm(hole=(1.0, 1.0))
    report = plug_in(arm, DOWN, distance_m=0.011, press_n=2.0, push_n=4.0, radius_m=0.002, **LIMITS)
    assert not report["ok"] and report["result"] == "not_found"


def test_pull_test_tells_a_held_part_from_a_loose_one():
    limits = {**LIMITS, "max_travel_m": 0.002}
    away = (1.0, 1.0)  # without a hole below, pulling "down" on the surface is a part that holds
    assert run_skill(SpringArm(away, start_z=0.0), PullTest(DOWN, pull_n=3.0, **limits))["result"] == "held"
    assert run_skill(SpringArm(start_z=0.05), PullTest(DOWN, pull_n=3.0, **limits))["result"] == "loose"
    assert (
        run_skill(SpringArm(away, start_z=0.0), Pull(DOWN, distance_m=0.01, pull_n=3.0, **LIMITS))["result"] == "stuck"
    )


# --------------------------------------------------------------------------- #
# Tools on the simulated arm
# --------------------------------------------------------------------------- #


def _call(app, name, **args):
    result = app.tool_registry.execute(name, args, app.tool_context(origin="llm"))
    assert result.ok, (name, result.error)
    return result.data


def _hold_cube(app, force_n=4.0):
    """Lift the red cube 8 cm above the table and return its first position."""
    cube = app.engine.data.body("red_cube").xpos.copy()
    _call(app, "open_gripper")
    for height in (0.12, 0.0):
        x, y, z = (float(v) for v in cube)
        _call(app, "move_to_pose", x=x, y=y, z=z + height, approach_pitch_deg=135, approach_yaw_deg=0)
    assert _call(app, "grasp_object", target_force_n=force_n)["state"] == "force_reached"
    _call(app, "move_relative", dx=0, dy=0, dz=0.08)
    assert app.engine.data.body("red_cube").xpos[2] > cube[2] + 0.06
    return cube


def test_the_squeeze_on_a_held_object_is_not_contact(sim_app):
    cube = _hold_cube(sim_app)
    free = _call(sim_app, "servo_contact_move", direction=DOWN, max_distance_m=0.02, target_force_n=2.0)
    assert free["reason"] == "max_distance" and not free["contact_reached"]
    assert free["contact_force_n"] < 0.5 < free["grip_force_n"]
    # press_part works by position on this arm (no hand force): a press in free air goes the
    # whole distance instead of reporting "no_contact".
    assert _call(sim_app, "press_part", direction=DOWN, max_distance_m=0.01)["result"] == "moved"
    # The same cube does meet the table: the press is stopped by it near the full distance.
    down = _call(sim_app, "press_part", direction=DOWN, force_n=5.0, max_distance_m=0.08)
    assert down["ok"] and down["result"] == "pressed"
    assert sim_app.engine.data.body("red_cube").xpos[2] == pytest.approx(cube[2], abs=0.004)


def test_turn_slide_and_pull_follow_the_request(sim_app):
    _hold_cube(sim_app)
    turned = _call(sim_app, "turn_part", axis=[0, 0, 1], angle_deg=-20)
    assert turned["ok"] and turned["turned_deg"] == pytest.approx(-20, abs=2.0)
    lifted = _call(sim_app, "pull_part", direction=[0, 0, 1], distance_m=0.03)
    assert lifted["ok"] and lifted["moved_m"] == pytest.approx(0.03, abs=0.003)
    before = sim_app.robot.get_state().tcp_pose.position
    _call(sim_app, "press_part", direction=DOWN, force_n=3.0, max_distance_m=0.1)
    slid = _call(sim_app, "slide_contact", move=[0.03, 0.0, 0.0], normal=DOWN)
    assert slid["ok"], slid
    assert slid["tcp_position_m"][0] - before[0] == pytest.approx(0.03, abs=0.006)


def test_the_tools_refuse_what_cannot_work(sim_app):
    ctx = sim_app.tool_context(origin="llm")

    def code(name, **args):
        result = sim_app.tool_registry.execute(name, args, ctx)
        assert not result.ok, result.data
        return result.error["code"]

    assert code("plug_in", direction=DOWN, distance_m=0.01) == "nothing_held"
    assert code("press_part", direction=[0, 0, 0]) == "invalid_arguments"
    assert code("press_part", direction=DOWN, force_n=50.0) == "force_too_high"
    assert code("slide_contact", move=[0, 0, -0.05], normal=DOWN) == "invalid_arguments"
    _hold_cube(sim_app)
    # The simulated B601 feels no hand force and its motor-torque estimate cannot judge the
    # grip, so plug_in is not refused for a weak grip: it inserts by position instead.
    plugged = _call(sim_app, "plug_in", direction=DOWN, distance_m=0.01, push_n=20.0, search_radius_m=0.001)
    assert plugged["ok"] and plugged["result"] == "inserted" and plugged["force_source"] == "none"


def test_a_robot_without_the_signal_says_so():
    from zion_agent.robots.base import RobotError, RobotInterface

    robot = SimpleNamespace(name="Arm without force")
    assert RobotInterface.get_hand_force(robot) is None
    with pytest.raises(RobotError) as caught:
        RobotInterface.run_contact_skill(robot, lambda arm, bias: {}, timeout_s=1.0, max_joint_speed_deg_s=10.0)
    assert caught.value.code == "force_unavailable"


class YieldingArm:
    """Feels nothing, and stops at a wall at x = 0.45."""

    yields, estop_latched, robot_id, name = True, False, "yielding", "Yielding arm"

    def __init__(self):
        self.position, self.quaternion = np.array([0.4, 0.0, 0.2]), np.array([1.0, 0.0, 0.0, 0.0])

    def get_hand_force(self):
        return None

    def get_state(self):
        return SimpleNamespace(tcp_pose=SimpleNamespace(position=self.position, quaternion=self.quaternion))

    def move_linear_cartesian(self, position_m, quaternion_wxyz=None):
        wanted = np.asarray(position_m)
        self.position = np.array([min(0.45, wanted[0]), *wanted[1:]])
        if quaternion_wxyz is not None:
            self.quaternion = np.asarray(quaternion_wxyz)
        return SimpleNamespace(ok=bool(wanted[0] <= 0.45))


def test_an_arm_that_yields_works_by_position():

    contact_tools = sys.modules["zion_agent.tools.contact_tools"]

    arm = YieldingArm()
    ctx = SimpleNamespace(require_robot=lambda: arm, emit=lambda *_: None)
    pressed = contact_tools._press_part(ctx, [1, 0, 0], max_distance_m=0.1)
    assert pressed["ok"] and pressed["result"] == "pressed" and abs(pressed["moved_m"] - 0.05) < 1e-6
    assert contact_tools._insert_part(ctx, [1, 0, 0], 0.02)["result"] == "jammed"
    pulled = contact_tools._pull_part(ctx, [-1, 0, 0], 0.1)
    assert pulled["ok"] and pulled["force_source"] == "none" and abs(arm.position[0] - 0.35) < 1e-6
    centre = [0.35, 0.1, 0.2]
    turned = contact_tools._turn_part(ctx, [0, 0, 1], 90.0, point=centre)
    assert turned["result"] == "turned" and turned["turned_deg"] == 90.0
    np.testing.assert_allclose(arm.position, [0.45, 0.1, 0.2], atol=1e-6)
    np.testing.assert_allclose(arm.quaternion, [np.sqrt(0.5), 0, 0, np.sqrt(0.5)], atol=1e-6)


def test_every_skill_is_a_tool_and_counts_as_a_motion():
    from zion_agent.tools import ToolRegistry, register_builtin_tools
    from zion_agent.training.dataset_v2 import MOTION_TOOLS
    from zion_agent.training.sft_formatting import RESULT_FIELDS

    names = set(register_builtin_tools(ToolRegistry()).names())
    assert set(CONTACT_SKILLS) <= names & MOTION_TOOLS & set(RESULT_FIELDS)


# --------------------------------------------------------------------------- #
# A square peg in a square hole with 0.5 mm of play on each side
# --------------------------------------------------------------------------- #

HOLE = np.array([0.32, 0.11, 0.135])  # centre of the opening, top of the socket
PEG_HALF = 0.016
DEPTH = 0.014


def _peg_engine():
    from zion_agent.sim.engine import MuJoCoEngine

    wall, half, high = 0.012, 0.0055, (HOLE[2] - 0.1) / 2
    sides = [
        (half + wall, 0.0, wall, half + 2 * wall),
        (-half - wall, 0.0, wall, half + 2 * wall),
        (0.0, half + wall, half, wall),
        (0.0, -half - wall, half, wall),
    ]
    boxes = "".join(
        f'<geom type="box" pos="{x} {y} 0" size="{sx} {sy} {high}" friction="0.4 0.005 0.0001"/>'
        for x, y, sx, sy in sides
    )
    bodies = (
        f'<body name="socket" pos="{HOLE[0]} {HOLE[1]} {0.1 + high}">{boxes}</body>'
        f'<body name="peg" pos="{HOLE[0]} {HOLE[1] + 0.2} 0.2"><freejoint/>'
        f'<geom type="box" size="0.005 0.005 {PEG_HALF}" mass="0.03" friction="0.8 0.005 0.0001" condim="4"/></body>'
        '<body name="jig" mocap="true" pos="0.32 0.3 0.3"/>'
    )
    jig = '<equality><weld name="jig" body1="jig" body2="peg" relpose="0 0 0 1 0 0 0" solref="0.004 1"/></equality>'

    class PegEngine(MuJoCoEngine):
        def _compose_xml_single(self):
            xml = super()._compose_xml_single()
            world, end = xml.rindex("</worldbody>"), xml.rindex("</mujoco>")
            return xml[:world] + bodies + xml[world:end] + jig + xml[end:]

    return PegEngine("pick_place")


def _peg_depth(engine) -> float:
    return float(HOLE[2] - (engine.data.body("peg").xpos[2] - PEG_HALF))


def _hold_peg(offset):
    """Return an engine and robot whose gripper holds the peg 12 mm above the hole, off by ``offset``."""
    from zion_agent.robots.simulation import SimRobot

    engine = _peg_engine()
    robot = SimRobot(engine, "peg")
    robot.connect()
    robot.reset_simulation()
    robot.set_gripper(60)
    centre = HOLE + [offset[0], offset[1], 0.012 + PEG_HALF]
    robot.move_cartesian(list(centre + [0, 0, 0.004]), list(approach_quat(135, 0, 0)), duration_s=1.5)
    robot.set_gripper(20)
    weld = engine.model.equality("jig").id
    engine.data.mocap_pos[0] = centre
    engine.data.eq_active[weld] = 1  # a fixture holds the peg upright until the fingers have it
    engine.set_body_pose("peg", list(centre), [1, 0, 0, 0])
    robot.set_gripper(0, duration_s=1.0)
    engine.settle(0.3)
    engine.data.eq_active[weld] = 0
    engine.settle(0.3)
    return engine, robot


def test_plug_in_finds_a_hole_that_a_straight_move_misses():
    from zion_agent.tools import Services, ToolContext, ToolRegistry, register_builtin_tools

    offset = (0.0015, -0.001)
    engine, robot = _hold_peg(offset)
    pose = engine.get_tcp_pose()
    engine.move_linear(np.asarray(pose["position"]) - [0, 0, 0.012 + DEPTH], None, duration_s=2.0)
    assert _peg_depth(engine) < 0.004

    engine, robot = _hold_peg(offset)
    # The hand-force search is for models whose real counterpart has a force sensor. The
    # simulated B601 reports only a motor-torque estimate, so declare sim_contact here.
    from dataclasses import replace

    engine.robot_model = replace(engine.robot_model, force_feedback="sim_contact")
    context = ToolContext(Services(config=AppConfig(), robot_provider=lambda *a, **k: robot), origin="llm")
    registry = register_builtin_tools(ToolRegistry())
    result = registry.execute("plug_in", {"direction": DOWN, "distance_m": 0.012 + DEPTH}, context)
    assert result.ok and result.data["ok"], (result.error, result.data)
    assert _peg_depth(engine) > DEPTH - 0.003
    assert result.data["peak_force_n"] < 15.0


def test_plug_in_by_position_inserts_a_peg_that_is_aligned():
    from zion_agent.tools import Services, ToolContext, ToolRegistry, register_builtin_tools

    engine, robot = _hold_peg((0.0, 0.0))
    context = ToolContext(Services(config=AppConfig(), robot_provider=lambda *a, **k: robot), origin="llm")
    registry = register_builtin_tools(ToolRegistry())
    result = registry.execute("plug_in", {"direction": DOWN, "distance_m": 0.012 + DEPTH}, context)
    assert result.ok and result.data["ok"], (result.error, result.data)
    assert result.data["force_source"] == "none"  # the simulated B601 has no hand force
    # By position there is no seating force: the peg slips a few mm in the fingers, so it
    # sits shallower than the commanded depth (but clearly in the hole).
    assert _peg_depth(engine) > 0.008


def test_an_emergency_stop_ends_a_skill(sim_app):
    timer = threading.Timer(0.05, sim_app.robot.emergency_stop)

    def slow(arm, bias):
        timer.start()
        return run_skill(arm, Pull([0, 0, 1], distance_m=0.1, pull_n=5.0, **{**LIMITS, "max_travel_m": 0.2}))

    report = sim_app.robot.run_contact_skill(slow, timeout_s=20.0, max_joint_speed_deg_s=30.0)
    assert not report["ok"] and report["result"] in ("estop", "stopped")
