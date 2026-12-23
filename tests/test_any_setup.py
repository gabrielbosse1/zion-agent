"""The tools on setups drawn at random: depth on, off or full of holes, cameras moved, unknown or badly measured."""

from __future__ import annotations

import json
import time
from dataclasses import replace

import numpy as np
import pytest

from zion_agent.cameras.depth_error import DepthError
from zion_agent.cameras.sim import CameraVariation
from zion_agent.rng import generator

HOLES = DepthError(seed=1, dropout=0.9999)
# What a simulation knows and no robot or camera reports.
NOT_MEASURABLE = {"slip", "active_slip", "damage", "limits", "body_limits", "object_contacts", "checked_body_count"}
# These run code, wait for a person or end the session for the tools after them.
NOT_AT_RANDOM = {"execute_python", "run_script", "emergency_stop", "wait_until"}


@pytest.fixture
def app(sim_app, monkeypatch):
    from helpers import GroundTruthSegmentationProvider

    provider = GroundTruthSegmentationProvider(sim_app.engine)
    sim_app.perception._provider = provider
    capture = sim_app.cameras.capture

    def look(camera, **arguments):  # the test segmenter has to look through the same camera
        provider.camera = sim_app.cameras.resolve(camera).split(":")[-1]
        return capture(camera, **arguments)

    monkeypatch.setattr(sim_app.cameras, "capture", look)
    return sim_app


def call(app, tool, **arguments):
    result = app.call_tool(tool, arguments, origin="llm")
    assert result.ok, (tool, result.error)
    return result.data


def keys(data):
    if isinstance(data, dict):
        return set(data) | {k for v in data.values() for k in keys(v)}
    return {k for v in data for k in keys(v)} if isinstance(data, (list, tuple)) else set()


def vary(app, seed):
    """Another set of cameras for every seed. Returns the variation of ``overhead`` and its depth error."""
    rng = generator(seed, "any_setup")
    for camera in ("overhead", "wrist"):
        variation = CameraVariation(
            depth=bool(rng.random() < 0.5),
            place_known=bool(rng.random() < 0.75),
            shift_m=tuple(rng.uniform(-0.04, 0.04, 3)),
            turn_deg=tuple(rng.uniform(-3, 3, 3)),
            place_error_m=float(rng.choice([0.0, 0.01])),
            seed=seed,
        )
        source = app.cameras.get_source(camera)
        source.set_variation(variation)
        source.set_depth_error(HOLES if rng.random() < 0.3 else None)
        if camera == "overhead":
            chosen = variation, source.depth_error
    return chosen


def random_value(schema, key, rng, app):
    if "enum" in schema:
        return schema["enum"][rng.integers(len(schema["enum"]))]
    if "camera" in key and schema.get("type") == "string":
        return ["overhead", "wrist"][rng.integers(2)]
    if "prompt" in key:
        return "red cube"
    if "timeout" in key:
        return 5.0
    if key in ("seconds", "duration_s", "poll_s"):
        return 0.1
    kind = schema.get("type", "string")
    kind = kind[0] if isinstance(kind, list) else kind
    if kind in ("number", "integer"):
        value = rng.uniform(schema.get("minimum", -0.3), schema.get("maximum", 0.4))
        return int(round(value)) if kind == "integer" else round(float(value), 4)
    if kind == "boolean":
        return bool(rng.random() < 0.5)
    if kind == "array":
        return [random_value(schema.get("items", {}), key, rng, app) for _ in range(schema.get("minItems", 1))]
    if kind == "object":
        return {joint: float(rng.uniform(0, 20)) for joint in list(app.robot.get_joint_limits())[:3]}
    return {"joint": "gripper_open_percent", "name": "get_image", "category": "control"}.get(key, "x")


@pytest.mark.parametrize("seed", range(8))
def test_positions_are_right_or_said_to_be_unknown(app, seed):
    varied, holes = vary(app, seed)
    metres = varied.place_known
    measured = varied.depth and metres and holes is None

    listed = {c["alias"]: c for c in call(app, "get_camera_list")["cameras"]}["overhead"]
    assert listed["positions"] == ("none" if not metres else "measured" if varied.depth else "estimated")
    assert app.call_tool("get_depth_map", {"camera": "overhead"}, origin="llm").ok is varied.depth

    found = call(app, "localize_object", camera="overhead", prompts=["red cube"], include_masks=False)
    (cube,) = found["instances"]
    spatial = cube.get("spatial") or {}
    if not metres:
        assert "centroid_world_m" not in spatial and not cube.get("grasp_suggestion")
        assert app.call_tool("plan_regrasp", {"object_prompt": "red cube", "camera": "overhead"}, origin="llm").data[
            "reason"
        ] == ("position_unknown")
        return
    truth = app.engine.data.body("red_cube").xpos  # read by the test only
    off = np.abs(np.subtract(spatial["centroid_world_m"], truth))
    assert bool(spatial.get("estimated")) is not measured
    allowed = np.full(3, 0.025) if measured else np.array(spatial["position_error_m"])
    assert (off <= allowed + varied.place_error_m).all(), (off, allowed)

    u, v = cube["centroid_px"]
    probe = call(app, "probe_geometry", camera="overhead", u=u, v=v, surface_z_m=float(truth[2]) + 0.02)
    assert probe["valid"] and bool(probe.get("estimated")) is not measured
    assert np.linalg.norm(np.subtract(probe["pixel_world_m"], truth)[:2]) < 0.02 + varied.place_error_m


@pytest.mark.parametrize("seed", range(3))
def test_no_tool_breaks_or_tells_what_a_robot_cannot_measure(app, seed):
    vary(app, seed)
    rng = generator(seed, "arguments")
    for tool in app.tool_registry.list():
        if tool.name in NOT_AT_RANDOM:
            continue
        schema = tool.input_schema
        given = {
            key: random_value(part, key, rng, app)
            for key, part in schema.get("properties", {}).items()
            if key in schema.get("required", []) or (key != "robot" and rng.random() < 0.15)
        }
        result = app.call_tool(tool.name, given, origin="llm")
        assert result.ok or result.error["code"] != "internal_error", (tool.name, given, result.error)
        json.dumps(result.to_dict(), allow_nan=False)
        assert not NOT_MEASURABLE & keys(result.data), (tool.name, NOT_MEASURABLE & keys(result.data))


def test_a_variation_replaces_the_last_one_and_none_restores_the_camera(app):
    source = app.cameras.get_source("wrist")
    before, picture, home = source.info(), source.capture().rgb, app.engine.model.cam_pos.copy()
    varied = CameraVariation(shift_m=(0.03, 0.0, 0.01), turn_deg=(0.0, 4.0, 0.0), place_error_m=0.02, seed=5)
    source.set_variation(varied)
    once = source.info()
    for _ in range(5):
        source.set_variation(varied)
    assert source.info()["camera_pose"]["position_m"] == pytest.approx(once["camera_pose"]["position_m"])
    source.set_variation(replace(varied, place_error_m=0.0))
    true = source.info()["camera_pose"]["position_m"]
    assert np.linalg.norm(np.subtract(once["camera_pose"]["position_m"], true)) == pytest.approx(0.02)
    assert np.linalg.norm(np.subtract(true, before["camera_pose"]["position_m"])) == pytest.approx(np.hypot(0.03, 0.01))
    source.set_variation(None)
    assert source.info()["camera_pose"]["position_m"] == pytest.approx(before["camera_pose"]["position_m"])
    assert (app.engine.model.cam_pos == home).all() and (source.capture().rgb == picture).all()


@pytest.mark.parametrize("holes", [False, True])
def test_a_held_object_is_checked_with_depth_and_where_depth_has_holes(app, holes):
    source = app.cameras.get_source("overhead")
    (cube,) = call(app, "localize_object", prompts=["red cube"])["instances"]
    x, y, z = cube["grasp_suggestion"]["grasp_point_world_m"]
    call(app, "open_gripper")
    for height in (z + 0.10, z):
        call(app, "move_to_pose", x=x, y=y, z=height, approach_pitch_deg=135, approach_yaw_deg=0)
    assert call(app, "grasp_object")["force_reached"]
    source.set_depth_error(HOLES if holes else None)
    checked = call(app, "verify_grasp", object_prompt="red cube", lift_m=0.07)
    assert checked["visual"]["method"] == ("two_pictures_without_depth" if holes else "depth")
    assert checked["confirmed"] and checked["visual"]["visual_ok"], checked


def test_a_setup_without_an_overhead_camera(app):
    app.cameras.set_override("overhead", enabled=False)
    app.cameras.set_override("wrist", alias="front")
    assert call(app, "get_image")["camera_name"] == "front"
    app.cameras.set_override("front", enabled=False)
    assert app.call_tool("get_image", {}, origin="llm").error["code"] == "unknown_camera"


def test_a_robot_without_a_gripper_is_told_so(app, monkeypatch):
    caps = replace(app.robot.get_capabilities(), gripper_joint=None)
    monkeypatch.setattr(app.robot, "get_capabilities", lambda: caps)
    for tool in ("grasp_object", "verify_grasp"):
        refused = app.call_tool(tool, {}, origin="llm")
        assert refused.error["code"] == "unsupported" and "no gripper" in refused.error["message"]


def test_a_picture_larger_than_the_camera_can_give(app):
    image = call(app, "get_image", camera="overhead", width=1280, height=960)
    assert (image["width"], image["height"]) == (640, 480)
    assert image["intrinsics"]["width"] == 640


def test_a_pixel_outside_the_picture_is_refused(app):
    refused = app.call_tool("probe_geometry", {"camera": "overhead", "u": 4000, "v": 10}, origin="llm")
    assert refused.error["code"] == "invalid_arguments"


def test_a_busy_computer_does_not_time_out_a_motion(app, monkeypatch):
    step = app.engine._step_locked

    def slow(steps=1):
        time.sleep(0.0005)
        step(steps)

    monkeypatch.setattr(app.engine, "_step_locked", slow)
    assert call(app, "move_joint", joint="shoulder_pan", position=10.0, duration_s=0.6, timeout_s=0.5)["reached"]
    # Waiting lets simulated time pass, as it does on a real robot.
    before = app.engine.data.time
    call(app, "wait", seconds=0.3)
    assert app.engine.data.time == pytest.approx(before + 0.3, abs=0.01)
