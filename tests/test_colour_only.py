"""Positions from cameras without depth: geometry with a drawn box, and the tools in the simulation."""

from __future__ import annotations

import numpy as np
import pytest

from zion_agent.cameras.base import CameraError
from zion_agent.cameras.placement import fit_to_size, place_camera
from zion_agent.perception.base import SegmentationInstance, rle_encode
from zion_agent.perception.colour_only import combine_views, estimate_on_surface, moved_with_gripper, pixel_on_surface
from zion_agent.perception.spatial import world_to_camera_pixel

W, H, TABLE = 640, 480, 0.10
LENS = {"width": W, "height": H, "fx": 600.0, "fy": 600.0, "cx": W / 2, "cy": H / 2}
OBJECT = (0.40, 0.05)


def view(eye, target=(0.40, 0.0, TABLE), error=0.0):
    """A camera at ``eye``. OpenGL cameras look along their -Z, so build the axes directly."""
    from zion_agent.mathutil import mat_to_quat

    back = np.subtract(eye, target) / np.linalg.norm(np.subtract(eye, target))
    right = np.cross([0.0, 1.0, 0.001] if abs(back[2]) > 0.99 else [0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(back, right), back], axis=1)
    pose = {"position_m": list(eye), "quaternion_wxyz": [float(v) for v in mat_to_quat(rotation)]}
    return {"intrinsics": LENS, "camera_pose": pose, "error_m": error}


ABOVE, SIDE = view((0.40, 0.0, 0.90)), view((0.85, -0.45, 0.50))


def pixel(point, cam):
    p = world_to_camera_pixel(point, cam["intrinsics"], cam["camera_pose"])
    return [p["u"], p["v"]]


def seen_box(cam, size, centre=OBJECT, label="box", base=TABLE):
    """The outline of an upright box, normally one that stands on the table."""
    import cv2

    corners = [
        pixel((centre[0] + sx * size[0] / 2, centre[1] + sy * size[1] / 2, base + z), cam)
        for sx in (-1, 1)
        for sy in (-1, 1)
        for z in (0, size[2])
    ]
    canvas = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(canvas, cv2.convexHull(np.round(corners).astype(np.int32)), 1)
    ys, xs = np.nonzero(canvas)
    return SegmentationInstance(
        id=0,
        label=label,
        score=0.9,
        bbox_xyxy=[float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())],
        area_px=len(xs),
        centroid_px=[float(xs.mean()), float(ys.mean())],
        mask_rle=rle_encode(canvas.astype(bool)),
    )


@pytest.mark.parametrize("cam", [ABOVE, SIDE], ids=["above", "side"])
@pytest.mark.parametrize("size", [(0.04, 0.06, 0.04), (0.05, 0.05, 0.005), (0.03, 0.08, 0.06)])
def test_the_stated_error_covers_the_real_one(cam, size):
    box = seen_box(cam, size)
    estimate_on_surface([box], cam, TABLE, 0.106)
    spatial = box.spatial
    assert spatial["estimated"] and spatial["method"] == "one_view_on_surface" and not spatial["height_known"]
    off = np.abs(np.subtract(spatial["centroid_world_m"], (*OBJECT, TABLE + size[2] / 2)))
    assert (off <= np.array(spatial["position_error_m"]) + 1e-3).all(), (off, spatial["position_error_m"])
    grasp = box.pose["grasp_suggestion"]
    assert 0.106 <= grasp["grasp_point_world_m"][2] <= TABLE + 0.021
    assert abs(grasp["expected_width_m"] - size[0]) <= spatial["width_error_m"] + 2e-3


def test_a_second_camera_measures_the_height():
    size = (0.04, 0.05, 0.08)
    a, b = seen_box(ABOVE, size), seen_box(SIDE, size)
    for one, cam in ((a, ABOVE), (b, SIDE)):
        estimate_on_surface([one], cam, TABLE, 0.106)
    first, second = [a.to_dict()], [b.to_dict()]
    assert combine_views(first, second, ABOVE, SIDE, TABLE, 0.106) == 1
    spatial = first[0]["spatial"]
    assert spatial["method"] == "two_views" and spatial["height_known"]
    off = np.abs(np.subtract(spatial["centroid_world_m"], (*OBJECT, TABLE + 0.04)))
    assert (off <= np.array(spatial["position_error_m"])).all() and max(spatial["position_error_m"]) < 0.02
    assert first[0]["grasp_suggestion"]["grasp_point_world_m"][2] == pytest.approx(TABLE + 0.058, abs=0.012)

    # Two objects that could both be it, the same direction, or another place: keep the first estimate.
    for others, cam in (
        ([*second, *second], SIDE),
        (first, ABOVE),
        ([seen_box(SIDE, size, (0.5, -0.1)).to_dict()], SIDE),
    ):
        again = [a.to_dict()]
        assert combine_views(again, others, ABOVE, cam, TABLE, 0.106) == 0
        assert again[0]["spatial"]["method"] == "one_view_on_surface"


def test_a_second_camera_corrects_an_object_that_is_far_above_the_surface():
    size, raised = (0.08, 0.08, 0.03), 0.2
    pair = []
    for cam in (SIDE, ABOVE):
        box = seen_box(cam, size, base=TABLE + raised)
        estimate_on_surface([box], cam, TABLE, 0.106)
        pair.append(box.to_dict())
    assert combine_views(pair[:1], pair[1:], SIDE, ABOVE, TABLE, 0.106) == 1
    spatial = pair[0]["spatial"]
    off = np.abs(np.subtract(spatial["centroid_world_m"], (*OBJECT, TABLE + raised + 0.015)))
    assert max(spatial["position_error_m"]) > 0.02 and (off <= np.array(spatial["position_error_m"]) + 1e-3).all()


def test_a_pixel_on_the_table_has_a_position_and_the_sky_has_none():
    found = pixel_on_surface(SIDE, *pixel((0.3, 0.1, TABLE), SIDE), TABLE)
    assert found["pixel_world_m"] == pytest.approx([0.3, 0.1, TABLE], abs=1e-3)
    flat = view((0.0, -1.0, 0.2), target=(0.0, 0.0, 0.2))
    assert not pixel_on_surface(flat, W / 2, 10, TABLE)["valid"]


def test_a_lift_is_judged_from_two_pictures():
    low, high = [*OBJECT, 0.12], [*OBJECT, 0.16]
    args = (SIDE, SIDE, low, high)
    assert moved_with_gripper(pixel(low, SIDE), pixel(high, SIDE), *args)["followed"] == pytest.approx(1, abs=0.05)
    assert moved_with_gripper(pixel(low, SIDE), pixel(low, SIDE), *args)["followed"] == pytest.approx(0, abs=0.05)
    # Straight from above a lift is hardly visible.
    straight = view((*OBJECT, 0.90), target=(*OBJECT, 0.0))
    at = pixel(low, straight)
    assert moved_with_gripper(at, at, straight, straight, low, high)["followed"] is None


def marks(cam, count=9, noise=0.0, flat=False):
    rng = np.random.default_rng(3)
    points = rng.uniform((0.25, -0.2, 0.12), (0.55, 0.2, 0.12 if flat else 0.30), (count, 3))
    return [{"pixel": list(np.add(pixel(p, cam), rng.normal(0, noise, 2))), "position_m": list(p)} for p in points]


def test_a_camera_is_placed_from_marked_fingertips():
    result = place_camera(marks(SIDE, noise=1.0), W, H)
    assert result["camera_pose"]["position_m"] == pytest.approx(SIDE["camera_pose"]["position_m"], abs=0.05)
    assert result["intrinsics"]["fx"] == pytest.approx(600, rel=0.08) and 0.0003 < result["error_m"] < 0.01
    # New points are found within a few times the stated error.
    placed = {**result}
    found = pixel_on_surface(placed, *pixel((0.4, 0.1, TABLE), SIDE), TABLE)
    assert np.linalg.norm(np.subtract(found["pixel_world_m"], (0.4, 0.1, TABLE))) < 0.01
    known = place_camera(marks(SIDE, noise=1.0), W, H, intrinsics=LENS)
    assert known["intrinsics"]["fx"] == 600


def test_marks_that_cannot_work_are_refused():
    for points, reason in (
        (marks(SIDE, count=4), "at least"),
        (marks(SIDE, flat=True), "one height"),
        (marks(SIDE)[:-1] + [{"pixel": [600, 20], "position_m": [0.3, -0.1, 0.12]}], "do not agree"),
    ):
        with pytest.raises(CameraError, match=reason) as error:
            place_camera(points, W, H)
        assert error.value.code == "placement_failed"


def test_a_place_follows_the_picture_size_but_not_a_turned_picture():
    placement = {"intrinsics": LENS}
    assert fit_to_size(placement, 320, 240)["fx"] == 300
    assert fit_to_size(placement, 240, 320) is None


# -- the tools, in the simulation with depth switched off --------------------------------------------- #


@pytest.fixture
def colour_app(sim_app):
    from helpers import GroundTruthSegmentationProvider

    provider = GroundTruthSegmentationProvider(sim_app.engine, "overhead_rgb")
    sim_app.perception._provider = provider
    for camera in sim_app.cameras.list_cameras():
        sim_app.cameras.set_override(camera["camera_id"], depth=False, width=640, height=480)
    return sim_app


def call(app, tool, **arguments):
    result = app.call_tool(tool, arguments, origin="llm")
    assert result.ok and result.data.get("ok", True) is not False, (tool, result.error or result.data)
    return result.data


def test_an_object_is_found_held_and_checked_without_depth(colour_app):
    app = colour_app
    found = call(app, "localize_object", prompts=["red cube"], include_masks=False)
    (cube,) = found["instances"]
    truth = app.engine.data.body("red_cube").xpos.copy()  # read by the test only
    assert "estimates" in found["spatial_note"] and cube["spatial"]["estimated"]
    off = np.abs(np.subtract(cube["spatial"]["centroid_world_m"], truth))
    assert (off <= cube["spatial"]["position_error_m"]).all() and off[:2].max() < 0.01

    x, y, z = cube["grasp_suggestion"]["grasp_point_world_m"]
    call(app, "open_gripper")
    for height in (z + 0.15, z + 0.05):
        call(app, "move_to_pose", x=x, y=y, z=height, approach_pitch_deg=135, approach_yaw_deg=0)
    call(app, "servo_contact_move", direction=[0, 0, -1], max_distance_m=0.05, step_m=0.01)
    assert call(app, "grasp_object")["force_reached"]
    # A small lift hardly shows from above, and that is said instead of called a failure.
    small = call(app, "verify_grasp", object_prompt="red cube", lift_m=0.02)
    assert small["visual"]["visual_ok"] is None and "from the side" in " ".join(small["notes"])
    held = call(app, "verify_grasp", object_prompt="red cube", lift_m=0.06)
    assert held["confirmed"] and held["visual"]["visual_ok"] and "visual" in held["basis"]
    assert app.engine.data.body("red_cube").xpos[2] > truth[2] + 0.05


def test_a_lift_without_the_object_is_not_a_grasp(colour_app):
    app = colour_app
    (cube,) = call(app, "localize_object", prompts=["red cube"])["instances"]
    x, y, z = cube["grasp_suggestion"]["grasp_point_world_m"]
    call(app, "move_to_pose", x=x, y=y, z=z + 0.08, approach_pitch_deg=135, approach_yaw_deg=0)
    call(app, "set_gripper", open_percent=40)  # open fingers look like a grasp to the gripper itself
    checked = call(app, "verify_grasp", object_prompt="red cube", lift_m=0.07)
    assert checked["visual"]["visual_ok"] is False and not checked["confirmed"]


def test_a_camera_whose_place_is_unknown_gives_no_metres(colour_app, monkeypatch):
    app = colour_app
    source = app.cameras.get_source("overhead")
    capture = source.capture

    def blind(**arguments):
        frame = capture(**arguments)
        frame.camera_pose = frame.intrinsics = None
        return frame

    monkeypatch.setattr(source, "capture", blind)
    found = call(app, "localize_object", prompts=["red cube"])
    assert found["instances"] and not found["spatial_available"] and "0.02 m" in found["spatial_note"]
    assert all(not i.get("spatial") and not i.get("grasp_suggestion") for i in found["instances"])
    assert not app.call_tool("probe_geometry", {"u": 80, "v": 60}, origin="llm").ok
    plan = app.call_tool("plan_regrasp", {"object_prompt": "red cube"}, origin="llm").data
    assert not plan["ok"] and plan["reason"] == "position_unknown"

    # The person marks the fingertips, and the same camera gives positions.
    real = app.cameras.get_meta("overhead")
    cam = {"intrinsics": real["intrinsics"], "camera_pose": real["camera_pose"]}
    rng = np.random.default_rng(1)
    points = rng.uniform((0.2, -0.2, 0.12), (0.5, 0.2, 0.3), (9, 3)).tolist()
    app.cameras.set_placement("overhead", [{"pixel": pixel(p, cam), "position_m": p} for p in points], (640, 480))
    (cube,) = call(app, "localize_object", prompts=["red cube"])["instances"]
    truth = app.engine.data.body("red_cube").xpos
    assert np.abs(np.subtract(cube["spatial"]["centroid_world_m"], truth))[:2].max() < 0.01


def test_a_second_camera_measures_the_height_through_the_tool(colour_app, monkeypatch):
    app = colour_app
    provider, capture = app.perception._provider, app.cameras.capture

    def look(camera, **arguments):  # the test segmenter has to look through the same camera
        provider.camera = app.cameras.resolve(camera).split(":")[-1]
        return capture(camera, **arguments)

    monkeypatch.setattr(app.cameras, "capture", look)
    x, y, z = app.engine.data.body("blue_block").xpos.copy()
    # Both cameras look down here, which does not measure a height, so the estimate stays as it was.
    call(app, "move_to_pose", x=x, y=y, z=z + 0.15, approach_pitch_deg=135, approach_yaw_deg=0)
    found = call(app, "localize_object", prompts=["blue block"], second_camera="wrist")
    assert found["second_view"]["measured"] == 0 and "same direction" in found["second_view"]["note"]
    assert found["instances"][0]["spatial"]["method"] == "one_view_on_surface"

    call(app, "move_to_pose", x=x - 0.16, y=y, z=z + 0.12, approach_pitch_deg=110, approach_yaw_deg=0)
    found = call(app, "localize_object", prompts=["blue block"], second_camera="wrist", include_masks=False)
    assert found["second_view"]["measured"] == 1, found["second_view"]
    spatial = found["instances"][0]["spatial"]
    assert spatial["method"] == "two_views" and spatial["height_known"]
    assert (np.abs(np.subtract(spatial["centroid_world_m"], (x, y, z))) <= spatial["position_error_m"]).all()
    same = app.call_tool("localize_object", {"prompts": ["red cube"], "second_camera": "overhead"}, origin="llm")
    assert same.error["code"] == "invalid_arguments"
    lost = call(app, "localize_object", prompts=["red cube"], second_camera="nowhere")
    assert lost["second_view"]["error"]["code"] == "unknown_camera" and lost["instances"][0]["spatial"]["valid"]


def test_cameras_are_paired_without_being_asked(colour_app, monkeypatch):
    app = colour_app
    provider, capture = app.perception._provider, app.cameras.capture
    asked = []

    def look(camera, **arguments):
        provider.camera = app.cameras.resolve(camera).split(":")[-1]
        asked.append(provider.camera)
        return capture(camera, **arguments)

    monkeypatch.setattr(app.cameras, "capture", look)
    x, y, z = app.engine.data.body("blue_block").xpos.copy()
    call(app, "move_to_pose", x=x - 0.16, y=y, z=z + 0.12, approach_pitch_deg=110, approach_yaw_deg=0)
    asked.clear()
    call(app, "localize_object", prompts=["blue block"])
    assert set(asked) == {"overhead_rgb"}  # only when it is switched on

    app.config.perception.pair_cameras = True
    found = call(app, "localize_object", prompts=["blue block"])
    spatial = found["instances"][0]["spatial"]
    assert spatial["method"] == "two_views" and "two_views is measured" in found["spatial_note"]
    assert (np.abs(np.subtract(spatial["centroid_world_m"], (x, y, z))) <= spatial["position_error_m"]).all()


def test_an_earlier_picture_measures_what_one_camera_sees_now(colour_app, monkeypatch):
    app = colour_app
    provider, capture = app.perception._provider, app.cameras.capture
    hidden = set()

    def look(camera, **arguments):
        provider.camera = app.cameras.resolve(camera).split(":")[-1]
        if provider.camera in hidden:
            raise CameraError("hidden", "The arm is in the way.")
        return capture(camera, **arguments)

    monkeypatch.setattr(app.cameras, "capture", look)
    app.config.perception.pair_cameras = True
    x, y, z = app.engine.data.body("blue_block").xpos.copy()
    wrist = next(n for n in (c["name"] for c in app.cameras.list_cameras()) if "wrist" in n)
    hidden.add(wrist)
    call(app, "localize_object", prompts=["blue block"])
    hidden.symmetric_difference_update({wrist, "overhead_rgb"})
    call(app, "move_to_pose", x=x - 0.16, y=y, z=z + 0.12, approach_pitch_deg=110, approach_yaw_deg=0)
    found = call(app, "localize_object", prompts=["blue block"], camera="wrist")
    assert found["second_view"]["measured"] == 1 and "not moved" in found["second_view"]["note"]
    spatial = found["instances"][0]["spatial"]
    assert np.abs(np.subtract(spatial["centroid_world_m"], (x, y, z))).max() < 0.03

    app.perception.clear_last_result(reason="another scene")
    assert (
        call(app, "localize_object", prompts=["blue block"], camera="wrist")["instances"][0]["spatial"]["method"]
        == "one_view_on_surface"
    )


def test_an_object_that_may_be_anywhere_gets_no_position():
    from zion_agent.tools.perception_tools import _drop_useless_estimates

    def seen(error, **more):
        spatial = {"valid": True, "estimated": True, "centroid_world_m": [1.0, 4.2, 0.1], "position_error_m": error}
        return {"label": "button", "spatial": spatial | more, "grasp_suggestion": {"grasp_point_world_m": [1, 4.2, 0]}}

    far, near = seen([1.8, 1.8, 1.5], height_known=False), seen([0.04, 0.04, 0.05], height_known=False)
    measured = seen([0.3, 0.3, 0.1], height_known=True)
    result = {"instances": [far, near, measured], "spatial_note": "Estimates."}
    _drop_useless_estimates(result)
    assert far == {"label": "button", "spatial": {"valid": False, "reason": "position_not_measured"}}
    assert "centroid_world_m" in near["spatial"] and "grasp_suggestion" in near and "grasp_suggestion" in measured
    assert (
        result["spatial_note"].startswith("1 of 3 objects have no position") and "Estimates." in result["spatial_note"]
    )
