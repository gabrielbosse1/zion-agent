"""Perception tools: request segmentation and inspect observation geometry."""

from __future__ import annotations

import time
from typing import Any

from ..cameras.base import CameraError
from ..perception.base import PerceptionError
from ..perception.colour_only import combine_views, pixel_on_surface
from ..perception.spatial import NO_DEPTH_IN_WINDOW, probe_pixel_geometry
from .base import CAMERA, Tool, ToolContext, ToolError, prop, tool_schema


def _localize_object(
    ctx: ToolContext,
    camera: str = "",
    prompts: Any = None,
    box_threshold: float | None = None,
    mask_threshold: float | None = None,
    max_masks: int | None = None,
    compute_spatial: bool = True,
    save_overlay: bool = True,
    include_masks: bool = True,
    timeout_s: float | None = None,
    auto_relax_threshold: bool = True,
    second_camera: str | None = None,
    surface_z_m: float | None = None,
) -> dict[str, Any]:
    cams = ctx.require_cameras()
    camera = ctx.camera_or_default(camera)
    perception = ctx.require_perception()
    if prompts is None:
        raise ToolError(
            "invalid_arguments", "prompts is required: a text prompt or list of prompts (e.g. ['red cube', 'bin'])."
        )
    relax_meta: dict[str, Any] | None = None
    cfg = getattr(ctx.services, "config", None)
    pcfg = getattr(cfg, "perception", None)
    relaxed_t = pcfg.relaxed_box_threshold if pcfg is not None else 0.35
    requested_t = float((pcfg.box_threshold if pcfg is not None else 0.5) if box_threshold is None else box_threshold)
    try:
        result = perception.segment(
            cams,
            camera,
            prompts,
            box_threshold=box_threshold,
            mask_threshold=mask_threshold,
            max_masks=max_masks,
            compute_spatial_info=bool(compute_spatial),
            save_overlay=bool(save_overlay),
            save_source=True,
            timeout_s=timeout_s,
            include_rle=bool(include_masks),
            surface_z_m=surface_z_m,
        )
        # General-purpose small-object recovery: SAM 3.1 confidence for small
        # connectors/ports is often 0.3-0.45, so a strict default threshold can
        # return zero instances.  Retry once at a relaxed threshold (never silent:
        # the used threshold + reason are reported in the result).
        if auto_relax_threshold and not result.get("instances") and requested_t > relaxed_t:
            retry_t = relaxed_t
            retried = perception.segment(
                cams,
                camera,
                prompts,
                box_threshold=retry_t,
                mask_threshold=mask_threshold,
                max_masks=max_masks,
                compute_spatial_info=bool(compute_spatial),
                save_overlay=bool(save_overlay),
                save_source=True,
                timeout_s=timeout_s,
                include_rle=bool(include_masks),
                surface_z_m=surface_z_m,
            )
            if retried.get("instances"):
                result = retried
                relax_meta = {
                    "from": round(requested_t, 3),
                    "to": retry_t,
                    "reason": "no_instances_at_requested_threshold",
                    "note": "Automatic one-shot threshold relaxation; scores may be lower (small/occluded targets).",
                }
            else:
                # Keep the retried metadata only when it produced spatial evidence;
                # otherwise preserve the original empty response.
                result = retried
                relax_meta = {
                    "from": round(requested_t, 3),
                    "to": retry_t,
                    "reason": "no_instances_at_requested_threshold",
                    "retry_also_empty": True,
                    "note": "One automatic relaxation was attempted and still returned no instances.",
                }
    except PerceptionError as exc:
        raise ToolError(exc.code, exc.message, exc.details) from exc
    except CameraError as exc:
        raise ToolError(exc.code, exc.message, exc.details) from exc
    if relax_meta is not None:
        result["threshold_relaxation"] = relax_meta
        if result.get("instances"):
            result["note"] = (
                str(result.get("note") or "") + " Threshold relaxed automatically from "
                f"{relax_meta['from']} to {relax_meta['to']} after an empty strict pass."
            ).strip()
    pair = pcfg is not None and pcfg.pair_cameras
    others = [second_camera] if second_camera else _other_cameras(cams, result["camera"]) if pair else []
    for other in others if compute_spatial else []:
        if result.get("instances") and (second_camera or _unmeasured(result)):
            result["second_view"] = _measure_with_second_camera(ctx, result, other, box_threshold, timeout_s)
    if pair and compute_spatial:
        _measure_with_earlier_pictures(ctx, result)
        if any(i["spatial"].get("height_known") for i in _estimated(result)):
            result["spatial_note"] = (
                "two_views is measured. one_view_on_surface is right only for an object that stands on the surface."
            )
    _drop_useless_estimates(result)
    if not _estimated(result):  # nothing left to work out from the place of the camera
        result.pop("view", None)
        result.pop("surface_z_m", None)
    # Record the source image with robot state if an episode is being recorded.
    rec = getattr(ctx.services, "recorder", None)
    if rec is not None and rec.is_recording and result.get("source_image_path"):
        try:
            import numpy as np
            from PIL import Image

            arr = np.asarray(Image.open(result["source_image_path"]).convert("RGB"), dtype=np.uint8)
            robot = ctx.services.robot_provider() if ctx.services.robot_provider else None
            state = robot.get_state().to_dict() if robot is not None and robot.is_connected else None
            rec.record_frame(
                result["camera"],
                rgb=arr,
                robot_state=state,
                meta={
                    "source": "localize_object",
                    "request_id": result.get("request_id"),
                    "provider": result.get("provider"),
                    "instance_count": result.get("instance_count"),
                },
            )
        except Exception:  # pragma: no cover - recording must never break the tool
            pass
    app = getattr(ctx.services, "app", None)
    if app is not None and hasattr(app, "simulation_generation"):
        result.setdefault("sim_generation", app.simulation_generation)
        result.setdefault(
            "sim_scene", getattr(app.engine, "scene", "") if getattr(app, "engine", None) is not None else ""
        )
    tracker = getattr(ctx.services, "tracker", None)
    if tracker is not None:
        try:
            prev_snapshot = tracker.snapshot()
            tracker.assign(result["instances"], camera=str(result.get("camera_name", camera)), ts=time.time())
            result["tracking"] = {
                "tracker_gate_m": tracker.gate_m,
                "track_ids": [i.get("track_id") for i in result["instances"] if i.get("track_id")],
            }
            if not result.get("instances"):
                prompt_words = {w for p in result.get("prompts", []) for w in str(p).lower().split() if len(w) > 2}
                lost = []
                for t in prev_snapshot.get("tracks", []):
                    lab = str(t.get("label", "")).lower()
                    if prompt_words and any(w in lab.split() or w in lab for w in prompt_words):
                        lost.append(
                            {
                                "track_id": t.get("track_id"),
                                "label": t.get("label"),
                                "last_position_m": t.get("position_m"),
                                "last_seen_ts": t.get("last_seen_ts"),
                            }
                        )
                result["tracking"].update(
                    {
                        "status": "lost" if lost else "empty",
                        "lost_tracks": lost[:8],
                        "recovery_hint": (
                            "No instance at this threshold; a previously tracked object exists. Lower box_threshold, name the "
                            "shape as this camera sees it (from above, a cylinder is a circle), "
                            "try another camera/pose, or call get_tracked_objects to inspect the last known position."
                            if lost
                            else "No instances returned. Name the shape as this camera sees it (from above, a cylinder is a "
                            "circle), or try a closer camera view or a lower box_threshold."
                        ),
                    }
                )
            else:
                result["tracking"]["status"] = "tracked"
        except Exception:  # pragma: no cover - tracking must never break localization
            pass
    overlay_path = result.get("overlay_path")
    if overlay_path:
        result["llm_images"] = [
            {
                "path": overlay_path,
                "kind": "segmentation_overlay",
                "caption": (
                    f"Annotated segmentation overlay from camera '{result.get('camera_name', camera)}' for prompts "
                    f"{result.get('instances') and [i.get('label') for i in result['instances']] or '[]'}: tinted masks, "
                    "boxes, '#index label score' badges, centroid crosshairs with pixel coordinates (x,y), and an 8x8 "
                    "pixel coordinate grid. Use the instance indices, labels, pixel centroids and spatial/world "
                    "coordinates in the JSON result when writing control policies."
                ),
            }
        ]
    return result


def _estimated(result: dict[str, Any]) -> list[dict[str, Any]]:
    """The objects whose position was not measured with depth."""
    return [i for i in result.get("instances") or [] if (i.get("spatial") or {}).get("estimated")]


# An estimate that can be further off than this sideways does not bring the hand near the object.
USELESS_ERROR_M = 0.25


def _drop_useless_estimates(result: dict[str, Any]) -> None:
    """Give no position for an object that may be anywhere, because a number looks like a place to go to.

    It happens with an object that hangs on a wall or stands far away, when only one camera without depth sees it.
    """
    dropped = 0
    for found in _estimated(result):
        spatial = found["spatial"]
        if not spatial.get("height_known") and max(spatial["position_error_m"][:2]) > USELESS_ERROR_M:
            found["spatial"] = {"valid": False, "reason": "position_not_measured"}
            for key in ("pose", "grasp_suggestion"):
                found.pop(key, None)
            dropped += 1
    if dropped:
        note = (
            f"{dropped} of {len(result['instances'])} objects have no position: one camera alone cannot tell how far "
            "away they are. Do not guess it. Search again with other words that name the object and its colour or "
            "part, use another camera, or move the arm if it hides the object."
        )
        others = str(result.get("spatial_note") or "") if _estimated(result) else ""
        result["spatial_note"] = f"{note} {others}".strip()


def _unmeasured(result: dict[str, Any]) -> bool:
    """No object has a measured height yet."""
    return bool(_estimated(result)) and not any(i["spatial"].get("height_known") for i in _estimated(result))


def _other_cameras(cameras: Any, used: str) -> list[str]:
    """The other cameras whose place is known."""
    return [
        str(info["camera_id"])
        for info in cameras.list_cameras()
        if info["camera_id"] != used and info.get("camera_pose")
    ]


def _lowest_grasp(ctx: ToolContext) -> float:
    config = getattr(ctx.services, "config", None)
    return float(config.safety.table_safety_z_m if config is not None else 0.105) + 0.001


def _remember(ctx: ToolContext, result: dict[str, Any]) -> None:
    """Keep where objects were in a picture and from where it was taken."""
    if result.get("view") and result.get("instances"):
        seen = [{"label": i["label"], "centroid_px": i["centroid_px"]} for i in result["instances"]]
        ctx.require_perception().earlier_views.append((result["camera"], seen, result["view"]))


def _measure_with_earlier_pictures(ctx: ToolContext, result: dict[str, Any]) -> None:
    """Measure what one camera alone sees now with pictures from before, taken from another place.

    A camera on the hand gets there by moving. An arm that hides the object from one camera had not always
    done so. It holds only for an object that stayed where it was, and the answer says so.
    """
    perception = ctx.require_perception()
    earlier = list(perception.earlier_views)
    _remember(ctx, result)
    if not _unmeasured(result) or not result.get("view"):
        return
    for camera, seen, view in reversed(earlier):
        count = combine_views(_estimated(result), seen, result["view"], view, result["surface_z_m"], _lowest_grasp(ctx))
        if count:
            result["second_view"] = {
                "camera": camera,
                "found": len(seen),
                "measured": count,
                "note": "Measured with a picture from before. Right only if the object has not moved since.",
            }
            return


def _measure_with_second_camera(
    ctx: ToolContext, result: dict[str, Any], camera: str, box_threshold: float | None, timeout_s: float | None
) -> dict[str, Any]:
    """Improve the estimates in ``result`` with a second picture, and say what came of it."""
    estimates = _estimated(result)
    if result.get("depth_available") and not estimates:
        return {"measured": 0, "note": "Not used: the first camera measured every object with depth."}
    first = result.get("view")
    if not first:
        return {"measured": 0, "note": "Not used: the place of the first camera is not known."}
    surface = result["surface_z_m"]
    # The name was already found once, and only what both views place at the same point counts. So here a lower
    # certainty is enough: the same button scored 0.75 in one picture and 0.496 in the other.
    certainty = (result.get("thresholds") or {}).get("box_threshold", box_threshold)
    settings = getattr(getattr(ctx.services, "config", None), "perception", None)
    if certainty is not None and settings is not None:
        certainty = min(certainty, settings.relaxed_box_threshold)
    try:
        other = ctx.require_perception().segment(
            ctx.require_cameras(),
            camera,
            result["prompts"],
            box_threshold=certainty,
            compute_spatial_info=True,
            save_overlay=False,
            save_source=False,
            timeout_s=timeout_s,
            include_rle=False,
            surface_z_m=surface,
        )
    except (PerceptionError, CameraError) as exc:
        return {"measured": 0, "error": {"code": exc.code, "message": exc.message}}
    if other["camera"] == result["camera"]:
        raise ToolError("invalid_arguments", "second_camera must be another camera than camera.")
    if not other.get("view"):
        return {"measured": 0, "note": "Not used: the place of the second camera is not known."}
    _remember(ctx, other)
    count = combine_views(estimates, other["instances"], first, other["view"], surface, _lowest_grasp(ctx))
    note = "" if count == len(estimates) else (
        "Objects with method one_view_on_surface were not matched: not found in the second picture, too close to "
        "another object with the same name, or seen from almost the same direction."
    )  # fmt: skip
    if other.get("depth_available"):
        note = f"{note} {camera} has depth: localize_object with camera={camera} alone measures more exactly.".strip()
    return {"camera": camera, "found": len(other["instances"]), "measured": count, "note": note}


def _get_perception_status(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    perception = ctx.require_perception()
    status = perception.status()
    last = perception.last_result()
    return {"status": status, "last_result": last}


def _get_segmentation_overlay(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    perception = ctx.require_perception()
    last = perception.last_result()
    if not last or not last.get("overlay_path"):
        raise ToolError("not_found", "No segmentation overlay is available yet. Call localize_object first.")
    return {
        "overlay_path": last["overlay_path"],
        "source_image_path": last.get("source_image_path"),
        "request_id": last.get("request_id"),
        "provider": last.get("provider"),
        "llm_images": [
            {
                "path": last["overlay_path"],
                "kind": "segmentation_overlay",
                "caption": "Most recent annotated segmentation overlay (masks, labels, #ids, pixel centroids, coordinate grid).",
            }
        ],
    }


def _probe_geometry(
    ctx: ToolContext,
    camera: str = "",
    u: float = 0.0,
    v: float = 0.0,
    radius_px: int = 4,
    surface_z_m: float | None = None,
) -> dict[str, Any]:
    """Deproject a pixel neighbourhood from a depth frame and fit its local surface.

    Without depth the pixel is taken to lie on a level surface of known height.
    """
    cams = ctx.require_cameras()
    camera = ctx.camera_or_default(camera)
    try:
        frame = cams.capture(camera, rgb=False, depth=True)
    except CameraError as exc:
        raise ToolError(exc.code, exc.message, exc.details) from exc
    try:
        lens = frame.intrinsics or {}
        if lens and not (0 <= float(u) < lens["width"] and 0 <= float(v) < lens["height"]):
            raise ToolError(
                "invalid_arguments",
                f"Pixel ({u:g}, {v:g}) is outside the picture, which is {lens['width']:g} x {lens['height']:g}.",
            )

        def on_surface(why: str) -> dict[str, Any]:
            config = getattr(ctx.services, "config", None)
            table = config.perception.table_height_m if config is not None else 0.10
            surface = table if surface_z_m is None else float(surface_z_m)
            return pixel_on_surface(frame.view(), float(u), float(v), surface) | {
                "camera": frame.camera,
                "camera_name": camera,
                "note": f"{why}: right only if this pixel shows a point at the height surface_z_m.",
            }

        if frame.depth is None:
            if not (frame.intrinsics and frame.camera_pose):
                raise ToolError(
                    "unsupported",
                    f"Camera {frame.camera} did not provide a depth map and its place is not known, so a pixel has "
                    "no position in metres. Use another camera, or ask the person to set the place of this one.",
                )
            return on_surface("No depth")
        if not frame.intrinsics:
            raise ToolError("unsupported", f"Camera {frame.camera} did not provide intrinsics.")
        dh, dw = frame.depth.shape[:2]
        intr = dict(frame.intrinsics)
        sx = float(dw) / float(intr.get("width") or dw)
        sy = float(dh) / float(intr.get("height") or dh)
        d_intr = {
            "width": int(dw),
            "height": int(dh),
            "fx": float(intr["fx"]) * sx,
            "fy": float(intr["fy"]) * sy,
            "cx": float(intr["cx"]) * sx,
            "cy": float(intr["cy"]) * sy,
        }
        # Accept pixel coordinates in the RGB image frame when it differs from depth.
        u_d = float(u) * sx
        v_d = float(v) * sy
        res = probe_pixel_geometry(frame.depth, d_intr, frame.camera_pose, u_d, v_d, radius_px=int(radius_px))
        if res.get("reason") == NO_DEPTH_IN_WINDOW and frame.camera_pose:
            return on_surface("The camera measured no depth here")
        res.update(
            {
                "camera": frame.camera,
                "camera_name": camera,
                "frame_id": frame.frame_id,
                "depth_resolution": [int(dw), int(dh)],
                "rgb_intrinsics": frame.intrinsics,
                "depth_intrinsics": d_intr,
                "camera_pose_available": bool(frame.camera_pose),
                "units": "metres; world frame = robot base frame when camera_pose_available is true",
            }
        )
        return res
    finally:
        frame.release()


def _get_tracked_objects(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    """Return the persistent track snapshot maintained by localize_object calls."""
    tracker = getattr(ctx.services, "tracker", None)
    if tracker is None:
        return {"count": 0, "tracks": [], "note": "Object tracker is not available in this context."}
    return tracker.snapshot()


SURFACE_Z = prop(
    "number",
    "Used where depth is missing: height in metres (base frame) of the level surface the object or pixel is on. "
    "Default is the table.",
    minimum=-1.0,
    maximum=2.0,
)


def perception_tools() -> list[Tool]:
    """Build perception tool definitions."""
    return [
        Tool(
            name="localize_object",
            category="perception",
            description=(
                "Find objects in a camera picture from words such as 'red cube' or 'black plug'. Works with every camera. Each "
                "instance has label, score, box, centre in pixels, mask, and where possible its position, size and yaw in the base "
                "frame, and a grasp_suggestion (grasp point, expected_width_m, approach angles). With depth positions are measured, "
                "and centroid_world_m is on the side that the camera sees: from above it is the top of the object, not its middle. "
                "Without depth, or where the depth map has a hole on the object, spatial.estimated is true: method says how the "
                "position was worked out and position_error_m how far off it can be. If the place of the camera is unknown there "
                "are only pixels. spatial_note says which of these applies. The picture with masks and labels is attached. With no "
                "result it tries once more at a lower box_threshold and says so in threshold_relaxation."
            ),
            input_schema=tool_schema(
                {
                    "camera": CAMERA,
                    "prompts": {
                        "type": ["string", "array"],
                        "description": "A text prompt or list of prompts, e.g. 'red cube' or ['red cube', 'green bin']. Name the colour and the "
                        "shape as this camera sees it: from above, a yellow cylinder is a 'yellow circle'.",
                        "items": {"type": "string", "minLength": 1},
                        "minItems": 1,
                        "maxItems": 8,
                    },
                    "box_threshold": prop(
                        "number", "Detection score threshold (0..1; default from config).", minimum=0.0, maximum=1.0
                    ),
                    "mask_threshold": prop(
                        "number", "Mask binarisation threshold (0..1; default from config).", minimum=0.0, maximum=1.0
                    ),
                    "max_masks": prop("integer", "Maximum number of instances returned.", minimum=1, maximum=32),
                    "compute_spatial": prop(
                        "boolean", "Also work out positions and sizes, with depth if the camera has it.", default=True
                    ),
                    "save_overlay": prop("boolean", "Save an overlay visualisation JPEG.", default=True),
                    "include_masks": prop("boolean", "Include RLE masks in the response.", default=True),
                    "timeout_s": prop("number", "Optional request timeout in seconds.", minimum=1.0, maximum=900.0),
                    "auto_relax_threshold": prop(
                        "boolean",
                        "Retry once at a lower box_threshold when the requested threshold returns no instances (reported in threshold_relaxation).",
                        default=True,
                    ),
                    "second_camera": prop(
                        "string",
                        "Where depth is missing: another camera that sees the object from a different side. Both views "
                        "together measure its position and height.",
                    ),
                    "surface_z_m": SURFACE_Z,
                },
                required=["prompts"],
            ),
            handler=_localize_object,
            side_effects="Runs the configured segmentation service; writes observation files.",
            returns="instances[], instance_count, spatial_note, spatial_available, depth_available, second_view?, overlay_path",
            timeout_s=900.0,
        ),
        Tool(
            name="get_perception_status",
            category="perception",
            description="Get segmentation service availability and the last result metadata.",
            input_schema=tool_schema(),
            handler=_get_perception_status,
            returns="status{available, loaded}, last_result",
        ),
        Tool(
            name="get_segmentation_overlay",
            category="perception",
            description="Get the path of the overlay image produced by the most recent localize_object call.",
            input_schema=tool_schema(),
            handler=_get_segmentation_overlay,
            returns="overlay_path, source_image_path, request_id",
        ),
        Tool(
            name="probe_geometry",
            category="perception",
            description=(
                "Get the position in metres of one pixel of a picture, and with depth also the slope, flatness and size of the "
                "surface around it. Use it for the height of a table or box, a wall or a narrow opening. Pixels match get_image at "
                "the configured size. Without depth at that pixel it returns where the line of sight meets a level surface at "
                "surface_z_m, marked estimated, which is right only if the pixel shows something at that height."
            ),
            input_schema=tool_schema(
                {
                    "camera": CAMERA,
                    "u": prop("number", "Pixel x coordinate (column).", minimum=0.0, maximum=4096.0),
                    "v": prop("number", "Pixel y coordinate (row).", minimum=0.0, maximum=4096.0),
                    "radius_px": prop(
                        "integer", "Half-size of the sampled pixel window.", minimum=0, maximum=25, default=4
                    ),
                    "surface_z_m": SURFACE_Z,
                },
                required=["u", "v"],
            ),
            handler=_probe_geometry,
            returns="valid, pixel_world_m, depth_m, surface_normal_world, surface_tilt_deg, surface_planarity, local_extent_m, depth_std_m, samples, camera_pose_available",
            side_effects="Captures a depth frame (no model inference).",
        ),
        Tool(
            name="get_tracked_objects",
            category="observation",
            description=(
                "Inspect objects tracked across localize_object calls (stable track_id, label, last world position, "
                "seen count, short history and estimated velocity). Tracks are matched by label and centroid proximity."
            ),
            input_schema=tool_schema(),
            handler=_get_tracked_objects,
            returns="count, tracks[{track_id, label, position_m, seen_count, velocity_m_s, history}], gate_m",
        ),
    ]
