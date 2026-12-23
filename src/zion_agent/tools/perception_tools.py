"""Perception tools: request segmentation and inspect observation geometry."""

from __future__ import annotations

import time
from typing import Any

from ..cameras.base import CameraError
from ..perception.base import PerceptionError
from ..perception.spatial import probe_pixel_geometry
from .base import Tool, ToolContext, ToolError, prop, tool_schema


def _localize_object(
    ctx: ToolContext,
    camera: str = "overhead",
    prompts: Any = None,
    box_threshold: float | None = None,
    mask_threshold: float | None = None,
    max_masks: int | None = None,
    compute_spatial: bool = True,
    save_overlay: bool = True,
    include_masks: bool = True,
    timeout_s: float | None = None,
    auto_relax_threshold: bool = True,
) -> dict[str, Any]:
    cams = ctx.require_cameras()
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
                            "No instance at this threshold; a previously tracked object exists. Lower box_threshold, "
                            "try another camera/pose, or call get_tracked_objects to inspect the last known position."
                            if lost
                            else "No instances returned. Try a lower box_threshold, a closer camera view, or another prompt."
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
    camera: str = "overhead",
    u: float = 0.0,
    v: float = 0.0,
    radius_px: int = 4,
) -> dict[str, Any]:
    """Deproject a pixel neighbourhood from a depth frame and fit its local surface."""
    cams = ctx.require_cameras()
    try:
        frame = cams.capture(camera, rgb=False, depth=True)
    except CameraError as exc:
        raise ToolError(exc.code, exc.message, exc.details) from exc
    try:
        if frame.depth is None:
            raise ToolError("unsupported", f"Camera {frame.camera} did not provide a depth map.")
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


def perception_tools() -> list[Tool]:
    """Build perception tool definitions."""
    return [
        Tool(
            name="localize_object",
            category="perception",
            description=(
                "Localize/segment objects in a camera image with open-vocabulary text prompts. "
                "Returns per-instance label, score, bounding box, centroid, compact RLE mask, 3-D spatial info "
                "(median depth, centroid in camera and world/base frame, 3-D extent, principal XY axis/yaw/footprint) "
                "and a 2.5D pose with a grasp_suggestion (predicted expected_width_m, world grasp point and candidate "
                "approach_pitch_deg/approach_yaw_deg orientations) when depth is available. Saves source and an "
                "annotated overlay JPEG under data/observations; the overlay is attached as llm_images so a "
                "vision-capable model sees the masks with '#index label score' labels, centroids (x,y) and a pixel grid. "
                "If the strict threshold returns no instances, automatically retries once at a lower box_threshold and reports "
                "threshold_relaxation; empty results include tracking recovery hints from previously tracked objects."
            ),
            input_schema=tool_schema(
                {
                    "camera": prop("string", "Camera id or alias (e.g. 'overhead', 'wrist').", default="overhead"),
                    "prompts": {
                        "type": ["string", "array"],
                        "description": "A text prompt or list of prompts, e.g. 'red cube' or ['red cube', 'green bin'].",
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
                        "boolean", "Capture depth and compute 3-D spatial information.", default=True
                    ),
                    "save_overlay": prop("boolean", "Save an overlay visualisation JPEG.", default=True),
                    "include_masks": prop("boolean", "Include RLE masks in the response.", default=True),
                    "timeout_s": prop("number", "Optional request timeout in seconds.", minimum=1.0, maximum=900.0),
                    "auto_relax_threshold": prop(
                        "boolean",
                        "Retry once at a lower box_threshold when the requested threshold returns no instances (reported in threshold_relaxation).",
                        default=True,
                    ),
                },
                required=["prompts"],
            ),
            handler=_localize_object,
            side_effects="Runs the configured segmentation service; writes observation files.",
            returns="instances[], instance_count, overlay_path, spatial_available",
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
                "Probe a pixel in a depth camera image: deprojects its local neighbourhood to 3-D, fits the local "
                "surface plane and returns the world point, surface normal/tilt, planarity, local extent and depth "
                "uncertainty. Use it to inspect table height, a flat object's top surface/clearance, container walls "
                "or a narrow opening around a pixel (pixels match get_image / overlay coordinates)."
            ),
            input_schema=tool_schema(
                {
                    "camera": prop("string", "Camera id or alias.", default="overhead"),
                    "u": prop("number", "Pixel x coordinate (column).", minimum=0.0, maximum=4096.0),
                    "v": prop("number", "Pixel y coordinate (row).", minimum=0.0, maximum=4096.0),
                    "radius_px": prop(
                        "integer", "Half-size of the sampled pixel window.", minimum=0, maximum=25, default=4
                    ),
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
