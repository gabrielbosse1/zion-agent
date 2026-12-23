"""Observation tools: environment, robot/camera state, RGB images and depth maps.

All tools return structured JSON-serialisable dictionaries.  Images are saved
to ``data/observations`` and returned as file paths (and optionally base64) so
tool responses never blow up the event log or a future LLM context.
"""

from __future__ import annotations

import base64
import io
import time
import uuid
from pathlib import Path
from typing import Any

from ..cameras.base import CameraError
from ..robots.base import RobotError
from ..robots.end_effector import current_config, effective_pose_from_default
from .base import CAMERA, Services, Tool, ToolContext, ToolError, prop, tool_schema


def _observations_dir(ctx: ToolContext) -> Path:
    base = Path(ctx.services.data_dir or "data")
    d = base / "observations"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _robot_status_dict(robot: Any) -> dict[str, Any]:
    health = robot.health_check()
    return {
        "robot_id": robot.robot_id,
        "name": robot.name,
        "kind": robot.kind,
        "connected": bool(robot.is_connected),
        "estop_latched": bool(getattr(robot, "estop_latched", False)),
        "health": health.to_dict(),
        "info": robot.get_info(),
        "joint_limits_deg": {
            k: [round(float(lo), 3), round(float(hi), 3)] for k, (lo, hi) in robot.get_joint_limits().items()
        },
        "gripper_open_percent_range": list(robot.get_gripper_limits_percent()),
        "capabilities": robot.get_capabilities().to_dict(),
    }


# --------------------------------------------------------------------------- #
# Handlers
# --------------------------------------------------------------------------- #


def _get_robot_status(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    robot = ctx.require_robot()
    try:
        return _robot_status_dict(robot)
    except RobotError as exc:
        raise ToolError(exc.code, exc.message, exc.details) from exc


def _get_robot_state(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    robot = ctx.require_robot()
    try:
        state = robot.get_state()
    except RobotError as exc:
        raise ToolError(exc.code, exc.message, exc.details) from exc
    payload = {
        "robot_id": robot.robot_id,
        "arm_id": getattr(robot, "arm_id", "main"),
        "robot_count": len(getattr(getattr(ctx.services, "app", None), "robots", {}) or {}) or 1,
        "name": robot.name,
        "kind": robot.kind,
        **state.to_dict(),
    }
    try:
        ee_cfg = current_config(ctx, robot)
        if state.tcp_pose is not None:
            ep, eq = effective_pose_from_default(state.tcp_pose.position, state.tcp_pose.quaternion, ee_cfg)
            from ..robots.base import Pose

            payload["effective_tcp_pose"] = Pose(position=ep, quaternion=eq).to_dict()
        if not ee_cfg.is_default():
            payload["end_effector_config"] = ee_cfg.summary()
    except Exception:  # pragma: no cover - configuration info is auxiliary
        pass
    try:
        effort = robot.get_effort()
        payload["effort"] = {
            k: effort.get(k)
            for k in (
                "force_source",
                "contact_force_n",
                "left_force_n",
                "right_force_n",
                "gripper_torque_nm",
                "opening_percent",
                "width_m",
            )
        }
    except Exception:  # pragma: no cover - effort is optional extra information
        payload["effort"] = {"force_source": "none"}
    try:
        payload["force_telemetry"] = robot.get_measured_telemetry()
    except Exception:  # pragma: no cover
        payload["force_telemetry"] = {"force_source": "none"}
    ctx.emit("robot.state", {"robot_id": robot.robot_id, "arm_id": getattr(robot, "arm_id", "main"), **state.to_dict()})
    return payload


def _get_joint_positions(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    robot = ctx.require_robot()
    try:
        state = robot.get_state()
    except RobotError as exc:
        raise ToolError(exc.code, exc.message, exc.details) from exc
    return {
        "robot_id": robot.robot_id,
        "units": "degrees (robot joint frame)",
        "joint_positions_deg": {k: round(float(v), 3) for k, v in state.joint_positions_deg.items()},
        "gripper_open_percent": round(float(state.gripper_open_percent), 2),
        "ts": state.ts,
    }


def _get_tcp_pose(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    robot = ctx.require_robot()
    try:
        state = robot.get_state()
    except RobotError as exc:
        raise ToolError(exc.code, exc.message, exc.details) from exc
    if state.tcp_pose is None:
        raise ToolError("unsupported", f"{robot.name} does not report a TCP pose.")
    ee_cfg = current_config(ctx, robot)
    from ..robots.base import Pose

    ep, eq = effective_pose_from_default(state.tcp_pose.position, state.tcp_pose.quaternion, ee_cfg)
    eff = Pose(position=ep, quaternion=eq).to_dict()
    out: dict[str, Any] = {
        "robot_id": robot.robot_id,
        **eff,
        "ts": state.ts,
        "default_tcp_pose": state.tcp_pose.to_dict(),
        "frame": "effective_tcp" if not ee_cfg.is_default() else "default_tcp",
        "note": (
            "Position in metres in the robot base frame; quaternion is [w, x, y, z]. While a script-scoped "
            "end-effector configuration is active, position_m/quaternion_wxyz describe the EFFECTIVE TCP "
            "frame and default_tcp_pose shows the robot's raw flange/default TCP."
        ),
    }
    if not ee_cfg.is_default():
        out["end_effector_config"] = ee_cfg.summary()
    return out


def _has_depth(meta: dict[str, Any]) -> bool:
    """Whether a picture of this camera comes with depth now, not only whether the device could."""
    configured = meta.get("configured") or {}
    return bool(meta.get("supports_depth") and meta.get("enabled", True) and configured.get("depth", True))


def _positions(meta: dict[str, Any]) -> str:
    """How well a camera tells where things are: ``measured``, ``estimated`` or ``none``."""
    if not (meta.get("intrinsics") and (meta.get("camera_pose") or meta.get("mount") == "arm")):
        return "none"
    return "measured" if _has_depth(meta) else "estimated"


def _get_camera_list(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    cams = ctx.require_cameras()
    items = []
    for meta in cams.list_cameras():
        items.append(
            {
                "camera_id": meta.get("camera_id"),
                "name": meta.get("name") or meta.get("camera_id"),
                "alias": meta.get("alias", ""),
                "display_name": meta.get("display_name", meta.get("alias", "")),
                "kind": meta.get("kind"),
                "robot_id": meta.get("robot_id", ""),
                "connected": meta.get("connected", False),
                "enabled": meta.get("enabled", True),
                "supports_depth": meta.get("supports_depth", False),
                "depth_enabled": _has_depth(meta),
                "positions": _positions(meta),
                "configured": meta.get("configured"),
                "resolution": [meta.get("width"), meta.get("height")],
                "fps": meta.get("fps"),
                "intrinsics": meta.get("intrinsics"),
                "usb_type": meta.get("usb_type"),
                "last_error": meta.get("last_error", ""),
            }
        )
    return {"count": len(items), "cameras": items, "realsense_discovery": cams.last_discovery}


def _get_camera_intrinsics(ctx: ToolContext, camera: str = "") -> dict[str, Any]:
    cams = ctx.require_cameras()
    camera = ctx.camera_or_default(camera)
    try:
        meta = cams.get_meta(camera)
    except CameraError as exc:
        raise ToolError(exc.code, exc.message, exc.details) from exc
    return {
        "camera": meta.get("camera_id"),
        "name": meta.get("name"),
        "kind": meta.get("kind"),
        "intrinsics": meta.get("intrinsics"),
        "camera_pose": meta.get("camera_pose"),
        "mounted_on": meta.get("mount") or None,
        "positions": _positions(meta),
        "depth_supported": meta.get("supports_depth", False),
        "depth_enabled": _has_depth(meta),
        "enabled": bool(meta.get("enabled", True)),
        "frame_convention": meta.get("frame_convention", ""),
    }


def _get_image(
    ctx: ToolContext,
    camera: str = "",
    width: int = 0,
    height: int = 0,
    format: str = "jpeg_file",
    quality: int = 85,
) -> dict[str, Any]:
    cams = ctx.require_cameras()
    camera = ctx.camera_or_default(camera)
    try:
        frame = cams.capture(camera, width=width or None, height=height or None, rgb=True, depth=False)
    except CameraError as exc:
        raise ToolError(exc.code, exc.message, exc.details) from exc
    try:
        if frame.rgb is None:
            raise ToolError("capture_failed", "Camera returned no RGB image.")
        obs_dir = _observations_dir(ctx)
        fid = "img_" + time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
        jpeg = frame.jpeg_bytes(quality=quality)
        out_path = obs_dir / f"{fid}.jpg"
        out_path.write_bytes(jpeg)
        app = getattr(ctx.services, "app", None)
        sim_meta = {}
        if app is not None and hasattr(app, "simulation_generation"):
            sim_meta = {
                "sim_generation": app.simulation_generation,
                "sim_scene": getattr(getattr(app, "engine", None), "scene", ""),
            }
        result: dict[str, Any] = {
            "camera": frame.camera,
            "camera_name": camera,
            "frame_id": frame.frame_id,
            "ts": frame.ts,
            "width": frame.width,
            "height": frame.height,
            "format": "jpeg",
            "saved_path": str(out_path),
            "size_bytes": len(jpeg),
            "intrinsics": frame.intrinsics,
            "has_depth": frame.has_depth,
            "llm_images": [
                {
                    "path": str(out_path),
                    "kind": "camera_image",
                    "caption": f"RGB image from camera '{frame.camera}' ({frame.width}x{frame.height} px).",
                }
            ],
            **sim_meta,
        }
        if format == "jpeg_base64":
            result["image_base64"] = base64.b64encode(jpeg).decode("ascii")
        elif format == "png_base64":
            from PIL import Image

            buf = io.BytesIO()
            Image.fromarray(frame.rgb, mode="RGB").save(buf, format="PNG")
            result["image_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
            result["format"] = "png"
        elif format != "jpeg_file":
            raise ToolError("invalid_arguments", f"Unknown format {format!r}.")
        # Record the observation for the active episode if recording.
        rec = ctx.services.recorder if ctx.services is not None else None
        if rec is not None and rec.is_recording:
            state = None
            robot = ctx.services.robot_provider() if ctx.services.robot_provider else None
            if robot is not None and robot.is_connected:
                try:
                    state = robot.get_state().to_dict()
                except Exception:
                    state = None
            rec.record_frame(
                frame.camera, rgb=frame.rgb, robot_state=state, meta={"frame_id": frame.frame_id, "source": "get_image"}
            )
        return result
    finally:
        frame.release()


def _get_depth_map(
    ctx: ToolContext,
    camera: str = "",
    width: int = 0,
    height: int = 0,
    format: str = "stats",
    grid_cols: int = 0,
    grid_rows: int = 0,
) -> dict[str, Any]:
    cams = ctx.require_cameras()
    camera = ctx.camera_or_default(camera)
    try:
        frame = cams.capture(camera, width=width or None, height=height or None, rgb=False, depth=True)
    except CameraError as exc:
        raise ToolError(exc.code, exc.message, exc.details) from exc
    try:
        if frame.depth is None:
            raise ToolError(
                "unsupported",
                f"Camera {frame.camera} did not provide a depth map (depth disabled or unsupported). "
                "localize_object estimates positions without depth when the place of the camera is known; "
                "otherwise select a depth-capable camera, or enable depth for this camera.",
            )
        stats = frame.depth_stats()
        obs_dir = _observations_dir(ctx)
        fid = "depth_" + time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
        npy_path = obs_dir / f"{fid}.npy"
        import numpy as np

        np.save(npy_path, frame.depth.astype(np.float32))
        app = getattr(ctx.services, "app", None)
        sim_meta = {}
        if app is not None and hasattr(app, "simulation_generation"):
            sim_meta = {
                "sim_generation": app.simulation_generation,
                "sim_scene": getattr(getattr(app, "engine", None), "scene", ""),
            }
        result: dict[str, Any] = {
            "camera": frame.camera,
            "camera_name": camera,
            "frame_id": frame.frame_id,
            "ts": frame.ts,
            "depth_resolution": [int(frame.depth.shape[1]), int(frame.depth.shape[0])],
            "units": "metres",
            "stats": stats,
            "npy_path": str(npy_path),
            "dtype": "float32",
            "frame_convention": "Z distance along the camera optical axis (pinhole depth).",
            "intrinsics": frame.intrinsics,
            "camera_pose": frame.camera_pose,
            "rgb_aligned": False,
            "alignment_note": (
                "Depth was captured without an RGB frame in this call; intrinsics/camera_pose "
                "refer to the same camera. If a separate RGB image has the same resolution and "
                "intrinsics, pixels align; otherwise re-capture RGB separately."
            ),
            **sim_meta,
        }
        if int(grid_cols) > 0 and int(grid_rows) > 0:
            import numpy as np

            cols = max(1, min(160, int(grid_cols)))
            rows = max(1, min(120, int(grid_rows)))
            depth = np.asarray(frame.depth, dtype=np.float64)
            h, w = depth.shape[:2]
            values: list[list[float | None]] = []
            for r in range(rows):
                y0 = int(round(r * h / rows))
                y1 = max(y0 + 1, int(round((r + 1) * h / rows)))
                row_vals: list[float | None] = []
                for c in range(cols):
                    x0 = int(round(c * w / cols))
                    x1 = max(x0 + 1, int(round((c + 1) * w / cols)))
                    block = depth[y0 : min(h, y1), x0 : min(w, x1)]
                    block = block[np.isfinite(block) & (block > 0.0)]
                    row_vals.append(round(float(np.median(block)), 3) if block.size else None)
                values.append(row_vals)
            result["depth_grid"] = {
                "rows": rows,
                "cols": cols,
                "units": "metres",
                "layout": "row-major, each value is the median depth in that image cell",
                "values": values,
            }
        if format == "png_base64":
            from PIL import Image

            from ..perception.overlay import depth_to_preview

            preview = depth_to_preview(frame.depth)
            buf = io.BytesIO()
            Image.fromarray(preview, mode="RGB").save(buf, format="PNG")
            result["depth_preview_png_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
        elif format not in ("stats", "npy_file"):
            raise ToolError("invalid_arguments", f"Unknown format {format!r}.")
        rec = ctx.services.recorder if ctx.services is not None else None
        if rec is not None and rec.is_recording:
            rec.record_frame(
                frame.camera, depth=frame.depth, meta={"source": "get_depth_map", "frame_id": frame.frame_id}
            )
        return result
    finally:
        frame.release()


def _get_environment_state(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    """Aggregate snapshot combining robot, cameras, AI backends, tasks and memory."""
    svc: Services = ctx.services
    out: dict[str, Any] = {"ts": time.time(), "session_id": ctx.session_id}
    robot = svc.robot_provider() if svc.robot_provider else None
    if robot is None:
        out["robot"] = {"connected": False, "note": "No robot selected."}
    else:
        try:
            state = robot.get_state() if robot.is_connected else None
            caps = robot.get_capabilities()
            out["robot"] = {
                "robot_id": robot.robot_id,
                "name": robot.name,
                "kind": robot.kind,
                "connected": bool(robot.is_connected),
                "estop_latched": bool(getattr(robot, "estop_latched", False)),
                "state": state.to_dict() if state is not None else None,
                "capabilities_summary": caps.summary(),
            }
        except Exception as exc:
            out["robot"] = {"robot_id": getattr(robot, "robot_id", ""), "connected": False, "error": str(exc)}
    if svc.cameras is not None:
        try:
            out["cameras"] = [
                {
                    "camera_id": c.get("camera_id"),
                    "alias": c.get("alias", ""),
                    "kind": c.get("kind"),
                    "connected": c.get("connected"),
                    "enabled": c.get("enabled"),
                    "supports_depth": c.get("supports_depth"),
                    "depth_enabled": _has_depth(c),
                    "positions": _positions(c),
                }
                for c in svc.cameras.list_cameras()
            ]
        except Exception as exc:  # pragma: no cover
            out["cameras"] = {"error": str(exc)}
    if svc.perception is not None:
        try:
            st = svc.perception.status()
            out["perception"] = {
                k: st.get(k)
                for k in ("provider", "model_id", "backend_kind", "available", "loaded", "reason", "is_sam31")
            }
        except Exception as exc:  # pragma: no cover
            out["perception"] = {"error": str(exc)}
    if svc.vla is not None:
        try:
            st = svc.vla.status()
            out["vla"] = {
                k: st.get(k)
                for k in ("backend", "kind", "is_smolvla", "available", "loaded", "reason", "running_execution_id")
            }
        except Exception as exc:  # pragma: no cover
            out["vla"] = {"error": str(exc)}
    if svc.todos is not None:
        try:
            out["tasks"] = {
                "objective": svc.todos.get_objective(),
                "counts": svc.todos.counts(),
                "next_actionable": [{"id": t["id"], "title": t["title"]} for t in svc.todos.next_actionable()[:5]],
            }
        except Exception as exc:  # pragma: no cover
            out["tasks"] = {"error": str(exc)}
    if svc.recorder is not None:
        try:
            out["recording"] = {"active": svc.recorder.is_recording, "episode_id": svc.recorder.active_episode_id}
        except Exception:  # pragma: no cover
            pass
    if svc.monitor is not None:
        try:
            snap = svc.monitor.snapshot()
            out["memory"] = {
                "process_rss_mb": snap.process_rss_mb,
                "system_available_mb": snap.system_available_mb,
                "system_used_percent": snap.system_used_percent,
                "peak_rss_mb": svc.monitor.peak_rss_mb,
            }
        except Exception:  # pragma: no cover
            pass
    if svc.config is not None:
        out["mode"] = svc.config.mode
        out["python_timeout_s"] = svc.config.execution.python_timeout_s
    return out


def _get_force_telemetry(ctx: ToolContext, all_arms: bool = False, **_: Any) -> dict[str, Any]:
    """Return the forces and torques that the robot measures."""
    if all_arms:
        app = getattr(ctx.services, "app", None)
        system = getattr(app, "robot_system", None) if app is not None else None
        if system is not None:
            return {
                "ok": True,
                "robot_system_id": system.robot_id,
                "arms": {arm: {"arm_id": arm, **r.get_measured_telemetry()} for arm, r in system.items()},
            }
    robot = ctx.require_robot()
    try:
        tel = robot.get_measured_telemetry()
    except RobotError as exc:
        raise ToolError(exc.code, exc.message, exc.details) from exc
    except Exception as exc:
        raise ToolError("telemetry_unavailable", f"Force telemetry unavailable: {exc}") from exc
    return {
        "ok": True,
        "robot_id": robot.robot_id,
        "arm_id": getattr(robot, "arm_id", "main"),
        "force_telemetry": tel,
        **tel,
    }


def _check_inter_robot_collision(
    ctx: ToolContext,
    configurations: dict[str, Any] | None = None,
    margin_m: float = 0.005,
) -> dict[str, Any]:
    """Check collisions/clearance between the two arms of a dual-robot system."""
    app = getattr(ctx.services, "app", None)
    system = getattr(app, "robot_system", None) if app is not None else None
    if system is None:
        robot = ctx.require_robot()
        fn = getattr(robot, "check_inter_robot_collision", None)
        if callable(fn):
            return fn(configurations, margin_m=margin_m)
        return {
            "supported": False,
            "collision_free": None,
            "reason": "single-arm system has no inter-robot collision model",
            "inter_robot_collisions": [],
            "min_distance_m": None,
            "checked_arms": [],
        }
    return system.check_inter_robot_collision(configurations, margin_m=margin_m)


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #


def observation_tools() -> list[Tool]:
    """Build the observation tool definitions."""
    no_args = tool_schema()
    return [
        Tool(
            name="get_robot_status",
            category="observation",
            description="Get robot connection status, health, reported limits and TCP support.",
            input_schema=no_args,
            handler=_get_robot_status,
            returns="robot_id, name, kind, connected, estop_latched, health, info, joint_limits_deg, capabilities",
        ),
        Tool(
            name="get_robot_state",
            category="observation",
            description="Get a full robot state snapshot: joint positions (degrees), velocities, gripper opening (%), TCP pose.",
            input_schema=no_args,
            handler=_get_robot_state,
            returns="robot_id, joint_positions_deg, joint_velocities_deg_s, gripper_open_percent, tcp_pose, estop_latched",
        ),
        Tool(
            name="get_joint_positions",
            category="observation",
            description="Get current arm joint positions in degrees and gripper opening percentage.",
            input_schema=no_args,
            handler=_get_joint_positions,
            returns="joint_positions_deg, gripper_open_percent",
            side_effects="None (read-only).",
        ),
        Tool(
            name="get_tcp_pose",
            category="observation",
            description="Get the tool-centre-point pose (position in metres, quaternion [w,x,y,z], Euler angles).",
            input_schema=no_args,
            handler=_get_tcp_pose,
            returns="position_m, quaternion_wxyz, euler_rpy_deg",
        ),
        Tool(
            name="get_camera_list",
            category="observation",
            description=(
                "List the cameras. Read 'positions' before you plan: 'measured' means depth gives positions in metres, 'estimated' "
                "means that they are worked out from colour with an error, 'none' means pixels only. depth_enabled says whether "
                "get_depth_map works now. Names and aliases listed here are what every camera argument accepts."
            ),
            input_schema=no_args,
            handler=_get_camera_list,
            returns="count, cameras[{alias, positions, depth_enabled, resolution, intrinsics, connected, enabled}], realsense_discovery",
        ),
        Tool(
            name="get_camera_intrinsics",
            category="observation",
            description=(
                "Get the lens (focal length and centre in pixels) and the place of a camera in the base frame. Both are null for a "
                "camera whose place nobody has set; then no pixel can be turned into metres."
            ),
            input_schema=tool_schema({"camera": CAMERA}),
            handler=_get_camera_intrinsics,
            returns="camera, intrinsics, camera_pose, positions, depth_supported, depth_enabled",
        ),
        Tool(
            name="get_image",
            category="observation",
            description=(
                "Take a colour picture. Works with every camera. width and height of 0 use the configured size; a camera may give a "
                "smaller picture than asked, so read the returned size before you use pixels. format='jpeg_base64' or 'png_base64' "
                "also embeds the picture."
            ),
            input_schema=tool_schema(
                {
                    "camera": CAMERA,
                    "width": prop(
                        "integer",
                        "Optional capture width in pixels (0 = configured).",
                        minimum=0,
                        maximum=2048,
                        default=0,
                    ),
                    "height": prop(
                        "integer",
                        "Optional capture height in pixels (0 = configured).",
                        minimum=0,
                        maximum=2048,
                        default=0,
                    ),
                    "format": prop(
                        "string",
                        "Output encoding.",
                        enum=["jpeg_file", "jpeg_base64", "png_base64"],
                        default="jpeg_file",
                    ),
                    "quality": prop("integer", "JPEG quality (30-95).", minimum=30, maximum=95, default=85),
                }
            ),
            handler=_get_image,
            returns="saved_path, width, height, frame_id, intrinsics[, image_base64], llm_images",
            side_effects="Renders/captures a frame; writes a JPEG observation file; records frame if an episode is active.",
            exposed_to_sandbox=True,
        ),
        Tool(
            name="get_depth_map",
            category="observation",
            description=(
                "Take a depth map in metres. Only for a camera with depth_enabled in get_camera_list; others return 'unsupported'. "
                "Shiny, black, transparent or very close surfaces leave holes, see valid_fraction. grid_cols and grid_rows return "
                "a small table of distances, null where nothing was measured. To find an object use localize_object, which also "
                "works without depth."
            ),
            input_schema=tool_schema(
                {
                    "camera": CAMERA,
                    "width": prop(
                        "integer", "Optional capture width (0 = configured).", minimum=0, maximum=2048, default=0
                    ),
                    "height": prop(
                        "integer", "Optional capture height (0 = configured).", minimum=0, maximum=2048, default=0
                    ),
                    "format": prop(
                        "string", "Output format.", enum=["stats", "npy_file", "png_base64"], default="stats"
                    ),
                    "grid_cols": prop(
                        "integer",
                        "Optional compact depth-grid columns (0 disables).",
                        minimum=0,
                        maximum=160,
                        default=0,
                    ),
                    "grid_rows": prop(
                        "integer", "Optional compact depth-grid rows (0 disables).", minimum=0, maximum=120, default=0
                    ),
                }
            ),
            handler=_get_depth_map,
            returns="stats{min_m,max_m,median_m,valid_fraction}, depth_resolution, npy_path[, depth_grid{rows,cols,units,values}][, depth_preview_png_base64]",
            side_effects="Renders/captures depth; writes a .npy observation file.",
        ),
        Tool(
            name="get_environment_state",
            category="observation",
            description="Get a combined snapshot of robot(s), cameras, tasks, recording state and memory usage.",
            input_schema=no_args,
            handler=_get_environment_state,
            returns="robot, robots[], robot_system, cameras, tasks, recording, memory, mode",
        ),
        Tool(
            name="get_force_telemetry",
            category="observation",
            description=(
                "Read the forces that the robot measures: force on the fingers (N) and joint torques (N*m). force_source says "
                "whether force is measured ('contact_sensor'), worked out from motor torque ('motor_torque') or missing ('none'). "
                "overload appears only on robots that know their torque limit. No robot reports slip or damage: look for those. "
                "With two arms use robot='left' or 'right', or all_arms=true."
            ),
            input_schema=tool_schema(
                {
                    "all_arms": prop(
                        "boolean", "Return telemetry for every arm of a dual-robot system.", default=False
                    ),
                }
            ),
            handler=_get_force_telemetry,
            returns="force_source, applied_force_n, contact_force_n, grip_strength_n, torque_nm, opening_percent, width_m, overload?",
        ),
        Tool(
            name="check_inter_robot_collision",
            category="observation",
            description=(
                "Dual-robot collision/clearance check between arms in the shared workspace. Optionally "
                "accepts per-arm joint configurations; returns collision_free, inter_robot_collisions and "
                "minimum link-to-link clearance. Single-arm systems report supported=false."
            ),
            input_schema=tool_schema(
                {
                    "configurations": {
                        "type": "object",
                        "additionalProperties": {"type": "object", "additionalProperties": {"type": "number"}},
                        "description": "Optional {arm_id: {joint: degrees}} configuration override (gripper open percent).",
                    },
                    "margin_m": prop(
                        "number",
                        "Desired minimum arm-to-arm clearance in metres.",
                        minimum=0.0,
                        maximum=0.2,
                        default=0.005,
                    ),
                }
            ),
            handler=_check_inter_robot_collision,
            returns="supported, collision_free, inter_robot_collisions[], min_distance_m, within_margin, checked_arms, checked_configurations",
        ),
    ]
