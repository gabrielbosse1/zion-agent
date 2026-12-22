"""Camera manager: discovery, naming, association and RGB-D capture.

Responsibilities:
    * attach simulation cameras when a simulation robot is selected;
    * discover and attach Intel RealSense devices on request (never automatic);
    * let the user rename cameras (alias), associate them with a robot and
      override resolution / FPS / depth / enabled state;
    * resolve friendly names (``overhead``, ``wrist``, alias, camera id) and
      return RGB-D frames with intrinsics and extrinsics;
    * emit ``camera.captured`` events for non-preview captures.

Optional hardware never blocks start-up: if pyrealsense2 or a device is
missing, :meth:`discover` simply reports the reason.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from ..config import AppConfig, CameraOverride
from ..events import Event, EventBus
from .base import CameraError, CameraFrame, CameraSource
from .realsense import RealSenseCameraSource, discover_realsense
from .sim import SimCameraSource

logger = logging.getLogger(__name__)


class CameraManager:
    """Owns all camera sources of the harness.

    Args:
        config: Application config (camera overrides and mode presets).
        event_bus: Optional event bus for ``camera.*`` events.
        session_id: Session id stamped on events.
    """

    def __init__(self, config: AppConfig, event_bus: EventBus | None = None, session_id: str = ""):
        self.config = config
        self.events = event_bus
        self.session_id = session_id
        self._sources: dict[str, CameraSource] = {}
        self._errors: dict[str, str] = {}
        self._lock = threading.RLock()
        self._last_discovery: dict[str, Any] = {"realsense": [], "error": "", "ts": 0.0}

    # -- events ------------------------------------------------------------- #

    def _emit(self, kind: str, data: dict[str, Any], source: str = "cameras") -> None:
        if self.events is not None:
            self.events.publish(Event(kind=kind, data=data, source=source, session_id=self.session_id))

    # -- attachment --------------------------------------------------------- #

    def configure_usb_cameras(self, entries: list[Any], *, rs_module: Any = None) -> dict[str, Any]:
        """Apply the Connected Robot (USB) camera names/ids from Source Setup.

        Each entry supplies a user-facing ``name`` and stable ``camera_id``
        (plus optional ``serial``/depth/resolution overrides).  Existing
        RealSense sources are replaced so renamed/re-id'd cameras take effect
        immediately.  Persisted overrides are updated; connection failures are
        reported per camera and never raise.
        """
        errors: list[str] = []
        added: list[str] = []
        with self._lock:
            for cid in [c for c, s in self._sources.items() if s.kind == "realsense"]:
                src = self._sources.pop(cid)
                try:
                    src.disconnect()
                except Exception:  # pragma: no cover
                    pass
            for raw in entries or []:
                if isinstance(raw, dict):
                    name = str(raw.get("name") or "").strip()
                    cid = str(raw.get("camera_id") or raw.get("id") or "").strip()
                    serial = str(raw.get("serial") or "").strip()
                    robot_id = str(raw.get("robot_id") or raw.get("assigned_arm_id") or raw.get("arm_id") or "").strip()
                    enabled = bool(raw.get("enabled", True))
                    depth = bool(raw.get("depth", True))
                    width = int(raw.get("width") or 0)
                    height = int(raw.get("height") or 0)
                    fps = float(raw.get("fps") or 0.0)
                else:
                    name = str(getattr(raw, "name", "") or "").strip()
                    cid = str(getattr(raw, "camera_id", "") or "").strip()
                    serial = str(getattr(raw, "serial", "") or "").strip()
                    robot_id = str(getattr(raw, "robot_id", "") or "").strip()
                    enabled = bool(getattr(raw, "enabled", True))
                    depth = bool(getattr(raw, "depth", True))
                    width = int(getattr(raw, "width", 0) or 0)
                    height = int(getattr(raw, "height", 0) or 0)
                    fps = float(getattr(raw, "fps", 0.0) or 0.0)
                if not cid:
                    continue
                if not name:
                    name = cid
                if not robot_id and str(self.config.robot).startswith("hardware://"):
                    robot_id = str(self.config.robot)
                if not serial and cid.startswith("realsense:"):
                    suffix = cid.split(":", 1)[1]
                    # Numeric serial ids (e.g. realsense:123456) bind that device;
                    # friendly custom ids (realsense:overhead) leave serial empty.
                    if suffix.isdigit():
                        serial = suffix
                ov = self.config.cameras.overrides.get(cid) or CameraOverride()
                ov.alias = name
                ov.enabled = enabled
                ov.depth = depth
                ov.width = width
                ov.height = height
                ov.fps = fps
                if robot_id:
                    ov.robot_id = robot_id
                elif self.config.robot.startswith("hardware://"):
                    ov.robot_id = self.config.robot
                self.config.cameras.overrides[cid] = ov
                settings = self.config.camera_settings(cid)
                src = RealSenseCameraSource(
                    cid,
                    serial=serial or None,
                    width=settings["width"],
                    height=settings["height"],
                    fps=settings["fps"],
                    depth=bool(depth and settings["depth"]),
                    queue_size=settings["max_frame_queue"],
                    rs_module=rs_module,
                )
                src.alias = name
                src.robot_id = robot_id or (self.config.robot if self.config.robot.startswith("hardware://") else "")
                try:
                    src.connect()
                    self._errors.pop(cid, None)
                except CameraError as exc:
                    self._errors[cid] = exc.message
                    errors.append(f"{name} ({cid}): {exc.message}")
                except Exception as exc:  # pragma: no cover - defensive
                    self._errors[cid] = str(exc)
                    errors.append(f"{name} ({cid}): {exc}")
                self._sources[cid] = src
                added.append(cid)
        return {
            "ok": not errors,
            "added": added,
            "errors": errors,
            "cameras": [c["camera_id"] for c in self.list_cameras() if c.get("kind") == "realsense"],
        }

    def attach_robot(self, robot: Any, engine: Any | None = None) -> None:
        """Attach cameras that belong to the newly selected robot.

        Simulation cameras of any previous simulation are removed and the new
        scene's cameras are added.  RealSense sources are kept (they are
        physical cameras and can be associated with any robot).
        """
        with self._lock:
            for cid in [c for c, s in self._sources.items() if s.kind == "simulation"]:
                src = self._sources.pop(cid)
                try:
                    src.disconnect()
                except Exception:  # pragma: no cover
                    pass
            robot_id = getattr(robot, "robot_id", "") if robot is not None else ""
            if engine is not None:
                scene = engine.scene
                for cam_name in engine.camera_names():
                    settings = self.config.camera_settings(f"sim:{scene}:{cam_name}")
                    src = SimCameraSource(
                        engine,
                        cam_name,
                        scene=scene,
                        robot_id=robot_id,
                        width=settings["width"],
                        height=settings["height"],
                        fps=settings["fps"],
                    )
                    try:
                        src.connect()
                        self._sources[src.camera_id] = src
                        self._errors.pop(src.camera_id, None)
                    except CameraError as exc:
                        self._errors[src.camera_id] = exc.message
            self._apply_overrides_to_sim()

    def _apply_overrides_to_sim(self) -> None:
        """Propagate alias/associations/enabled flags to existing sources."""
        for cid, src in self._sources.items():
            if src.kind != "simulation":
                continue
            settings = self.config.camera_settings(cid)
            src.width, src.height, src.fps = settings["width"], settings["height"], settings["fps"]
            # Restore the default alias before applying an override.
            from .sim import default_sim_alias

            src.alias = default_sim_alias(getattr(src, "camera_name", ""))
            ov = self.config.cameras.overrides.get(cid)
            if ov is not None:
                if ov.alias:
                    src.alias = ov.alias
                if ov.robot_id:
                    src.robot_id = ov.robot_id

    def bind_camera_robots(self, bindings: dict[str, str]) -> None:
        """Associate camera ids with robot ids (sim arms, USB slots) persistently.

        Args:
            bindings: Mapping ``camera_id -> robot_id``.  Existing sources are
                updated immediately; unknown ids are stored as ``CameraOverride``
                entries so future discovery picks them up.
        """
        with self._lock:
            for cid, rid in (bindings or {}).items():
                if not cid or not rid:
                    continue
                src = self._sources.get(cid)
                if src is not None:
                    try:
                        src.robot_id = rid
                    except Exception:  # pragma: no cover
                        pass
                ov = self.config.cameras.overrides.get(cid)
                if ov is None:
                    ov = CameraOverride()
                    self.config.cameras.overrides[cid] = ov
                ov.robot_id = rid

    def cameras_for_robot(self, robot_selector: str | None = None) -> list[dict[str, Any]]:
        """Metadata list filtered to cameras associated with a robot/arm selector."""
        key = str(robot_selector or "").strip().lower()
        items = self.list_cameras()
        if not key:
            return items
        return [
            c
            for c in items
            if key in str(c.get("robot_id") or "").lower() or key == str(c.get("robot_id") or "").lower()
        ]

    def apply_config_settings(self) -> None:
        """Re-apply mode presets and overrides to existing sources (after a mode/config change)."""
        with self._lock:
            self._apply_overrides_to_sim()

    def discover_realsense(self, *, add: bool = True, rs_module: Any = None) -> dict[str, Any]:
        """Discover RealSense devices and optionally register them as sources.

        Returns:
            ``{"devices": [...], "error": str, "added": [camera_ids]}``.
        """
        if not self.config.cameras.realsense_enabled and add:
            return {"devices": [], "error": "RealSense support is disabled in configuration.", "added": []}
        devices, error = discover_realsense(rs_module)
        added: list[str] = []
        with self._lock:
            self._last_discovery = {"realsense": devices, "error": error, "ts": time.time()}
            if add:
                for d in devices:
                    cid = d["camera_id"]
                    if cid in self._sources:
                        continue
                    settings = self.config.camera_settings(cid)
                    src = RealSenseCameraSource(
                        cid,
                        serial=d.get("serial") or None,
                        width=settings["width"],
                        height=settings["height"],
                        fps=settings["fps"],
                        depth=bool(settings["depth"]),
                        queue_size=settings["max_frame_queue"],
                        rs_module=rs_module,
                    )
                    try:
                        src.connect()
                        self._errors.pop(cid, None)
                    except CameraError as exc:
                        self._errors[cid] = exc.message
                        logger.info("RealSense %s could not be started: %s", cid, exc.message)
                    self._sources[cid] = src
                    added.append(cid)
        return {"devices": devices, "error": error, "added": added}

    # -- listing / resolution ----------------------------------------------- #

    def list_cameras(self) -> list[dict[str, Any]]:
        """Metadata for every registered camera (never raises)."""
        out: list[dict[str, Any]] = []
        with self._lock:
            items = list(self._sources.items())
        for cid, src in items:
            settings = self.config.camera_settings(cid)
            try:
                meta = src.info()
            except Exception as exc:  # pragma: no cover - defensive
                meta = {
                    "camera_id": cid,
                    "name": cid,
                    "kind": src.kind,
                    "connected": False,
                    "supports_depth": src.supports_depth,
                    "last_error": str(exc),
                }
            meta.setdefault("camera_id", cid)
            meta["configured"] = {
                "width": settings["width"],
                "height": settings["height"],
                "fps": settings["fps"],
                "depth": settings["depth"],
                "enabled": settings["enabled"],
            }
            meta["enabled"] = bool(settings["enabled"])
            if settings["alias"]:
                meta["alias"] = settings["alias"]
                meta["display_name"] = settings["alias"]
            if settings["robot_id"]:
                meta["robot_id"] = settings["robot_id"]
            if cid in self._errors and not meta.get("connected"):
                meta["last_error"] = self._errors[cid]
            out.append(meta)
        return out

    def resolve(self, name: str) -> str:
        """Resolve a user-facing camera name to a camera id.

        Accepts camera id, raw camera name (``overhead_rgb``), alias
        (``overhead``) or display name; case-insensitive.  Raises
        :class:`CameraError` ``unknown_camera`` with available names.
        """
        key = str(name or "").strip().lower()
        with self._lock:
            sources = dict(self._sources)
        available = sorted(sources)
        if not sources:
            raise CameraError("unknown_camera", "No cameras are available.", {"available": []})
        if key in sources:
            return key
        matches: list[str] = []
        for cid, src in sources.items():
            candidates = {
                cid.lower(),
                str(getattr(src, "camera_name", "")).lower(),
                str(getattr(src, "alias", "")).lower(),
                str(getattr(src, "name", "")).lower(),
                cid.split(":")[-1].lower(),
            }
            if key in candidates:
                matches.append(cid)
        if not matches:
            # Try display names from info().
            for cid, src in sources.items():
                try:
                    dn = str(src.info().get("display_name", "")).lower()
                except Exception:
                    dn = ""
                if key and key == dn:
                    matches.append(cid)
        if not matches:
            raise CameraError(
                "unknown_camera",
                f"Unknown camera {name!r}. Available: {', '.join(available)} "
                "(aliases like 'overhead' or 'wrist' also work in simulation).",
                {"available": available},
            )
        # Prefer enabled cameras, then simulation cameras, then insertion order.
        matches.sort(key=lambda c: (not self.config.camera_settings(c)["enabled"], sources[c].kind != "simulation"))
        return matches[0]

    def get_source(self, camera: str) -> CameraSource:
        """Return the source for a camera name/id (raises ``unknown_camera``)."""
        cid = self.resolve(camera)
        with self._lock:
            return self._sources[cid]

    def get_meta(self, camera: str) -> dict[str, Any]:
        """Metadata for one camera."""
        cid = self.resolve(camera)
        for meta in self.list_cameras():
            if meta["camera_id"] == cid:
                return meta
        raise CameraError("unknown_camera", f"Camera {camera!r} metadata unavailable.")

    # -- capture ------------------------------------------------------------ #

    def capture(
        self,
        camera: str,
        *,
        width: int | None = None,
        height: int | None = None,
        rgb: bool = True,
        depth: bool = False,
        timeout_s: float = 2.0,
        use_configured: bool = True,
        emit_event: bool = True,
        include_pose: bool = True,
    ) -> CameraFrame:
        """Capture an RGB-D frame from a camera.

        Resolution defaults to the camera's configured settings (mode preset
        merged with per-camera override).  Depth is only requested when the
        camera supports it and depth is enabled for that camera.  For
        simulation cameras each call renders a fresh frame at the current
        simulation state.
        """
        src = self.get_source(camera)
        cid = src.camera_id
        settings = self.config.camera_settings(cid)
        w = int(width or settings["width"])
        h = int(height or settings["height"])
        if not settings["enabled"]:
            raise CameraError("disabled", f"Camera {cid} is disabled in configuration.")
        want_depth = bool(depth and src.supports_depth and settings["depth"])
        try:
            frame = src.capture(width=w, height=h, rgb=rgb, depth=want_depth, timeout_s=timeout_s)
        except CameraError:
            raise
        except Exception as exc:
            raise CameraError("capture_failed", f"Capture from {cid} failed: {exc}") from exc
        if not include_pose:
            frame.camera_pose = None
        try:
            frame.extra.setdefault("robot_id", str(getattr(src, "robot_id", "") or ""))
        except Exception:  # pragma: no cover
            pass
        if emit_event:
            meta = frame.metadata(include_intrinsics=True)
            meta.pop("extra", None)
            self._emit("camera.captured", {"camera": cid, "name": camera, **meta})
        return frame

    # -- configuration ------------------------------------------------------ #

    def set_override(self, camera: str, **fields: Any) -> dict[str, Any]:
        """Create/update a per-camera override and return the updated metadata.

        Allowed fields: ``alias``, ``robot_id``, ``enabled``, ``width``,
        ``height``, ``fps``, ``depth``.  Raises ``unknown_camera`` for unknown
        cameras and ``ValueError`` for invalid field names/values.
        """
        cid = self.resolve(camera)
        allowed = {"alias", "robot_id", "enabled", "width", "height", "fps", "depth"}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"Unknown camera override fields: {sorted(bad)}")
        ov = self.config.cameras.overrides.get(cid) or CameraOverride()
        for k, v in fields.items():
            if v is None:
                continue
            if k in ("width", "height"):
                v = int(v)
                if v < 0 or v > 4096:
                    raise ValueError(f"{k} must be between 0 and 4096")
            elif k == "fps":
                v = float(v)
                if v < 0 or v > 120:
                    raise ValueError("fps must be between 0 and 120")
            elif k in ("enabled", "depth"):
                v = bool(v)
            else:
                v = str(v)
            setattr(ov, k, v)
        self.config.cameras.overrides[cid] = ov
        with self._lock:
            src = self._sources.get(cid)
            if src is not None and src.kind == "simulation":
                settings = self.config.camera_settings(cid)
                src.width, src.height, src.fps = settings["width"], settings["height"], settings["fps"]
                src.alias = settings["alias"] or getattr(src, "_default_alias", src.alias)
                if settings["robot_id"]:
                    src.robot_id = settings["robot_id"]
        return self.get_meta(cid)

    def associate_robot(self, camera: str, robot_id: str) -> dict[str, Any]:
        """Associate a camera with a robot id ("" clears the association)."""
        return self.set_override(camera, robot_id=robot_id)

    def close_all(self) -> None:
        """Disconnect and remove every camera source."""
        with self._lock:
            sources = list(self._sources.values())
            self._sources.clear()
            self._errors.clear()
        for src in sources:
            try:
                src.disconnect()
            except Exception:  # pragma: no cover
                logger.exception("Error disconnecting camera %s", src.camera_id)

    @property
    def last_discovery(self) -> dict[str, Any]:
        """Most recent RealSense discovery result."""
        return dict(self._last_discovery)
