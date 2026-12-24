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
import re
import threading
import time
from dataclasses import fields as dc_fields
from typing import Any, Callable

from ..config import AppConfig, CameraOverride, CameraSetupEntry
from ..events import Event, EventBus
from ..lerobot_bridge.client import LeRobotWorker, WorkerError, shared_worker
from .base import CameraError, CameraFrame, CameraSource
from .lerobot import LeRobotCameraSource
from .placement import fit_to_size, hand_moved, place_camera, pose_on_hand
from .realsense import RealSenseCameraSource, discover_realsense
from .sim import SimCameraSource
from .video import VIDEO_TYPES, VideoCameraSource, find_usb_cameras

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
        self.lerobot_worker: LeRobotWorker | None = None  # replaced in tests
        self.cv2_module: Any = None  # replaced in tests
        #: Gives the pose of the hand that carries a camera, or None when nothing measured it.
        self.hand_pose: Callable[[str], dict[str, Any] | None] = lambda camera_id: None
        self._sources: dict[str, CameraSource] = {}
        self._errors: dict[str, str] = {}
        self._opened_with: dict[str, tuple[str, dict[str, Any]]] = {}
        self._lock = threading.RLock()
        self._last_discovery: dict[str, Any] = {"realsense": [], "error": "", "ts": 0.0}

    # -- events ------------------------------------------------------------- #

    def _emit(self, kind: str, data: dict[str, Any], source: str = "cameras") -> None:
        if self.events is not None:
            self.events.publish(Event(kind=kind, data=data, source=source, session_id=self.session_id))

    # -- attachment --------------------------------------------------------- #

    def configure_usb_cameras(self, entries: list[Any], *, rs_module: Any = None) -> dict[str, Any]:
        """Replace every physical camera with the configured ones and open each once.

        Args:
            entries: :class:`CameraSetupEntry` rows, or dicts with the same fields.

        Returns:
            ``{"ok", "added", "errors", "cameras"}``. A camera that does not open is reported and kept.
        """
        fields = {f.name for f in dc_fields(CameraSetupEntry)}
        rows = [
            r if isinstance(r, CameraSetupEntry) else CameraSetupEntry(**{k: v for k, v in r.items() if k in fields})
            for r in entries or []
        ]
        with self._lock:
            old = [self._sources.pop(c) for c, s in list(self._sources.items()) if s.kind != "simulation"]
        for source in old:
            source.disconnect()
        added = [self._add_physical(row, rs_module) for row in rows if row.camera_id]
        errors = []
        for source in added:
            if not self.config.camera_settings(source.camera_id)["enabled"]:
                continue  # turned off: leave the device to other programs
            # Opening takes seconds, so the lock is free and the interface keeps running.
            error = self._open(source)
            if error:
                errors.append(f"{source.info().get('display_name') or source.camera_id}: {error}")
        return {
            "ok": not errors,
            "added": [s.camera_id for s in added],
            "errors": errors,
            "cameras": [c["camera_id"] for c in self.list_cameras() if c.get("kind") != "simulation"],
        }

    def _add_physical(self, row: CameraSetupEntry, rs_module: Any = None) -> CameraSource:
        """Store the settings of one physical camera and register its source, not opened yet."""
        cid, name = row.camera_id, row.name or row.camera_id
        hardware = str(self.config.robot).startswith("hardware://")
        robot_id = row.robot_id or (self.config.robot if hardware else "")
        with self._lock:
            ov = self.config.cameras.overrides.setdefault(cid, CameraOverride())
            ov.alias, ov.enabled, ov.depth = name, bool(row.enabled), bool(row.depth)
            ov.width, ov.height, ov.fps = int(row.width or 0), int(row.height or 0), float(row.fps or 0.0)
            ov.robot_id = robot_id or ov.robot_id
            settings = self.config.camera_settings(cid)
            options = dict(row.options)
            if row.type == "intelrealsense" or "use_depth" in options:
                options["use_depth"] = bool(row.depth)  # one switch, whatever the camera type calls it
            turned = (row.type, {**options, "serial": row.serial})
            if self._opened_with.setdefault(cid, turned) != turned:
                ov.placement = {}  # another device, or the picture is turned
                self._opened_with[cid] = turned
            source: Any
            if row.type == "realsense":
                serial = row.serial
                suffix = cid.removeprefix("realsense:")
                # realsense:123456 names a device; realsense:overhead is only a name.
                if not serial and suffix != cid and suffix.isdigit():
                    serial = suffix
                source = RealSenseCameraSource(
                    cid,
                    serial=serial or None,
                    width=settings["width"],
                    height=settings["height"],
                    fps=settings["fps"],
                    depth=bool(settings["depth"]),
                    queue_size=settings["max_frame_queue"],
                    rs_module=rs_module,
                )
            elif row.type in VIDEO_TYPES:
                source = VideoCameraSource(
                    cid,
                    camera_type=row.type,
                    options=row.options,
                    width=ov.width,
                    height=ov.height,
                    fps=ov.fps,
                    idle_close_s=self.config.cameras.idle_close_s,
                    open_timeout_s=self.config.cameras.open_timeout_s,
                    cv2_module=self.cv2_module,
                )
            else:
                # Without an explicit size the device keeps its own, since LeRobot refuses others.
                size = {"width": ov.width, "height": ov.height, "fps": int(ov.fps)}
                source = LeRobotCameraSource(
                    cid,
                    camera_type=row.type,
                    options={**{k: v for k, v in size.items() if v}, **options},
                    worker=self._lerobot(),
                    idle_close_s=self.config.cameras.idle_close_s,
                    open_timeout_s=self.config.cameras.open_timeout_s,
                )
            source.alias, source.robot_id = name, robot_id
            self._sources[cid] = source
        return source

    def _open(self, source: CameraSource) -> str:
        """Open a source and return why it failed, or an empty string."""
        try:
            source.connect()
        except Exception as exc:
            message = exc.message if isinstance(exc, CameraError) else f"{type(exc).__name__}: {exc}"
            self._errors[source.camera_id] = message
            return message
        self._errors.pop(source.camera_id, None)
        return ""

    def _lerobot(self) -> LeRobotWorker:
        return self.lerobot_worker or shared_worker(self.config)

    def discover(self, *, rs_module: Any = None) -> dict[str, Any]:
        """Search for cameras of every type, without adding them.

        Returns:
            ``cameras``: rows for :meth:`configure_usb_cameras` plus ``detail``. ``problems``: why a kind
            of camera could not be searched.
        """
        cameras: list[dict[str, Any]] = []
        devices, error = discover_realsense(rs_module)
        problems = [error] if error and not devices else []
        for d in devices:
            detail = f"serial {d['serial']}, USB {d['usb_type']}"
            cameras.append(
                {"type": "realsense", "camera_id": d["camera_id"], "name": d["name"], "serial": d["serial"]}
                | {"options": {}, "depth": True, "detail": detail}
            )
        try:
            for usb in find_usb_cameras(self.cv2_module):
                slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", usb["serial"])
                cameras.append(
                    {"type": "usb", "camera_id": f"usb:{slug}", "name": usb["name"], "serial": usb["serial"]}
                    | {"options": {"device": usb["device"]}, "depth": False, "detail": usb["detail"]}
                )
        except CameraError as exc:
            problems.append(exc.message)
        known = {c["serial"] for c in cameras}
        worker = self._lerobot()
        try:
            found = worker.call("camera_find", timeout_s=60.0)
        except WorkerError as exc:
            if exc.code == "lerobot_missing" and not worker.python:  # only its own camera types need LeRobot
                return {"cameras": cameras, "problems": problems}
            return {"cameras": cameras, "problems": [*problems, exc.message]}
        for c in found["cameras"]:
            if c["serial"] in known:
                continue
            depth = c["type"] == "intelrealsense"
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", c["serial"])
            size = "x".join(str(v) for v in c["size"] if v)
            cameras.append(
                {"type": c["type"], "camera_id": f"{c['type']}:{slug}", "name": c["name"], "serial": c["serial"]}
                | {"options": {**c["options"], **({"use_depth": True} if depth else {})}, "depth": depth}
                | {"detail": size}
            )
        problems += [f"{name}: {why}" for name, why in found["problems"].items()]
        return {"cameras": cameras, "problems": problems}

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
            placement = settings["placement"]
            if placement and not meta.get("camera_pose"):
                w, h = meta.get("width") or 0, meta.get("height") or 0
                lens = fit_to_size(placement, w, h) if w and h else placement["intrinsics"]
                if lens is not None:
                    meta["intrinsics"] = meta.get("intrinsics") or lens
                    if placement.get("mount") == "arm":
                        meta["mount"] = "arm"  # it moves, so only a picture has a place
                    else:
                        meta["camera_pose"] = placement["camera_pose"]
                    meta["placement_error_m"] = placement["error_m"]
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
            # Some scenes call it "cam_overhead" and others "overhead_rgb".
            candidates |= {c.removeprefix("cam_") for c in candidates}
            if key in candidates or key.removeprefix("cam_") in candidates:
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
                "(aliases like 'overhead' or 'wrist' also work).",
                {"available": available},
            )
        # Prefer enabled cameras, then simulation cameras, then insertion order.
        matches.sort(key=lambda c: (not self.config.camera_settings(c)["enabled"], sources[c].kind != "simulation"))
        return matches[0]

    def default_camera(self) -> str:
        """The camera to use when none is named: ``overhead``, else a fixed one, else any that is enabled."""
        with self._lock:
            sources = list(self._sources.items())
        names = {
            cid: str(self.config.camera_settings(cid)["alias"] or getattr(source, "alias", "") or cid)
            for cid, source in sources
            if self.config.camera_settings(cid)["enabled"]
        }
        if not names:
            raise CameraError("unknown_camera", "No camera is enabled.", {"available": [c for c, _ in sources]})
        return min(names.values(), key=lambda name: (name.lower() != "overhead", "wrist" in name.lower()))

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
        timeout_s: float | None = None,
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
        wait_s = self.config.cameras.capture_timeout_s if timeout_s is None else timeout_s
        placement = settings["placement"]
        on_arm = include_pose and placement.get("mount") == "arm"
        before = self.hand_pose(cid) if on_arm else None
        try:
            frame = src.capture(width=w, height=h, rgb=rgb, depth=want_depth, timeout_s=wait_s)
        except CameraError:
            raise
        except Exception as exc:
            raise CameraError("capture_failed", f"Capture from {cid} failed: {exc}") from exc
        if on_arm:
            after = self.hand_pose(cid) if before else None
            hand = after if before and after and not hand_moved(before, after) else None
            # Without a place, a picture gives no positions. A wrong place would give wrong ones.
            place = pose_on_hand(placement["camera_pose"], hand) if hand else None
            placement = {**placement, "camera_pose": place}
        self._apply_placement(frame, placement)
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

    @staticmethod
    def _apply_placement(frame: CameraFrame, placement: dict[str, Any]) -> None:
        """Add the place that the person set to a picture of a camera that does not know it."""
        if not placement or frame.camera_pose:
            return
        lens = fit_to_size(placement, frame.width, frame.height)
        if lens is None:
            return
        frame.intrinsics = frame.intrinsics or lens
        if placement["camera_pose"] is None:
            return
        frame.camera_pose = dict(placement["camera_pose"])
        frame.extra["placement_error_m"] = placement["error_m"]

    def set_placement(
        self, camera: str, points: list[dict[str, Any]], size: tuple[int, int], *, on_arm: bool = False
    ) -> dict[str, Any]:
        """Work out and keep where a camera stands. No points forget it. See :func:`place_camera`."""
        cid = self.resolve(camera)
        ov = self.config.cameras.overrides.setdefault(cid, CameraOverride())
        lens = self.get_meta(cid).get("intrinsics") if points else None
        ov.placement = place_camera(points, *size, intrinsics=lens, on_arm=on_arm) if points else {}
        return ov.placement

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
        if fields.get("enabled") and src is not None and not src.connected:
            self._open(src)  # it was left closed while it was turned off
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
