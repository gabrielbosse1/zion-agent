"""Perception manager: provider selection, lazy loading, spatial reasoning and events.

Responsibilities:
    * construct the configured provider (``auto``, ``remote``,
      ``local_transformers``, ``local_subprocess``, ``fallback``, ``none``),
    * lazily load/unload model memory on request,
    * run segmentation on a camera frame (RGB + depth in one capture) and
      compute 3-D spatial information for every instance,
    * save a source image and an overlay image to ``data/observations``,
    * emit ``perception.*`` events with bounded payloads,
    * expose provider status for the UI and tools.

``auto`` only ever chooses among **SAM 3.1** backends (remote, local
subprocess, local in-process).  It never silently falls back to the classical
segmentation fallback; that backend must be selected explicitly.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from ..config import AppConfig, PerceptionConfig
from ..events import Event, EventBus
from ..resources import MemoryMonitor
from .base import (
    PerceptionError,
    ProviderStatus,
    SegmentationProvider,
    SegmentationResponse,
)
from .colour_only import estimate_on_surface
from .fallback import FallbackColorSegmenter
from .mock import MockSegmentationProvider, UnavailableSegmentationProvider
from .overlay import render_overlay
from .remote import SAM31_MODEL_ID, RemoteSegmentationProvider
from .sam31 import LocalSam31ServerProvider, Sam31LocalProvider, resolve_python_for_ai
from .spatial import NO_DEPTH_IN_MASK, compute_spatial

logger = logging.getLogger(__name__)

PROVIDER_NAMES = ("auto", "remote", "local_transformers", "local_subprocess", "fallback", "none", "mock")


class ChainSegmentationProvider(SegmentationProvider):
    """Ordered chain of SAM 3.1 backends tried in sequence (``auto`` mode).

    Only SAM 3.1 backends are chained.  The first available / successful one
    is reported truthfully in the response (``name``, ``model_id``,
    ``backend_kind``), so it is always clear whether inference ran remotely, in
    a local subprocess, or in-process.
    """

    name = "sam31_auto"
    model_id = SAM31_MODEL_ID
    is_sam31 = True

    def __init__(self, providers: list[SegmentationProvider]):
        self.providers = providers
        self._last_used: SegmentationProvider | None = None

    @property
    def backend_kind(self) -> str:  # type: ignore[override]
        if self._last_used is not None:
            return self._last_used.backend_kind
        for p in self.providers:
            if p.status().available:
                return p.backend_kind
        return "unavailable"

    @property
    def is_loaded(self) -> bool:
        return any(p.is_loaded for p in self.providers)

    def load(self, *, force: bool = False) -> None:
        errors: list[str] = []
        for p in self.providers:
            try:
                p.load(force=force)
                self._last_used = p
                self.model_id = p.model_id
                return
            except PerceptionError as exc:
                errors.append(f"{p.name}: {exc.message}")
        raise PerceptionError(
            "unavailable", "No SAM 3.1 backend could be loaded: " + " | ".join(errors) or "no backends configured"
        )

    def unload(self) -> None:
        for p in self.providers:
            try:
                p.unload()
            except Exception:  # pragma: no cover
                pass
        self._last_used = None

    def status(self) -> ProviderStatus:
        cands: list[ProviderStatus] = []
        for p in self.providers:
            try:
                cands.append(p.status())
            except Exception as exc:  # pragma: no cover
                cands.append(
                    ProviderStatus(
                        name=p.name,
                        model_id=p.model_id,
                        backend_kind=p.backend_kind,
                        available=False,
                        loaded=False,
                        reason=str(exc),
                    )
                )
        chosen = next((s for s in cands if s.available), None)
        reasons = "; ".join(f"{s.name}: {s.reason or ('available' if s.available else 'unavailable')}" for s in cands)
        if chosen is not None:
            return ProviderStatus(
                name=self.name,
                model_id=chosen.model_id,
                backend_kind=chosen.backend_kind,
                available=True,
                loaded=any(s.loaded for s in cands),
                reason=f"auto-selected {chosen.name}: {chosen.reason}",
                memory_mb_estimate=chosen.memory_mb_estimate,
                last_latency_ms=chosen.last_latency_ms,
                details={"selected": chosen.name, "candidates": [s.to_dict() for s in cands]},
            )
        return ProviderStatus(
            name=self.name,
            model_id=self.model_id,
            backend_kind="unavailable",
            available=False,
            loaded=False,
            reason="No SAM 3.1 backend available. " + reasons,
            details={"selected": None, "candidates": [s.to_dict() for s in cands]},
        )

    def segment(self, image_rgb: np.ndarray, prompts: list[str], **kwargs: Any) -> SegmentationResponse:
        errors: list[str] = []
        for p in self.providers:
            try:
                st = p.status()
                if not st.available and not p.is_loaded:
                    errors.append(f"{p.name}: {st.reason}")
                    continue
                resp = p.segment(image_rgb, prompts, **kwargs)
                self._last_used = p
                self.model_id = resp.model_id
                return resp
            except PerceptionError as exc:
                errors.append(f"{p.name}: {exc.message}")
                continue
        raise PerceptionError("unavailable", "No SAM 3.1 backend could segment the image: " + " | ".join(errors))


class PerceptionManager:
    """Owns the active segmentation provider and the end-to-end segmentation flow.

    Args:
        config: Application config (``config.perception`` is used).
        monitor: Memory monitor passed to local providers for resource checks.
        event_bus: Optional event bus for ``perception.*`` events.
        session_id: Session id stamped on events.
        data_dir: Directory where observation/overlay images are saved.
    """

    def __init__(
        self,
        config: AppConfig,
        monitor: MemoryMonitor | None = None,
        event_bus: EventBus | None = None,
        session_id: str = "",
        data_dir: str | Path = "data",
    ):
        self.config = config
        self.cfg: PerceptionConfig = config.perception
        self.monitor = monitor or MemoryMonitor()
        self.events = event_bus
        self.session_id = session_id
        self.data_dir = Path(data_dir)
        self.observations_dir = self.data_dir / "observations"
        self._lock = threading.RLock()
        self._provider: SegmentationProvider = self._build_provider(self.cfg.provider)
        self._last_result: dict[str, Any] | None = None
        self._last_overlay_path: str | None = None
        # Camera, where objects were in its picture, and from where it was taken; see ``pair_cameras``
        self.earlier_views: deque[tuple[str, list[dict[str, Any]], dict[str, Any]]] = deque(maxlen=12)
        self._segment_lock = threading.Lock()  # one inference at a time

    def clear_last_result(self, *, reason: str = "") -> None:
        """Forget the cached last segmentation result/overlay (stale after scene changes/resets)."""
        self.earlier_views.clear()
        with self._lock:
            self._last_result = None
            self._last_overlay_path = None
            # Files on disk stay intact for episodes/attempt bundles; they are simply no
            # longer served as the current simulation's latest overlay.

    # -- events ------------------------------------------------------------- #

    def _emit(self, kind: str, data: dict[str, Any], source: str = "perception") -> None:
        if self.events is not None:
            self.events.publish(Event(kind=kind, data=data, source=source, session_id=self.session_id))

    # -- provider construction ---------------------------------------------- #

    def _build_provider(self, name: str) -> SegmentationProvider:
        cfg = self.cfg
        name = (name or "none").lower()
        if name == "none":
            return UnavailableSegmentationProvider("Segmentation is disabled (provider='none').")
        if name == "mock":
            return MockSegmentationProvider()
        if name == "fallback":
            return FallbackColorSegmenter(max_regions=max(1, int(cfg.max_masks)))
        if name == "remote":
            token = None
            return RemoteSegmentationProvider(cfg.remote_url, timeout_s=cfg.remote_timeout_s, token=token)
        if name == "local_transformers":
            return Sam31LocalProvider(
                cfg.local_model_dir,
                dtype=cfg.local_dtype,
                num_threads=cfg.local_num_threads,
                required_free_ram_mb=cfg.required_free_ram_mb,
                allow_low_memory=cfg.allow_low_memory,
                monitor=self.monitor,
                device=cfg.local_device,
            )
        if name == "local_subprocess":
            return LocalSam31ServerProvider(
                cfg.local_model_dir,
                dtype=cfg.local_dtype,
                threads=cfg.local_num_threads,
                device=cfg.local_device,
                request_timeout_s=cfg.local_timeout_s,
                log_path=self.data_dir / "logs" / "sam_server.log",
            )
        if name == "auto":
            chain: list[SegmentationProvider] = []
            if cfg.remote_url:
                chain.append(RemoteSegmentationProvider(cfg.remote_url, timeout_s=cfg.remote_timeout_s))
            sub = LocalSam31ServerProvider(
                cfg.local_model_dir,
                dtype=cfg.local_dtype,
                threads=cfg.local_num_threads,
                device=cfg.local_device,
                request_timeout_s=cfg.local_timeout_s,
                log_path=self.data_dir / "logs" / "sam_server.log",
            )
            chain.append(sub)
            if resolve_python_for_ai() and _has_ai_stack_here():
                chain.append(
                    Sam31LocalProvider(
                        cfg.local_model_dir,
                        dtype=cfg.local_dtype,
                        num_threads=cfg.local_num_threads,
                        required_free_ram_mb=cfg.required_free_ram_mb,
                        allow_low_memory=cfg.allow_low_memory,
                        monitor=self.monitor,
                        device=cfg.local_device,
                    )
                )
            return ChainSegmentationProvider(chain)
        raise PerceptionError("invalid_arguments", f"Unknown perception provider {name!r}. Valid: {PROVIDER_NAMES}")

    @property
    def provider(self) -> SegmentationProvider:
        """The active provider instance."""
        return self._provider

    @property
    def provider_name(self) -> str:
        """Configured provider name."""
        return self.cfg.provider

    def set_provider(self, name: str) -> dict[str, Any]:
        """Switch provider (unloads the previous one) and return the new status."""
        name = (name or "none").lower()
        if name not in PROVIDER_NAMES:
            raise PerceptionError("invalid_arguments", f"Unknown perception provider {name!r}. Valid: {PROVIDER_NAMES}")
        with self._lock:
            try:
                self._provider.unload()
            except Exception:  # pragma: no cover
                logger.exception("Error unloading previous perception provider")
            self.cfg.provider = name
            self._provider = self._build_provider(name)
            self._last_result = None
            self._last_overlay_path = None
        status = self.status()
        self._emit("perception.provider_changed", {"provider": name, "status": status})
        return status

    def use_provider(self, provider: SegmentationProvider) -> None:
        """Adopt an already constructed provider, e.g. one model shared by several scenes."""
        with self._lock:
            if provider is not self._provider:
                self._provider.unload()
            self._provider = provider
            self._last_result = None
            self._last_overlay_path = None

    # -- status / lifecycle ------------------------------------------------- #

    def status(self) -> dict[str, Any]:
        """Provider status dict for UI/tools (never raises)."""
        try:
            st: ProviderStatus = self._provider.status()
        except Exception as exc:  # pragma: no cover - defensive
            st = ProviderStatus(
                name="error",
                model_id="unknown",
                backend_kind="error",
                available=False,
                loaded=False,
                reason=f"status check failed: {exc}",
                last_error=str(exc),
            )
        d = st.to_dict()
        d["configured_provider"] = self.cfg.provider
        d["is_sam31"] = bool(getattr(self._provider, "is_sam31", False))
        d["last_overlay_path"] = self._last_overlay_path
        return d

    def load(self, *, force: bool = False) -> dict[str, Any]:
        """Load the active provider (may raise ``PerceptionError``)."""
        self._provider.load(force=force)
        return self.status()

    def unload(self) -> dict[str, Any]:
        """Unload the active provider and release memory."""
        self._provider.unload()
        return self.status()

    def close(self) -> None:
        """Unload provider and terminate any local server process."""
        try:
            self._provider.unload()
        except Exception:  # pragma: no cover
            pass

    # -- segmentation ------------------------------------------------------- #

    def segment_rgb(
        self,
        image_rgb: np.ndarray,
        prompts: list[str] | str,
        *,
        box_threshold: float | None = None,
        mask_threshold: float | None = None,
        max_masks: int | None = None,
        timeout_s: float | None = None,
    ) -> SegmentationResponse:
        """Run the active provider on an RGB array (no depth/spatial)."""
        prompt_list = _normalize_prompts(prompts)
        with self._segment_lock:
            return self._provider.segment(
                image_rgb,
                prompt_list,
                box_threshold=float(self.cfg.box_threshold if box_threshold is None else box_threshold),
                mask_threshold=float(self.cfg.mask_threshold if mask_threshold is None else mask_threshold),
                max_masks=int(self.cfg.max_masks if max_masks is None else max_masks),
                timeout_s=timeout_s,
            )

    def segment(
        self,
        cameras: Any,
        camera: str,
        prompts: list[str] | str,
        *,
        box_threshold: float | None = None,
        mask_threshold: float | None = None,
        max_masks: int | None = None,
        compute_spatial_info: bool = True,
        save_overlay: bool = True,
        save_source: bool = True,
        timeout_s: float | None = None,
        include_rle: bool = True,
        surface_z_m: float | None = None,
    ) -> dict[str, Any]:
        """Capture a camera frame, segment it, compute spatial info and save images.

        Args:
            cameras: :class:`~zion_agent.cameras.manager.CameraManager`.
            camera: Camera id/alias (e.g. ``"overhead"``).
            prompts: Text prompt or list of prompts (SAM 3.1 open-vocabulary).
            box_threshold / mask_threshold / max_masks: Override config defaults.
            compute_spatial_info: Capture depth and compute 3-D per instance.
            save_overlay / save_source: Save JPEGs under ``data/observations``.
            timeout_s: Request timeout passed to the provider.
            include_rle: Include RLE masks in the returned dict.
            surface_z_m: Height of the surface the objects stand on, for a camera without depth.
                Default is the height of the table.

        Returns:
            JSON-serialisable result dict with provider metadata, instances,
            spatial info and saved image paths.

        Raises:
            CameraError: capture failed.
            PerceptionError: provider unavailable / inference failed.
        """
        prompt_list = _normalize_prompts(prompts)
        box_t = float(self.cfg.box_threshold if box_threshold is None else box_threshold)
        mask_t = float(self.cfg.mask_threshold if mask_threshold is None else mask_threshold)
        max_m = int(self.cfg.max_masks if max_masks is None else max_masks)
        if not (0.0 <= box_t <= 1.0 and 0.0 <= mask_t <= 1.0):
            raise PerceptionError("invalid_arguments", "box_threshold and mask_threshold must be in [0, 1].")
        request_id = "seg_" + uuid.uuid4().hex[:10]
        t0 = time.time()
        self._emit(
            "perception.request",
            {"request_id": request_id, "camera": camera, "prompts": prompt_list, "provider": self.cfg.provider},
        )
        frame = cameras.capture(camera, rgb=True, depth=bool(compute_spatial_info), emit_event=False)
        try:
            rgb = frame.rgb
            if rgb is None:
                raise PerceptionError("inference_failed", "Camera frame has no RGB image.")
            h, w = rgb.shape[:2]
            with self._segment_lock:
                response: SegmentationResponse = self._provider.segment(
                    rgb,
                    prompt_list,
                    box_threshold=box_t,
                    mask_threshold=mask_t,
                    max_masks=max_m,
                    timeout_s=timeout_s,
                )
            spatial_available = False
            depth_available = frame.depth is not None
            pose_available = bool(frame.camera_pose)
            spatial_note = ""
            view: dict[str, Any] | None = None
            lowest_grasp = self.config.safety.table_safety_z_m + 0.001
            surface = self.cfg.table_height_m if surface_z_m is None else float(surface_z_m)
            if compute_spatial_info:
                if frame.intrinsics and pose_available:
                    view = frame.view()
                if not depth_available and view is not None:
                    estimate_on_surface(response.instances, view, surface, lowest_grasp)
                    spatial_available = True
                    spatial_note = (
                        "This camera has no depth. Positions are estimates for objects that stand on a surface at "
                        f"z = {surface:.3f} m; position_error_m says how far off they can be. The height of an "
                        "object is not measured: pass second_camera to measure it, or surface_z_m when the object "
                        "stands on something else. They are wrong for an object in the gripper."
                    )
                elif not depth_available:
                    spatial_note = (
                        "This camera has no depth and its place is not known, so there are only 2D masks and pixels: "
                        "no position, size or distance in metres. Do not guess them. Use another camera, or ask the "
                        "person to set the place of this one on the Cameras screen. Until then move in steps of at "
                        "most 0.02 m and take a new image after each one."
                    )
                elif not frame.intrinsics:
                    spatial_note = (
                        "Camera intrinsics are unavailable; returning 2D masks, bboxes and pixel centroids only "
                        "(no 3D spatial info or grasp suggestion)."
                    )
                else:
                    compute_spatial(
                        response.instances,
                        frame.depth,
                        frame.intrinsics,
                        frame.camera_pose,
                        lowest_grasp_z_m=lowest_grasp,
                    )
                    spatial_available = True
                    if not pose_available:
                        spatial_note = (
                            "Camera extrinsics (camera_pose) are unavailable; spatial info is in the camera optical "
                            "frame only (no world/base-frame coordinates, extent, surface normal or grasp pose)."
                        )
                    # Shiny, black and very close objects are holes in a depth map.
                    holes = [i for i in response.instances if (i.spatial or {}).get("reason") == NO_DEPTH_IN_MASK]
                    if holes and view is not None:
                        estimate_on_surface(holes, view, surface, lowest_grasp)
                        spatial_note = (
                            f"The camera measured no depth on {len(holes)} of {len(response.instances)} objects, for "
                            "example because they shine or are too close. Those marked estimated are taken to stand on "
                            f"a surface at z = {surface:.3f} m; position_error_m says how far off they can be. They "
                            "are wrong for an object in the gripper. Look from another place to measure them."
                        )
                    elif holes:
                        spatial_note += (
                            f" No depth was measured on {len(holes)} of {len(response.instances)} objects, so they "
                            "have no position. Look from another place."
                        )
            self.observations_dir.mkdir(parents=True, exist_ok=True)
            overlay_path: str | None = None
            source_path: str | None = None
            if save_source:
                source_path = str(self.observations_dir / f"{request_id}_source.jpg")
                _save_jpeg(rgb, source_path, quality=90)
            if save_overlay:
                overlay = render_overlay(rgb, response.instances)
                overlay_path = str(self.observations_dir / f"{request_id}_overlay.jpg")
                _save_jpeg(overlay, overlay_path, quality=90)
            result = response.to_dict(include_rle=include_rle, include_spatial=True)
            result.update(
                {
                    "request_id": request_id,
                    "camera": frame.camera,
                    "camera_frame_id": frame.frame_id,
                    "camera_name": camera,
                    "overlay_path": overlay_path,
                    "source_image_path": source_path,
                    "spatial_available": spatial_available,
                    "world_spatial_available": bool(spatial_available and pose_available),
                    "depth_available": depth_available,
                    "spatial_note": spatial_note.strip(),
                    "thresholds": {"box_threshold": box_t, "mask_threshold": mask_t, "max_masks": max_m},
                    "timestamp": t0,
                    "duration_ms": round((time.time() - t0) * 1000.0, 2),
                    "sim_generation": frame.extra.get("sim_generation"),
                    "sim_scene": frame.extra.get("sim_scene"),
                }
            )
            if view is not None:
                result.update(view=view, surface_z_m=surface)
            kept = response.to_dict(include_rle=False, include_spatial=True)
            kept.update(
                {
                    "label": "fallback" if response.backend_kind == "fallback" else "sam31",
                    "request_id": request_id,
                    "overlay_path": overlay_path,
                    "source_image_path": source_path,
                    "camera": frame.camera,
                    "camera_name": camera,
                    "sim_generation": frame.extra.get("sim_generation"),
                    "sim_scene": frame.extra.get("sim_scene"),
                }
            )
            self._last_result = kept
            self._last_overlay_path = overlay_path
            self._emit(
                "perception.result",
                {
                    "request_id": request_id,
                    "provider": response.provider,
                    "model_id": response.model_id,
                    "backend_kind": response.backend_kind,
                    "prompts": prompt_list,
                    "instance_count": response.instance_count,
                    "latency_ms": round(response.latency_ms, 2),
                    "camera": frame.camera,
                    "overlay_path": overlay_path,
                    "spatial_available": spatial_available,
                    "labels": [i.label for i in response.instances[:8]],
                    "scores": [round(i.score, 3) for i in response.instances[:8]],
                },
            )
            return result
        except PerceptionError as exc:
            self._emit(
                "perception.error",
                {
                    "request_id": request_id,
                    "prompts": prompt_list,
                    "camera": camera,
                    "provider": self.cfg.provider,
                    "error": exc.to_dict(),
                },
            )
            raise
        finally:
            frame.release()

    # -- last result -------------------------------------------------------- #

    def last_result(self) -> dict[str, Any] | None:
        """Metadata of the most recent successful segmentation (no RLE masks)."""
        return json.loads(json.dumps(self._last_result)) if self._last_result is not None else None

    @property
    def last_overlay_path(self) -> str | None:
        """Path of the most recent overlay JPEG (or None)."""
        return self._last_overlay_path


def _normalize_prompts(prompts: list[str] | str) -> list[str]:
    if isinstance(prompts, str):
        prompts = [prompts]
    if not isinstance(prompts, (list, tuple)) or not prompts:
        raise PerceptionError("invalid_arguments", "prompts must be a non-empty string or list of strings.")
    out = [str(p).strip() for p in prompts]
    if any(not p for p in out):
        raise PerceptionError("invalid_arguments", "prompts must not contain empty strings.")
    return out


def _save_jpeg(rgb: np.ndarray, path: str, quality: int = 90) -> None:
    from PIL import Image

    Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8), mode="RGB").save(
        path, format="JPEG", quality=int(quality)
    )


def _has_ai_stack_here() -> bool:
    import importlib.util

    try:
        return all(importlib.util.find_spec(p) is not None for p in ("torch", "transformers"))
    except (ImportError, ValueError):
        return False
