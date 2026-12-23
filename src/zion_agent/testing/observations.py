"""Multimodal observation inspection for the LLM point of view.

Records the **actual** observation outputs and file references produced by tool
executions in a session (no separate scene reconstruction, no fabricated depth
or poses).  Inspection endpoints can then return:

* original camera images (as saved by the tool),
* segmentation results, individual mask metadata and rendered mask/composite
  PNGs derived strictly from the recorded RLE masks,
* annotated overlay images saved by the tool,
* depth maps with real units/scale/validity/intrinsics/alignment metadata and
  colourised previews derived from the saved ``.npy`` array,
* point-cloud samples deprojected from the recorded depth + intrinsics + camera
  extrinsics when available (never invented when missing),
* robot state, TCP/end-effector geometry, IK/collision/motion outputs and
  Code-as-Policy traces (kept in the session record and exposed via the API).

Anything derived for display (mask composite, depth colour preview, point-cloud
sampling) is explicitly labelled as derived in the returned metadata.
"""

from __future__ import annotations

import copy
import io
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np


class ObservationError(Exception):
    """Structured observation-inspection error."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class ObservationInspector:
    """Stores and serves actual multimodal observations captured during sessions."""

    def __init__(self, data_dir: str | Path, event_bus: Any = None):
        self.data_dir = Path(data_dir)
        self.events = event_bus
        self._lock = threading.RLock()
        self._records: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []

    # ------------------------------------------------------------------ #
    # Registration
    # ------------------------------------------------------------------ #

    def register(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Register one observation derived from a tool result (exact data kept)."""
        obs_id = str(payload.get("observation_id") or f"obs_{len(self._order)}_{int(time.time() * 1000)}")
        data = copy.deepcopy(payload.get("result_data") or {})
        tool = str(payload.get("tool") or "")
        camera = data.get("camera") or data.get("camera_name") or payload.get("camera") or ""
        ts = data.get("ts") or data.get("timestamp") or payload.get("ts") or time.time()
        original_path = _first_existing(
            data.get("saved_path"),
            data.get("source_image_path"),
            payload.get("path") if payload.get("kind") == "camera_image" else None,
        )
        overlay_path = _first_existing(data.get("overlay_path"))
        depth_path = _first_existing(data.get("npy_path"))
        images = [
            {
                "role": "original_rgb",
                "path": original_path,
                "exists": bool(original_path and Path(original_path).exists()),
                "source": "tool_result",
                "note": "Original image saved by the tool/observation.",
            },
            {
                "role": "annotated_overlay",
                "path": overlay_path,
                "exists": bool(overlay_path and Path(overlay_path).exists()),
                "source": "tool_result",
                "note": "Overlay image saved by the tool if available.",
            },
        ]
        # If this payload only references one image path (e.g. camera image), reflect it.
        if not original_path and payload.get("path"):
            original_path = str(payload["path"])
            images[0] = {
                "role": "original_rgb",
                "path": original_path,
                "exists": Path(original_path).exists(),
                "source": "tool_result",
                "note": "Original image saved by the tool.",
            }
        depth_info = self._depth_info(data, depth_path)
        instances = data.get("instances") if isinstance(data.get("instances"), list) else []
        masks: list[dict[str, Any]] = []
        for idx, inst in enumerate(instances):
            if not isinstance(inst, dict):
                continue
            masks.append(
                {
                    "mask_index": idx,
                    "id": inst.get("id", idx),
                    "label": inst.get("label"),
                    "score": inst.get("score"),
                    "bbox_xyxy": inst.get("bbox_xyxy"),
                    "area_px": inst.get("area_px"),
                    "centroid_px": inst.get("centroid_px"),
                    "mask_rle": inst.get("mask_rle"),
                    "mask_rle_available": isinstance(inst.get("mask_rle"), dict),
                    "spatial": inst.get("spatial"),
                    "zip": inst.get("zip"),
                    "source": "exact tool result",
                }
            )
        record = {
            "observation_id": obs_id,
            "session_id": session_id,
            "tool": tool,
            "kind": str(payload.get("kind") or "observation"),
            "caption": str(payload.get("caption") or ""),
            "timestamp": ts,
            "turn_index": payload.get("turn_index"),
            "camera": camera,
            "sim_generation": data.get("sim_generation"),
            "sim_scene": data.get("sim_scene"),
            "arguments": copy.deepcopy(payload.get("arguments") or {}),
            "images": images,
            "original_image_path": original_path,
            "overlay_path": overlay_path,
            "depth": depth_info,
            "segmentation": {
                "provider": data.get("provider"),
                "model_id": data.get("model_id"),
                "backend_kind": data.get("backend_kind"),
                "is_sam31_reported": data.get("is_sam31"),
                "prompts": data.get("prompts"),
                "thresholds": data.get("thresholds"),
                "spatial_available": data.get("spatial_available"),
                "depth_available": data.get("depth_available"),
                "request_id": data.get("request_id"),
                "note": data.get("note"),
                "instance_count": len(instances),
            }
            if (instances or tool in ("localize_object", "get_segmentation_overlay", "get_perception_status"))
            else None,
            "masks": masks,
            "metadata": {
                "intrinsics": data.get("intrinsics") or data.get("rgb_intrinsics"),
                "depth_intrinsics": data.get("depth_intrinsics"),
                "camera_pose": data.get("camera_pose"),
                "resolution": (
                    [data.get("width"), data.get("height")] if data.get("width") else data.get("depth_resolution")
                ),
                "units": data.get("units"),
                "frame_convention": data.get("frame_convention"),
                "rgb_aligned": data.get("rgb_aligned"),
                "alignment_note": data.get("alignment_note"),
                "sim_generation": data.get("sim_generation"),
                "sim_scene": data.get("sim_scene"),
            },
            "exact_tool_result_data": data,
        }
        with self._lock:
            self._records[obs_id] = record
            if obs_id not in self._order:
                self._order.append(obs_id)
        return record

    def register_from_session(self, session_record: dict[str, Any]) -> list[dict[str, Any]]:
        """Rebuild observation records from an exported POVSession record."""
        out = []
        sid = str(session_record.get("session_id") or "")
        for tr in session_record.get("tool_calls") or []:
            result = tr.get("result") or {}
            data = result.get("data") if isinstance(result, dict) else None
            if not isinstance(data, dict):
                continue
            refs = data.get("llm_images")
            if not isinstance(refs, list):
                continue
            for i, ref in enumerate(refs):
                if not isinstance(ref, dict):
                    continue
                obs_id = f"obs_{sid}_{tr.get('id', '')}_{i}"
                out.append(
                    self.register(
                        sid,
                        {
                            "observation_id": obs_id,
                            "session_id": sid,
                            "tool": tr.get("name"),
                            "kind": ref.get("kind", "image"),
                            "path": ref.get("path"),
                            "caption": ref.get("caption", ""),
                            "turn_index": tr.get("turn_index"),
                            "result_data": data,
                            "arguments": tr.get("arguments"),
                        },
                    )
                )
        return out

    def _depth_info(self, data: dict[str, Any], depth_path: str | None) -> dict[str, Any]:
        stats = data.get("stats") if isinstance(data.get("stats"), dict) else None
        if depth_path and Path(depth_path).exists():
            # Read the actual saved array header/statistics for truthfulness.
            try:
                arr = np.load(depth_path, allow_pickle=False)
                stats = _depth_stats(arr)
                resolution = [int(arr.shape[1]), int(arr.shape[0])]
            except Exception as exc:  # pragma: no cover - corrupt/missing file
                return {
                    "available": False,
                    "reason": f"depth file unreadable: {exc}",
                    "path": depth_path,
                    "units": data.get("units") or "metres",
                }
            return {
                "available": True,
                "derived_available": True,
                "path": depth_path,
                "format": "npy",
                "dtype": str(np.load(depth_path, mmap_mode="r").dtype) if depth_path else "unknown",
                "units": data.get("units") or "metres",
                "scale": "metric_metres",
                "depth_resolution": resolution,
                "stats": stats,
                "intrinsics": data.get("intrinsics"),
                "camera_pose": data.get("camera_pose"),
                "rgb_aligned": data.get("rgb_aligned"),
                "alignment_note": data.get("alignment_note"),
                "frame_convention": data.get("frame_convention"),
                "tool_reported_stats": data.get("stats"),
                "source": "exact saved depth array from tool result",
            }
        if stats is not None or data.get("depth_m") is not None or data.get("centroid_camera_m") is not None:
            return {
                "available": False,
                "depth_map_available": False,
                "spatial_depth_available": True,
                "reason": (
                    "This tool returned depth-derived statistics/spatial geometry but did not save a "
                    "depth map array; no depth image is fabricated. Call get_depth_map to capture the map."
                ),
                "units": data.get("units") or "metres",
                "stats": stats,
                "depth_m": data.get("depth_m"),
                "tool_reported_stats": stats,
            }
        return {
            "available": False,
            "depth_map_available": False,
            "reason": (
                "No depth map or depth-derived spatial data was returned by this tool result; "
                "no depth image is fabricated."
            ),
            "units": "metres (when available)",
        }

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #

    def list(
        self,
        session_id: str | None = None,
        *,
        camera: str | None = None,
        tool: str | None = None,
        include_raw: bool = False,
    ) -> list[dict[str, Any]]:
        """List observations (timeline order), optionally filtered by session/camera/tool."""
        with self._lock:
            recs = [self._records[oid] for oid in self._order if oid in self._records]
        out: list[dict[str, Any]] = []
        for r in recs:
            if session_id is not None and r["session_id"] != session_id:
                continue
            if camera is not None and str(r.get("camera") or "").lower() != str(camera).lower():
                continue
            if tool is not None and r.get("tool") != tool:
                continue
            item = {
                "observation_id": r["observation_id"],
                "session_id": r["session_id"],
                "tool": r["tool"],
                "kind": r["kind"],
                "camera": r["camera"],
                "timestamp": r["timestamp"],
                "caption": r["caption"],
                "original_image_path": r["original_image_path"],
                "overlay_path": r["overlay_path"],
                "sim_generation": r.get("sim_generation"),
                "sim_scene": r.get("sim_scene"),
                "depth_available": bool(r["depth"].get("available")),
                "depth_reason": r["depth"].get("reason"),
                "mask_count": len(r["masks"]),
                "labels": [m.get("label") for m in r["masks"]],
            }
            if include_raw:
                item = r
            out.append(item)
        return out

    def get(self, observation_id: str) -> dict[str, Any]:
        """Full observation record including exact tool result, masks and metadata."""
        with self._lock:
            rec = self._records.get(observation_id)
        if rec is None:
            raise ObservationError("not_found", f"Unknown observation id {observation_id!r}.")
        out = copy.deepcopy(rec)
        out["inspection_assets"] = {
            "note": "Assets are derived on request from the recorded data; see each asset's source label.",
            "original": f"/observations/{observation_id}/asset/original",
            "overlay": f"/observations/{observation_id}/asset/overlay",
            "depth_preview": f"/observations/{observation_id}/asset/depth",
            "depth_npy": f"/observations/{observation_id}/asset/depth_npy",
            "combined": f"/observations/{observation_id}/asset/combined?masks=0,1",
            "mask": f"/observations/{observation_id}/asset/mask?mask=0",
            "pointcloud": f"/observations/{observation_id}/pointcloud",
        }
        return out

    def timeline(self, session_id: str | None = None) -> dict[str, Any]:
        """Group observations by camera and time for before/after comparison."""
        items = self.list(session_id=session_id)
        by_camera: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            by_camera.setdefault(str(it.get("camera") or "unknown"), []).append(it)
        return {
            "session_id": session_id,
            "count": len(items),
            "cameras": sorted(by_camera),
            "by_camera": by_camera,
            "observation_ids": [it["observation_id"] for it in items],
        }

    # ------------------------------------------------------------------ #
    # Asset encoding
    # ------------------------------------------------------------------ #

    def asset_bytes(
        self, observation_id: str, kind: str, *, mask_index: int | None = None, selected_masks: list[int] | None = None
    ) -> tuple[bytes, str, dict[str, Any]]:
        """Return ``(bytes, media_type, metadata)`` for an inspection asset.

        Kinds: ``original``, ``overlay``, ``mask`` (needs mask_index),
        ``combined`` (optional selected_masks list), ``depth`` (derived preview),
        ``depth_npy`` (raw saved array bytes).
        """
        rec = self.get(observation_id)
        kind = (kind or "").lower()
        meta: dict[str, Any] = {"observation_id": observation_id, "kind": kind}
        if kind == "original":
            p = rec.get("original_image_path")
            if not p or not Path(p).exists():
                raise ObservationError(
                    "unavailable", "Original image is not available for this observation.", {"path": p}
                )
            meta.update({"source": "exact stored tool image", "path": p})
            return Path(p).read_bytes(), _media_type(p), meta
        if kind == "overlay":
            p = rec.get("overlay_path")
            if not p or not Path(p).exists():
                raise ObservationError(
                    "unavailable", "No annotated overlay image was saved for this observation.", {"path": p}
                )
            meta.update({"source": "exact overlay saved by the tool", "path": p})
            return Path(p).read_bytes(), _media_type(p), meta
        if kind == "depth_npy":
            p = (rec.get("depth") or {}).get("path")
            if not p or not Path(p).exists():
                raise ObservationError("unavailable", rec.get("depth", {}).get("reason") or "No depth map saved.")
            meta.update({"source": "exact saved depth array", "path": p, "units": rec["depth"].get("units")})
            return Path(p).read_bytes(), "application/octet-stream", meta
        if kind == "depth":
            p = (rec.get("depth") or {}).get("path")
            if not p or not Path(p).exists():
                raise ObservationError("unavailable", rec.get("depth", {}).get("reason") or "No depth map saved.")
            arr = np.load(p, allow_pickle=False).astype(np.float32)
            from PIL import Image

            from ..perception.overlay import depth_to_preview

            preview = depth_to_preview(arr)
            buf = io.BytesIO()
            Image.fromarray(preview, mode="RGB").save(buf, format="PNG")
            meta.update(
                {
                    "source": "derived colour preview of the saved metric depth array",
                    "units": "metres",
                    "stats": _depth_stats(arr),
                    "note": "Preview only; the exact metric array is available via kind=depth_npy.",
                }
            )
            return buf.getvalue(), "image/png", meta
        if kind == "mask":
            if mask_index is None:
                raise ObservationError("invalid_arguments", "mask kind requires mask_index.")
            masks = rec.get("masks") or []
            if not (0 <= int(mask_index) < len(masks)):
                raise ObservationError("not_found", f"Mask index {mask_index} not in 0..{len(masks) - 1}.")
            src = _load_image(rec.get("original_image_path"))
            if src is None:
                raise ObservationError(
                    "unavailable",
                    "Original image is not available; standalone black-and-white masks are not served.",
                )
            merged = _composite_masks(src, masks, [int(mask_index)])
            from PIL import Image

            buf = io.BytesIO()
            Image.fromarray(merged, mode="RGB").save(buf, format="PNG")
            meta.update(
                {
                    "source": "derived composite of the original image and selected mask (no standalone B&W mask)",
                    "mask": _mask_public(masks[int(mask_index)]),
                    "width": int(merged.shape[1]),
                    "height": int(merged.shape[0]),
                }
            )
            return buf.getvalue(), "image/png", meta
        if kind == "combined":
            src = _load_image(rec.get("original_image_path"))
            if src is None:
                raise ObservationError("unavailable", "Original image is not available for a combined view.")
            masks = rec.get("masks") or []
            idxs = list(range(len(masks))) if selected_masks is None else [int(i) for i in selected_masks]
            bad = [i for i in idxs if not (0 <= i < len(masks))]
            if bad:
                raise ObservationError("not_found", f"Mask index(es) not found: {bad}")
            merged = _composite_masks(src, masks, idxs)
            from PIL import Image

            buf = io.BytesIO()
            Image.fromarray(merged, mode="RGB").save(buf, format="PNG")
            meta.update(
                {
                    "source": "derived composite of the original image and selected exact recorded masks",
                    "selected_masks": idxs,
                    "renderer": "zion_agent.testing.observations",
                }
            )
            return buf.getvalue(), "image/png", meta
        raise ObservationError(
            "invalid_arguments",
            f"Unknown asset kind {kind!r}.",
            {"valid": ["original", "overlay", "depth", "depth_npy", "mask", "combined"]},
        )

    def pointcloud(self, observation_id: str, *, max_points: int = 5000, stride: int = 1) -> dict[str, Any]:
        """Deproject saved metric depth to world points when intrinsics/pose exist.

        Returns an explicit ``available: False`` with reason when the depth map,
        intrinsics or camera extrinsics were not part of the recorded observation.
        """
        rec = self.get(observation_id)
        depth_info = rec.get("depth") or {}
        p = depth_info.get("path")
        intr = (
            depth_info.get("intrinsics")
            or rec.get("metadata", {}).get("intrinsics")
            or rec.get("metadata", {}).get("depth_intrinsics")
        )
        pose = depth_info.get("camera_pose") or rec.get("metadata", {}).get("camera_pose")
        if not p or not Path(p).exists():
            return {
                "available": False,
                "reason": depth_info.get("reason") or "depth map not recorded",
                "observation_id": observation_id,
            }
        if not intr:
            return {
                "available": False,
                "reason": "depth intrinsics were not recorded with this observation; "
                "call get_camera_intrinsics/get_depth_map when capturing.",
                "observation_id": observation_id,
            }
        d = np.load(p, allow_pickle=False).astype(np.float32)
        hd, wd = d.shape
        intr = dict(intr)
        iw = float(intr.get("width") or wd)
        ih = float(intr.get("height") or hd)
        fx = float(intr["fx"]) * wd / iw
        fy = float(intr["fy"]) * hd / ih
        cx = float(intr["cx"]) * wd / iw
        cy = float(intr["cy"]) * hd / ih
        step = max(1, int(stride))
        ys, xs = np.mgrid[0:hd:step, 0:wd:step]
        z = d[ys, xs]
        valid = np.isfinite(z) & (z > 0.03) & (z < 10.0)
        ys_v = ys[valid].astype(np.float64)
        xs_v = xs[valid].astype(np.float64)
        z_v = z[valid].astype(np.float64)
        if z_v.size == 0:
            return {"available": False, "reason": "no valid depth pixels", "observation_id": observation_id}
        px = (xs_v - cx) * z_v / fx
        py = (ys_v - cy) * z_v / fy
        pts_cam = np.stack([px, py, z_v], axis=1)
        if len(pts_cam) > max_points:
            sel = np.linspace(0, len(pts_cam) - 1, max_points).astype(int)
            pts_cam = pts_cam[sel]
        if pose and pose.get("position_m") is not None and pose.get("quaternion_wxyz"):
            from ..perception.spatial import point_camera_to_world

            pts_world = [point_camera_to_world(p.tolist(), pose) for p in pts_cam]
            frame = "robot base / world frame (deprojected with recorded camera extrinsics)"
        else:
            pts_world = pts_cam.tolist()
            frame = "camera optical frame (no camera_pose recorded; world transform unavailable)"
        return {
            "available": True,
            "observation_id": observation_id,
            "derived": True,
            "source": "deprojected from saved metric depth + intrinsics" + (" + camera_pose" if pose else ""),
            "frame": frame,
            "units": "metres",
            "point_count": len(pts_world),
            "max_points": int(max_points),
            "stride": step,
            "points": [[round(float(v), 5) for v in pt] for pt in pts_world],
            "camera_pose_available": bool(pose),
            "depth_file": p,
        }

    def close(self) -> None:
        with self._lock:
            self._records.clear()
            self._order.clear()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _first_existing(*paths: Any) -> str | None:
    for p in paths:
        if p:
            return str(p)
    return None


def _media_type(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".png":
        return "image/png"
    if suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    if suffix == ".npy":
        return "application/octet-stream"
    return "application/octet-stream"


def _depth_stats(arr: np.ndarray) -> dict[str, Any]:
    d = np.asarray(arr, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0)
    n = int(valid.sum())
    if n == 0:
        return {
            "valid_fraction": 0.0,
            "min_m": None,
            "max_m": None,
            "median_m": None,
            "valid_pixels": 0,
            "total_pixels": int(d.size),
        }
    vals = d[valid]
    return {
        "valid_fraction": round(float(n) / float(max(1, d.size)), 4),
        "min_m": round(float(vals.min()), 4),
        "max_m": round(float(vals.max()), 4),
        "median_m": round(float(np.median(vals)), 4),
        "valid_pixels": n,
        "total_pixels": int(d.size),
    }


def _decode_mask(entry: dict[str, Any]) -> np.ndarray:
    rle = entry.get("mask_rle")
    if not isinstance(rle, dict):
        raise ObservationError("unavailable", "This mask was not returned with RLE data by the tool.")
    from ..perception.base import rle_decode

    return np.asarray(rle_decode(rle), dtype=bool)


def _mask_public(entry: dict[str, Any]) -> dict[str, Any]:
    out = {k: copy.deepcopy(v) for k, v in entry.items() if k != "mask_rle"}
    out["mask_rle_available"] = isinstance(entry.get("mask_rle"), dict)
    return out


def _load_image(path: str | None) -> np.ndarray | None:
    if not path or not Path(path).exists():
        return None
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _composite_masks(src: np.ndarray, masks: list[dict[str, Any]], idxs: list[int]) -> np.ndarray:
    from PIL import Image

    from ..perception.overlay import PALETTE

    out = np.ascontiguousarray(src, dtype=np.float32).copy()
    h, w = out.shape[:2]
    for i in idxs:
        entry = masks[i]
        try:
            m = _decode_mask(entry)
        except Exception:
            continue
        if m.shape != (h, w):
            m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
        if m.any():
            col = np.array(PALETTE[i % len(PALETTE)], dtype=np.float32)
            out[m] = out[m] * 0.5 + col * 0.5
    return np.clip(out, 0, 255).astype(np.uint8)
