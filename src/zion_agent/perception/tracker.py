"""Lightweight persistent object tracker over segmentation observations.

Segmentation results are frame-local; a manipulation policy often needs to know
whether the object observed now is the same one seen before (did it move? did
the grasp lift it?).  This tracker assigns stable ``track_id`` labels by
matching new detections to previous tracks of the same label using nearest
world-frame centroid distance (greedy, gated).  It stores only small metadata
(no images or masks) and bounds its history.

The tracker is intentionally simple and honest: it does not use appearance
features, so two identical objects crossing paths can swap identities.  This is
documented in the limitations; observations always carry the raw spatial
measurements as well.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any

DEFAULT_GATE_M = 0.18
MAX_TRACKS = 128
MAX_HISTORY = 32


class ObjectTracker:
    """Assign and update stable track ids for localised objects.

    Args:
        gate_m: Maximum centroid distance (metres) for matching a detection to
            an existing track of the same label.
        max_age_s: Tracks not seen for longer than this are dropped.
    """

    def __init__(self, gate_m: float = DEFAULT_GATE_M, max_age_s: float = 600.0):
        self.gate_m = float(gate_m)
        self.max_age_s = float(max_age_s)
        self._lock = threading.RLock()
        self._tracks: dict[str, dict[str, Any]] = {}
        self._next_id = 1

    @staticmethod
    def _centroid(instance: dict[str, Any]) -> list[float] | None:
        sp = instance.get("spatial") or {}
        c = sp.get("centroid_world_m")
        if isinstance(c, (list, tuple)) and len(c) == 3:
            return [float(v) for v in c]
        return None

    @staticmethod
    def _labels_match(a: str, b: str) -> bool:
        a, b = (a or "").strip().lower(), (b or "").strip().lower()
        if not a or not b:
            return True
        if a == b:
            return True
        ta, tb = set(a.replace("-", " ").split()), set(b.replace("-", " ").split())
        return bool(ta and tb and (ta <= tb or tb <= ta))

    def assign(
        self, instances: list[dict[str, Any]], *, camera: str = "", ts: float | None = None
    ) -> list[dict[str, Any]]:
        """Attach track information to ``instances`` (in place) and return them.

        Each instance with a valid world centroid gets ``track_id`` (stable string),
        ``track_seen_count``, ``track_previous_position_m``, ``track_motion_m`` and
        ``track_velocity_m_s`` (when a previous position exists and time elapsed).
        Instances without world coordinates are left untagged.
        """
        now = float(ts if ts is not None else time.time())
        with self._lock:
            # Drop stale tracks.
            stale = [tid for tid, t in self._tracks.items() if now - t["last_seen_ts"] > self.max_age_s]
            for tid in stale:
                self._tracks.pop(tid, None)
            used: set[str] = set()
            candidates: list[tuple[float, str, int]] = []
            for idx, inst in enumerate(instances):
                c = self._centroid(inst)
                if c is None:
                    continue
                label = str(inst.get("label") or "")
                for tid, track in self._tracks.items():
                    if tid in used:
                        continue
                    if not self._labels_match(label, track["label"]):
                        continue
                    d = math.dist(c, track["position_m"])
                    if d <= self.gate_m:
                        candidates.append((d, tid, idx))
            candidates.sort(key=lambda x: x[0])
            assigned: dict[int, str] = {}
            for d, tid, idx in candidates:
                if tid in used or idx in assigned:
                    continue
                used.add(tid)
                assigned[idx] = tid
            for idx, inst in enumerate(instances):
                c = self._centroid(inst)
                if c is None:
                    continue
                label = str(inst.get("label") or "")
                tid = assigned.get(idx)
                if tid is None:
                    tid = f"obj_{self._next_id}"
                    self._next_id += 1
                    track = {
                        "track_id": tid,
                        "label": label,
                        "first_seen_ts": now,
                        "last_seen_ts": now,
                        "seen_count": 0,
                        "position_m": c,
                        "camera": camera,
                        "history": [],
                        "velocity_m_s": None,
                    }
                    self._tracks[tid] = track
                track = self._tracks[tid]
                prev_pos = track["position_m"]
                prev_ts = track["last_seen_ts"]
                dt = now - prev_ts
                motion = math.dist(c, prev_pos) if track["seen_count"] > 0 else 0.0
                vel = None
                if track["seen_count"] > 0 and 0.02 < dt < 30.0:
                    vel = [round((c[k] - prev_pos[k]) / dt, 4) for k in range(3)]
                inst_prev = [round(float(v), 4) for v in prev_pos] if track["seen_count"] > 0 else None
                track["seen_count"] = int(track["seen_count"]) + 1
                track["label"] = label or track["label"]
                track["position_m"] = c
                track["last_seen_ts"] = now
                track["camera"] = camera
                track["history"].append({"ts": round(now, 3), "position_m": [round(float(v), 4) for v in c]})
                if len(track["history"]) > MAX_HISTORY:
                    track["history"] = track["history"][-MAX_HISTORY:]
                track["velocity_m_s"] = vel
                inst["track_id"] = tid
                inst["track_seen_count"] = track["seen_count"]
                inst["track_previous_position_m"] = inst_prev
                inst["track_motion_m"] = round(motion, 4)
                inst["track_velocity_m_s"] = vel
            # Bound the track table.
            if len(self._tracks) > MAX_TRACKS:
                oldest = sorted(self._tracks, key=lambda t: self._tracks[t]["last_seen_ts"])
                for tid in oldest[: len(self._tracks) - MAX_TRACKS]:
                    self._tracks.pop(tid, None)
        return instances

    def snapshot(self) -> dict[str, Any]:
        """Return a compact JSON-serialisable snapshot of live tracks."""
        with self._lock:
            tracks = []
            for tid, t in sorted(self._tracks.items(), key=lambda kv: kv[1]["last_seen_ts"], reverse=True):
                tracks.append(
                    {
                        "track_id": tid,
                        "label": t["label"],
                        "position_m": [round(float(v), 4) for v in t["position_m"]],
                        "seen_count": int(t["seen_count"]),
                        "camera": t.get("camera", ""),
                        "last_seen_ts": t["last_seen_ts"],
                        "velocity_m_s": t.get("velocity_m_s"),
                        "history": t["history"][-6:],
                    }
                )
            return {"count": len(tracks), "tracks": tracks, "gate_m": self.gate_m}

    def reset(self) -> None:
        """Forget all tracks."""
        with self._lock:
            self._tracks.clear()
            self._next_id = 1
