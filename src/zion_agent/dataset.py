"""Dataset recording and export infrastructure (Stage 1).

Every execution is recorded as an **episode**:

* structured events (tool calls/results, robot commands, perception results,
  VLA lifecycle, TODO transitions, Python executions, errors) in SQLite,
* RGB frames as JPEG files and depth maps as ``float16`` ``.npy`` files under
  ``data/episodes/<episode_id>/frames`` (never held in RAM),
* the robot state associated with each frame.

Failed, timed-out and cancelled executions are stored like successful ones
(``status`` field) because failures and recovery attempts are valuable
training data.

Exports (to ``data/exports/<name>/``):
    * ``lerobot`` – LeRobot-v2-style dataset layout (``meta/info.json``,
      ``meta/tasks.jsonl``, ``meta/episodes.jsonl``, ``data/chunk-000/episode_XXXXXX.jsonl``
      and ``.parquet`` when pyarrow is installed).  Parquet+video encoding
      was not validated against the LeRobot loader in this environment; see
      ``docs/datasets.md``.
    * ``vla_demonstrations`` – frame-level (observation.state, action, images)
      rows for VLA fine-tuning.
    * ``tool_use`` – prompt-less tool-call traces for tool-use/agent training.
    * ``planning`` – objective + TODO transitions per episode.
    * ``verification`` – VLA completions and verification outcomes.
    * ``failures`` – failed tool calls / VLA failures / Python errors.

Memory bounds: frames stream to disk; only the active episode id and a small
buffer of not-yet-flushed events are kept in memory.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import RecordingConfig
from .events import Event, EventBus, json_dumps

logger = logging.getLogger(__name__)


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name))[:60]


class DatasetRecorder:
    """SQLite + file-based episode recorder and exporter.

    Args:
        db_path: SQLite database file (``data/dataset.db``).
        data_dir: Root data directory (episodes saved under ``episodes/``).
        config: Recording settings (frame/depth capture, JPEG quality, ...).
        event_bus: Optional bus; when given, ``attach()`` records every event
            of the active episode automatically.
    """

    def __init__(
        self,
        db_path: str | Path,
        data_dir: str | Path,
        config: RecordingConfig | None = None,
        event_bus: EventBus | None = None,
    ):
        self.db_path = Path(db_path)
        self.data_dir = Path(data_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.episodes_dir = self.data_dir / "episodes"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or RecordingConfig()
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()
        self._active: dict[str, Any] | None = None
        self._pending: list[tuple[str, float, str, str, str]] = []
        self._frame_counts: dict[str, int] = {}
        self._unsub = None
        self._last_flush = time.time()
        if event_bus is not None:
            self.attach(event_bus)

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id TEXT PRIMARY KEY,
                    objective TEXT NOT NULL DEFAULT '',
                    started_at REAL NOT NULL,
                    ended_at REAL,
                    status TEXT NOT NULL DEFAULT 'recording',
                    robot_id TEXT NOT NULL DEFAULT '',
                    metadata TEXT NOT NULL DEFAULT '{}',
                    verification TEXT NOT NULL DEFAULT '{}',
                    tags TEXT NOT NULL DEFAULT '[]'
                );
                CREATE TABLE IF NOT EXISTS episode_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    episode_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    kind TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT '',
                    data TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_ep_events ON episode_events(episode_id, id);
                CREATE TABLE IF NOT EXISTS frames (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    episode_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    camera TEXT NOT NULL,
                    rgb_path TEXT,
                    depth_path TEXT,
                    width INTEGER NOT NULL DEFAULT 0,
                    height INTEGER NOT NULL DEFAULT 0,
                    robot_state TEXT NOT NULL DEFAULT '{}',
                    meta TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_frames_ep ON frames(episode_id, id);
                """
            )
            self._conn.commit()

    # -- bus integration ---------------------------------------------------- #

    def attach(self, bus: EventBus):
        """Subscribe to ``bus`` so events are recorded into the active episode."""
        if self._unsub is not None:
            self._unsub()
        self._unsub = bus.subscribe(self.record_event)

    def detach(self) -> None:
        if self._unsub is not None:
            self._unsub()
            self._unsub = None

    # -- episode lifecycle -------------------------------------------------- #

    @property
    def active_episode_id(self) -> str | None:
        with self._lock:
            return self._active["id"] if self._active else None

    @property
    def is_recording(self) -> bool:
        return self.active_episode_id is not None

    def start_episode(
        self,
        objective: str,
        *,
        robot_id: str = "",
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> str:
        """Start recording a new episode; any active episode is closed as ``truncated``."""
        with self._lock:
            if self._active is not None:
                self._end_locked("truncated")
            ep_id = time.strftime("ep_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
            now = time.time()
            self._conn.execute(
                "INSERT INTO episodes (id, objective, started_at, status, robot_id, metadata, tags) VALUES (?,?,?,?,?,?,?)",
                (ep_id, str(objective), now, "recording", robot_id, json_dumps(metadata or {}), json_dumps(tags or [])),
            )
            self._conn.commit()
            self._active = {"id": ep_id, "objective": str(objective), "started_at": now, "robot_id": robot_id}
            (self.episodes_dir / ep_id / "frames").mkdir(parents=True, exist_ok=True)
            self._pending = []
        return ep_id

    def end_episode(
        self, status: str = "completed", verification: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        """Finalise the active episode (records status + optional verification)."""
        with self._lock:
            if self._active is None:
                return None
            return self._end_locked(status, verification)

    def _end_locked(self, status: str, verification: dict[str, Any] | None = None) -> dict[str, Any]:
        self._flush_locked()
        ep = self._active
        assert ep is not None
        now = time.time()
        self._conn.execute(
            "UPDATE episodes SET ended_at=?, status=?, verification=? WHERE id=?",
            (now, status, json_dumps(verification or {}), ep["id"]),
        )
        self._conn.commit()
        self._active = None
        self._pending = []
        self._frame_counts = {}
        return self.get_episode(ep["id"]) or {"id": ep["id"], "status": status}

    def _flush_locked(self) -> None:
        if not self._pending:
            return
        self._conn.executemany(
            "INSERT INTO episode_events (episode_id, ts, kind, source, data) VALUES (?,?,?,?,?)",
            self._pending,
        )
        self._conn.commit()
        self._pending = []
        self._last_flush = time.time()

    def record_event(self, event: Event | dict[str, Any]) -> bool:
        """Record one event into the active episode.  Returns False when not recording."""
        if isinstance(event, Event):
            ev = event.to_dict()
        else:
            ev = event
        with self._lock:
            if self._active is None:
                return False
            ep_id = self._active["id"]
            self._pending.append(
                (
                    ep_id,
                    float(ev.get("ts", time.time())),
                    str(ev.get("kind", "")),
                    str(ev.get("source", "")),
                    json_dumps(ev.get("data") or {}),
                )
            )
            if len(self._pending) >= 25 or (time.time() - self._last_flush) > 1.0:
                self._flush_locked()
            return True

    def record_frame(
        self,
        camera: str,
        *,
        rgb: np.ndarray | None = None,
        depth: np.ndarray | None = None,
        ts: float | None = None,
        robot_state: dict[str, Any] | None = None,
        meta: dict[str, Any] | None = None,
        record_rgb: bool | None = None,
        record_depth: bool | None = None,
    ) -> dict[str, Any] | None:
        """Write one frame (and optional depth) for the active episode.

        Args:
            camera: Camera id/name (sanitised for the file name).
            rgb: ``(H, W, 3)`` uint8 array (saved as JPEG when RGB recording is on).
            depth: ``(H, W)`` float array (saved as float16 ``.npy`` when depth recording is on).
            ts: Timestamp (default now).
            robot_state: Robot state dict stored alongside the frame.
            meta: Extra metadata dict.
            record_rgb / record_depth: Override config flags for this call.

        Returns:
            Dict with ``frame_row_id``, ``rgb_path``, ``depth_path`` or ``None``
            when no episode is active or nothing was written.
        """
        want_rgb = self.config.record_frames if record_rgb is None else bool(record_rgb)
        want_depth = self.config.record_depth if record_depth is None else bool(record_depth)
        with self._lock:
            if self._active is None:
                return None
            ep_id = self._active["id"]
            n = self._frame_counts.get(camera, 0)
            every = max(1, int(self.config.record_frames_every_n))
            if n % every != 0:
                self._frame_counts[camera] = n + 1
                return None
            self._frame_counts[camera] = n + 1
            base = self.episodes_dir / ep_id / "frames" / f"{_safe_name(camera)}_{n:05d}"
            rgb_path: str | None = None
            depth_path: str | None = None
            if want_rgb and rgb is not None:
                from PIL import Image

                p = base.with_name(base.name + "_rgb.jpg")
                Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8), mode="RGB").save(
                    p, format="JPEG", quality=int(self.config.jpeg_quality)
                )
                rgb_path = str(p.relative_to(self.data_dir))
            if want_depth and depth is not None:
                p = base.with_name(base.name + "_depth.npy")
                np.save(p, np.asarray(depth, dtype=np.float16))
                depth_path = str(p.relative_to(self.data_dir))
            w = int(rgb.shape[1]) if rgb is not None else 0
            h = int(rgb.shape[0]) if rgb is not None else 0
            cur = self._conn.execute(
                "INSERT INTO frames (episode_id, ts, camera, rgb_path, depth_path, width, height, robot_state, meta) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    ep_id,
                    float(ts or time.time()),
                    camera,
                    rgb_path,
                    depth_path,
                    w,
                    h,
                    json_dumps(robot_state or {}),
                    json_dumps(meta or {}),
                ),
            )
            self._conn.commit()
            return {
                "frame_row_id": int(cur.lastrowid),
                "episode_id": ep_id,
                "rgb_path": rgb_path,
                "depth_path": depth_path,
            }

    def record_observation(
        self,
        camera: str,
        frame: Any,
        robot_state: dict[str, Any] | None = None,
        *,
        record_depth: bool | None = None,
    ) -> dict[str, Any] | None:
        """Record a :class:`~zion_agent.cameras.base.CameraFrame` (RGB and/or depth).

        ``record_depth``: ``True`` forces saving depth for this frame, ``None``
        uses the config default, ``False`` skips depth.
        """
        if frame is None or self.active_episode_id is None:
            return None
        return self.record_frame(
            frame.camera,
            rgb=frame.rgb,
            depth=frame.depth,
            ts=frame.ts,
            robot_state=robot_state,
            meta={
                "frame_id": frame.frame_id,
                "width": frame.width,
                "height": frame.height,
                "intrinsics": frame.intrinsics,
                "camera_pose": frame.camera_pose,
            },
            record_depth=record_depth,
        )

    # -- queries ------------------------------------------------------------ #

    def list_episodes(self, limit: int = 50) -> list[dict[str, Any]]:
        """Most recent episodes with event/frame counts (newest first)."""
        with self._lock:
            self._flush_locked()
            rows = self._conn.execute(
                "SELECT e.*, (SELECT COUNT(*) FROM episode_events ev WHERE ev.episode_id=e.id) AS event_count, "
                "(SELECT COUNT(*) FROM frames f WHERE f.episode_id=e.id) AS frame_count "
                "FROM episodes e ORDER BY started_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["metadata"] = _loads(d.get("metadata"), {})
            d["verification"] = _loads(d.get("verification"), {})
            d["tags"] = _loads(d.get("tags"), [])
            if d["id"] == self.active_episode_id:
                d["status"] = "recording"
            out.append(d)
        return out

    def get_episode(self, episode_id: str) -> dict[str, Any] | None:
        """Return one episode with counts and verification (or None)."""
        with self._lock:
            self._flush_locked()
            r = self._conn.execute("SELECT * FROM episodes WHERE id=?", (episode_id,)).fetchone()
            if r is None:
                return None
            d = dict(r)
            d["event_count"] = self._conn.execute(
                "SELECT COUNT(*) FROM episode_events WHERE episode_id=?", (episode_id,)
            ).fetchone()[0]
            d["frame_count"] = self._conn.execute(
                "SELECT COUNT(*) FROM frames WHERE episode_id=?", (episode_id,)
            ).fetchone()[0]
        d["metadata"] = _loads(d.get("metadata"), {})
        d["verification"] = _loads(d.get("verification"), {})
        d["tags"] = _loads(d.get("tags"), [])
        if d["id"] == self.active_episode_id and d["status"] == "recording":
            d["status"] = "recording"
        return d

    def get_events(self, episode_id: str) -> list[dict[str, Any]]:
        """All events of one episode in chronological order."""
        with self._lock:
            self._flush_locked()
            rows = self._conn.execute(
                "SELECT id, ts, kind, source, data FROM episode_events WHERE episode_id=? ORDER BY id", (episode_id,)
            ).fetchall()
        return [
            {"id": r["id"], "ts": r["ts"], "kind": r["kind"], "source": r["source"], "data": _loads(r["data"], {})}
            for r in rows
        ]

    def get_frames(self, episode_id: str) -> list[dict[str, Any]]:
        """All frame rows of one episode in chronological order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, ts, camera, rgb_path, depth_path, width, height, robot_state, meta FROM frames "
                "WHERE episode_id=? ORDER BY id",
                (episode_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["robot_state"] = _loads(d["robot_state"], {})
            d["meta"] = _loads(d["meta"], {})
            out.append(d)
        return out

    def delete_episode(self, episode_id: str, remove_files: bool = True) -> bool:
        """Delete an episode and its rows/files (not the active episode)."""
        import shutil

        with self._lock:
            if self._active is not None and self._active["id"] == episode_id:
                raise ValueError("Cannot delete the episode that is currently recording.")
            cur = self._conn.execute("DELETE FROM episodes WHERE id=?", (episode_id,))
            self._conn.execute("DELETE FROM episode_events WHERE episode_id=?", (episode_id,))
            self._conn.execute("DELETE FROM frames WHERE episode_id=?", (episode_id,))
            self._conn.commit()
        if remove_files:
            shutil.rmtree(self.episodes_dir / episode_id, ignore_errors=True)
        return cur.rowcount > 0

    def close(self) -> None:
        """Flush pending events, end any active episode as ``truncated`` and close the DB."""
        with self._lock:
            if self._active is not None:
                self._end_locked("truncated")
            self.detach()
            try:
                self._conn.close()
            except Exception:  # pragma: no cover
                pass

    # -- exports ------------------------------------------------------------ #

    def _episode_ids(self, episode_ids: Iterable[str] | None) -> list[str]:
        if episode_ids is not None:
            return list(episode_ids)
        with self._lock:
            rows = self._conn.execute("SELECT id FROM episodes ORDER BY started_at").fetchall()
        return [r["id"] for r in rows]

    def export_lerobot(self, out_dir: str | Path, episode_ids: Iterable[str] | None = None) -> dict[str, Any]:
        """Export episodes in a LeRobot-v2-style layout.

        Writes ``meta/info.json``, ``meta/tasks.jsonl``, ``meta/episodes.jsonl``
        and per-episode data files (``.jsonl`` always, ``.parquet`` when
        pyarrow is importable).  Absolute/relative paths to RGB and depth
        files are stored in the JSONL rows.  This export has **not** been
        validated with the LeRobot dataset loader; see docs/datasets.md.
        """
        out = Path(out_dir)
        (out / "meta").mkdir(parents=True, exist_ok=True)
        (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        ids = self._episode_ids(episode_ids)
        tasks: list[str] = []
        episodes_meta: list[dict[str, Any]] = []
        total_frames = 0
        files: list[str] = []
        try:
            import pyarrow as pa  # type: ignore
            import pyarrow.parquet as pq  # type: ignore

            has_pa = True
        except Exception:
            pa = None
            pq = None
            has_pa = False
        for ep_index, ep_id in enumerate(ids):
            ep = self.get_episode(ep_id)
            if ep is None:
                continue
            objective = ep.get("objective", "")
            if objective not in tasks:
                tasks.append(objective)
            task_index = tasks.index(objective)
            frames = self.get_frames(ep_id)
            events = self.get_events(ep_id)
            commands = [e for e in events if e["kind"] == "robot.command" and e["data"].get("targets_deg")]
            rows: list[dict[str, Any]] = []
            start_ts = ep["started_at"]
            for k, fr in enumerate(frames):
                state = fr["robot_state"] or {}
                joints = state.get("joint_positions_deg") or {}
                if not joints:
                    continue
                names = sorted(joints.keys())
                state_vec = [float(joints[n]) for n in names]
                action_vec = state_vec
                for cmd in commands:
                    if cmd["ts"] >= fr["ts"] - 0.25:
                        targets = cmd["data"]["targets_deg"]
                        action_vec = [float(targets.get(n, joints[n])) for n in names]
                        break
                rows.append(
                    {
                        "observation.state": state_vec,
                        "action": action_vec,
                        "timestamp": round(float(fr["ts"] - start_ts), 4),
                        "frame_index": k,
                        "episode_index": ep_index,
                        "index": total_frames + k,
                        "task_index": task_index,
                        "camera": fr["camera"],
                        "rgb_path": fr["rgb_path"],
                        "depth_path": fr["depth_path"],
                        "done": k == len(frames) - 1,
                    }
                )
            if frames and not rows:
                # Frames recorded without joint state: still export image rows.
                for k, fr in enumerate(frames):
                    rows.append(
                        {
                            "observation.state": [],
                            "action": [],
                            "timestamp": round(float(fr["ts"] - start_ts), 4),
                            "frame_index": k,
                            "episode_index": ep_index,
                            "index": total_frames + k,
                            "task_index": task_index,
                            "camera": fr["camera"],
                            "rgb_path": fr["rgb_path"],
                            "depth_path": fr["depth_path"],
                            "done": k == len(frames) - 1,
                        }
                    )
            jsonl_path = out / "data" / "chunk-000" / f"episode_{ep_index:06d}.jsonl"
            with jsonl_path.open("w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json_dumps(row) + "\n")
            files.append(str(jsonl_path.relative_to(out)))
            if has_pa:
                pq_path = out / "data" / "chunk-000" / f"episode_{ep_index:06d}.parquet"
                _write_parquet(pq, pa, pq_path, rows)
                files.append(str(pq_path.relative_to(out)))
            episodes_meta.append(
                {
                    "episode_index": ep_index,
                    "episode_id": ep_id,
                    "tasks": [objective],
                    "length": len(rows),
                    "status": ep.get("status", ""),
                    "verification": ep.get("verification", {}),
                }
            )
            total_frames += len(rows)
        with (out / "meta" / "tasks.jsonl").open("w", encoding="utf-8") as fh:
            for i, t in enumerate(tasks):
                fh.write(json_dumps({"task_index": i, "task": t}) + "\n")
        with (out / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as fh:
            for e in episodes_meta:
                fh.write(json_dumps(e) + "\n")
        info = {
            "codebase_version": "v2.1-style-export",
            "robot_type": "rebot_b601_rs",
            "total_episodes": len(episodes_meta),
            "total_frames": total_frames,
            "total_tasks": len(tasks),
            "chunks_size": 1000,
            "format": "parquet+jsonl" if has_pa else "jsonl",
            "validated_with_lerobot_loader": False,
            "features": {
                "observation.state": {
                    "dtype": "float32",
                    "shape": [7],
                    "names": [
                        "shoulder_pan",
                        "shoulder_lift",
                        "elbow_flex",
                        "wrist_flex",
                        "wrist_yaw",
                        "wrist_roll",
                        "gripper",
                    ],
                },
                "action": {"dtype": "float32", "shape": [7]},
                "timestamp": {"dtype": "float32", "shape": [1]},
                "frame_index": {"dtype": "int64", "shape": [1]},
                "episode_index": {"dtype": "int64", "shape": [1]},
                "index": {"dtype": "int64", "shape": [1]},
                "task_index": {"dtype": "int64", "shape": [1]},
                "rgb_path": {"dtype": "string", "shape": [1]},
                "depth_path": {"dtype": "string", "shape": [1]},
            },
        }
        (out / "meta" / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        (out / "README_EXPORT.md").write_text(
            "# Zion Agent dataset export (LeRobot-v2-style)\n\n"
            "This directory follows the LeRobot v2 meta/data layout but stores camera images as\n"
            "referenced JPEG files (and depth as float16 .npy) instead of encoded videos, and rows\n"
            "are available as JSONL (plus Parquet when pyarrow is installed). It has NOT been\n"
            "validated against the LeRobot dataset loader. See docs/datasets.md for conversion notes.\n",
            encoding="utf-8",
        )
        manifest = {
            "format": info["format"],
            "out_dir": str(out),
            "episodes": len(episodes_meta),
            "frames": total_frames,
            "tasks": tasks,
            "files": files + ["meta/info.json", "meta/tasks.jsonl", "meta/episodes.jsonl"],
            "validated_with_lerobot_loader": False,
        }
        return manifest

    def export_vla_demonstrations(
        self, out_dir: str | Path, episode_ids: Iterable[str] | None = None
    ) -> dict[str, Any]:
        """Export frame-level observation/action rows for VLA training (JSONL)."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "vla_demonstrations.jsonl"
        ids = self._episode_ids(episode_ids)
        n = 0
        with path.open("w", encoding="utf-8") as fh:
            for ep_id in ids:
                ep = self.get_episode(ep_id)
                if ep is None:
                    continue
                frames = self.get_frames(ep_id)
                commands = [
                    e for e in self.get_events(ep_id) if e["kind"] == "robot.command" and e["data"].get("targets_deg")
                ]
                for k, fr in enumerate(frames):
                    state = fr["robot_state"] or {}
                    joints = state.get("joint_positions_deg") or {}
                    if not joints:
                        continue
                    names = sorted(joints.keys())
                    action = None
                    for cmd in commands:
                        if cmd["ts"] >= fr["ts"] - 0.25:
                            action = [float(cmd["data"]["targets_deg"].get(nm, joints[nm])) for nm in names]
                            break
                    row = {
                        "episode_id": ep_id,
                        "objective": ep.get("objective", ""),
                        "step": k,
                        "timestamp": round(fr["ts"] - ep["started_at"], 4),
                        "observation.state": [float(joints[nm]) for nm in names],
                        "action": action if action is not None else [float(joints[nm]) for nm in names],
                        "action_source": "next_command" if action is not None else "state_hold",
                        "camera": fr["camera"],
                        "rgb_path": fr["rgb_path"],
                        "depth_path": fr["depth_path"],
                        "outcome": ep.get("status", ""),
                    }
                    fh.write(json_dumps(row) + "\n")
                    n += 1
        return {"dataset": "vla_demonstrations", "path": str(path), "rows": n, "episodes": len(ids)}

    def _export_event_join(
        self, out_dir: str | Path, name: str, builder, episode_ids: Iterable[str] | None = None
    ) -> dict[str, Any]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{name}.jsonl"
        ids = self._episode_ids(episode_ids)
        n = 0
        with path.open("w", encoding="utf-8") as fh:
            for ep_id in ids:
                ep = self.get_episode(ep_id)
                if ep is None:
                    continue
                events = self.get_events(ep_id)
                for rec in builder(ep, events):
                    fh.write(json_dumps(rec) + "\n")
                    n += 1
        return {"dataset": name, "path": str(path), "rows": n, "episodes": len(ids)}

    def export_tool_use(self, out_dir: str | Path, episode_ids: Iterable[str] | None = None) -> dict[str, Any]:
        """Export tool-call/result pairs (including failures) for tool-use training."""

        def build(ep: dict[str, Any], events: list[dict[str, Any]]):
            calls = [e for e in events if e["kind"] == "tool.call"]
            results = [e for e in events if e["kind"] == "tool.result"]
            for i, call in enumerate(calls):
                res_data = (results[i]["data"] if i < len(results) else {}) or {}
                yield {
                    "episode_id": ep["id"],
                    "objective": ep.get("objective", ""),
                    "ts": call["ts"],
                    "tool": call["data"].get("tool"),
                    "arguments": call["data"].get("arguments"),
                    "origin": call["data"].get("origin"),
                    "result": res_data.get("data_summary"),
                    "ok": res_data.get("ok"),
                    "error": res_data.get("error"),
                }

        return self._export_event_join(out_dir, "tool_use", build, episode_ids)

    def export_planning(self, out_dir: str | Path, episode_ids: Iterable[str] | None = None) -> dict[str, Any]:
        """Export objective + TODO transitions for planning research."""

        def build(ep: dict[str, Any], events: list[dict[str, Any]]):
            transitions = [
                {"ts": e["ts"], "kind": e["kind"], "data": e["data"]} for e in events if e["kind"].startswith("todo.")
            ]
            yield {
                "episode_id": ep["id"],
                "objective": ep.get("objective", ""),
                "status": ep.get("status"),
                "todo_transitions": transitions,
                "verification": ep.get("verification", {}),
            }

        return self._export_event_join(out_dir, "planning", build, episode_ids)

    def export_verification(self, out_dir: str | Path, episode_ids: Iterable[str] | None = None) -> dict[str, Any]:
        """Export VLA completions and whether/how they were verified."""

        def build(ep: dict[str, Any], events: list[dict[str, Any]]):
            vla = [e for e in events if e["kind"].startswith("vla.") and e["kind"] != "vla.started"]
            yield {
                "episode_id": ep["id"],
                "objective": ep.get("objective", ""),
                "status": ep.get("status"),
                "verification": ep.get("verification", {}),
                "vla_events": vla,
            }

        return self._export_event_join(out_dir, "verification", build, episode_ids)

    def export_failures(self, out_dir: str | Path, episode_ids: Iterable[str] | None = None) -> dict[str, Any]:
        """Export failed tool calls, failed/timed-out VLA executions and Python errors."""

        def build(ep: dict[str, Any], events: list[dict[str, Any]]):
            for e in events:
                kind = e["kind"]
                d = e["data"]
                if (
                    (kind == "tool.result" and not d.get("ok"))
                    or kind in ("vla.failed", "vla.timed_out", "vla.cancelled")
                    or (kind == "python.executed" and not d.get("ok"))
                    or kind == "error"
                ):
                    yield {
                        "episode_id": ep["id"],
                        "objective": ep.get("objective", ""),
                        "ts": e["ts"],
                        "kind": kind,
                        "data": d,
                    }

        return self._export_event_join(out_dir, "failures", build, episode_ids)

    def export_all(self, out_dir: str | Path, episode_ids: Iterable[str] | None = None) -> dict[str, Any]:
        """Run every export into ``out_dir/<dataset>`` and return a manifest."""
        out = Path(out_dir)
        ids = self._episode_ids(episode_ids)
        manifest = {
            "generated_at": time.time(),
            "episodes": ids,
            "lerobot": self.export_lerobot(out / "lerobot", ids),
            "vla_demonstrations": self.export_vla_demonstrations(out / "vla_demonstrations", ids),
            "tool_use": self.export_tool_use(out / "tool_use", ids),
            "planning": self.export_planning(out / "planning", ids),
            "verification": self.export_verification(out / "verification", ids),
            "failures": self.export_failures(out / "failures", ids),
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        return manifest


def _loads(text: Any, default: Any) -> Any:
    if text is None or text == "":
        return default
    if isinstance(text, (dict, list)):
        return text
    try:
        return json.loads(text)
    except Exception:
        return default


def _write_parquet(pq: Any, pa: Any, path: Path, rows: list[dict[str, Any]]) -> None:
    """Write heterogeneous JSON-like rows to Parquet, converting list columns to fixed-size lists."""
    if not rows:
        pq.write_table(pa.table({}), path)
        return
    keys = list(rows[0].keys())
    cols: dict[str, Any] = {}
    for k in keys:
        vals = [r.get(k) for r in rows]
        sample = next((v for v in vals if v is not None), None)
        if isinstance(sample, list):
            width = max((len(v) for v in vals if isinstance(v, list)), default=0)
            if width == 0:
                cols[k] = pa.array([None] * len(vals))
            else:
                padded = [list(v) + [0.0] * (width - len(v)) if isinstance(v, list) else [0.0] * width for v in vals]
                if sample and isinstance(sample[0], (int, float)):
                    cols[k] = pa.array(padded, type=pa.list_(pa.float32()))
                else:
                    cols[k] = pa.array(padded)
        elif isinstance(sample, dict):
            cols[k] = pa.array([json_dumps(v) for v in vals])
        elif isinstance(sample, bool):
            cols[k] = pa.array(vals, type=pa.bool_())
        elif isinstance(sample, int):
            cols[k] = pa.array(vals, type=pa.int64())
        elif isinstance(sample, float):
            cols[k] = pa.array(vals, type=pa.float64())
        else:
            cols[k] = pa.array([None if v is None else str(v) for v in vals])
    pq.write_table(pa.table(cols), path)
