#!/usr/bin/env python3
"""Render Agent-style HUD MP4 videos for every clean v2 dataset trajectory.

Each video replays the *exact* assistant instructions, tool names and tool
arguments stored in ``datasets/grpo_dataset_v2/sft.jsonl`` from a clean
reset/reseed through the production ``HarnessApp -> POVSession -> ToolRegistry``
path, samples MuJoCo states deterministically during motion, and composites the
same Agent/AttemptRecorder HUD layout (external observer + two robot POV tiles,
thinking snippets, tool calls/results, mode pill and verification verdict) plus
the exact dataset objective and one-shot/recovery status.

Outputs live outside the clean dataset:
  datasets/grpo_dataset_v2_videos/
    one_shot/<sample_id>.mp4
    recovery/<sample_id>.mp4
    manifest.json
    index.html
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zion_agent.app import HarnessApp  # noqa: E402
from zion_agent.config import AppConfig  # noqa: E402
from zion_agent.sim2real import sanitize_tool_result_dict  # noqa: E402
from zion_agent.testing.attempt_recorder import (  # noqa: E402
    OBSERVER_HEIGHT,
    OBSERVER_WIDTH,
    POV_HEIGHT,
    POV_WIDTH,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    AttemptRecorder,
)
from zion_agent.training.dataset_v2 import TaskRunner  # noqa: E402
from zion_agent.training.tasks_v2 import TASKS_V2  # noqa: E402

FPS = 12.0
INTRO_S = 0.85
PRE_TURN_S = 0.30
POST_TURN_S = 0.55
TRANSITION_S = 0.75
FINAL_S = 1.25


def _load_font(size: int):
    from PIL import ImageFont
    for p in ("/usr/share/fonts/TTF/DejaVuSansMono.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _recorded_payloads(row: dict[str, Any], start: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    msgs = row["messages"]
    j = start + 1
    while j < len(msgs) and msgs[j].get("role") == "tool":
        try:
            payload = json.loads(msgs[j].get("content") or "{}")
        except Exception:
            payload = {}
        out.append({"name": msgs[j].get("name"), "payload": payload})
        j += 1
    return out


def _clean_for_compare(obj: Any) -> Any:
    """Drop timing, identity and file-path values, keep model-facing observables."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            lk = str(k).lower()
            if lk in {
                "llm_images", "saved_path", "source_image_path", "overlay_path", "observations",
                "images", "frames", "depth_grid", "tracking", "thresholds", "latency_ms",
                "duration_ms", "elapsed_s", "started_at", "finished_at", "ts", "timestamp",
                "session_id", "request_id", "frame_id", "camera_frame_id", "robot_id", "arm_id",
                "provider", "backend_kind", "notes", "note", "image_width", "image_height",
            } or lk.endswith("_path") or ("path" in lk and lk != "path_length_m"):
                continue
            out[lk] = _clean_for_compare(v)
        return out
    if isinstance(obj, list):
        return [_clean_for_compare(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 5)
    return obj


def _compare_live_recorded(live_result: dict[str, Any], recorded_payload: dict[str, Any]) -> list[str]:
    live_payload = sanitize_tool_result_dict(live_result.get("raw") or {
        "ok": live_result.get("ok"), "tool": live_result.get("name"),
        "data": live_result.get("data") or {}, "error": live_result.get("error"),
    })
    diffs: list[str] = []
    if bool(live_payload.get("ok")) != bool(recorded_payload.get("ok")):
        diffs.append(f"ok live={live_payload.get('ok')} rec={recorded_payload.get('ok')}")
    le = live_payload.get("error") or {}
    re_ = recorded_payload.get("error") or {}
    if (le.get("code") if isinstance(le, dict) else None) != (re_.get("code") if isinstance(re_, dict) else None):
        diffs.append(f"error live={le} rec={re_}")
    live_data = _clean_for_compare(live_payload.get("data") or {})
    rec_data = _clean_for_compare(recorded_payload.get("data") or {})
    if live_data != rec_data:
        # Report top-level differing keys only (avoid noisy huge dumps).
        keys = sorted(set(live_data) | set(rec_data))
        bad = []
        for k in keys:
            if live_data.get(k) != rec_data.get(k):
                lv, rv = live_data.get(k), rec_data.get(k)
                bad.append(f"{k}: live={str(lv)[:80]} rec={str(rv)[:80]}")
            if len(bad) >= 5:
                break
        diffs.append("data differs: " + "; ".join(bad))
    return diffs


def _ordered_cameras(row: dict[str, Any], task: dict[str, Any]) -> list[str]:
    cams: list[str] = []
    for m in row["messages"]:
        for c in m.get("tool_calls") or []:
            name = c.get("name")
            args = c.get("arguments") or {}
            if name in ("get_depth_map", "localize_object", "get_image") and args.get("camera"):
                cam = str(args["camera"])
                if cam not in cams:
                    cams.append(cam)
            if name == "inspect_multiview":
                for cam in args.get("cameras") or []:
                    cam = str(cam)
                    if cam not in cams:
                        cams.append(cam)
    for cam in task.get("cameras") or []:
        if str(cam) not in cams:
            cams.append(str(cam))
    return cams


def _resolve_camera(name: str, available: list[str]) -> str | None:
    if name in available:
        return name
    stripped = name[:-4] if name.endswith("_rgb") else name
    for n in available:
        if n == name + "_rgb" or n[:-4] == stripped:
            return n
    keys = [k for k in stripped.split("_") if k]
    matches = [n for n in available if all(k.lower() in n.lower() for k in keys)]
    if matches:
        return sorted(matches, key=len)[0]
    if "overhead" in stripped:
        m = [n for n in available if "overhead" in n.lower()]
        if m:
            return m[0]
    if "wrist" in stripped:
        m = [n for n in available if "wrist" in n.lower()]
        if m:
            return m[0]
    return None


def _observer_camera(app: Any) -> dict[str, Any]:
    eng = app.engine
    try:
        objs = [o for o in eng.ground_truth_objects()
                if str(o.get("name") or "") != "__script_tool__" and o.get("position_m")]
    except Exception:
        objs = []
    if objs:
        pos = np.asarray([o["position_m"] for o in objs], dtype=float)
        cx, cy = float(np.median(pos[:, 0])), float(np.median(pos[:, 1]))
        cz = float(np.median(pos[:, 2]))
        spread = float(np.ptp(pos[:, 0]) + np.ptp(pos[:, 1])) if len(pos) > 1 else 0.35
        distance = float(np.clip(0.75 + spread * 0.85, 0.9, 1.9))
        lookat = [round(cx, 3), round(cy, 3), round(cz + 0.10, 3)]
    else:
        lookat = [0.28, 0.0, 0.30]
        distance = 1.15
    return {"lookat": lookat, "distance": round(distance, 3), "azimuth": 135.0, "elevation": -32.0}


class ReplaySampler:
    """Capture periodic MuJoCo states plus the matching HUD state snapshot."""

    def __init__(self, engine: Any, recorder: AttemptRecorder, fps: float):
        self.engine = engine
        self.recorder = recorder
        self.fps = float(fps)
        self.period = 1.0 / self.fps
        self.frames: list[dict[str, Any]] = []
        self._next_t: float | None = None
        self._orig_step = None

    def install(self) -> None:
        orig = self.engine._step_locked

        def wrapped(n: int = 1) -> None:
            if n <= 1:
                orig(n)
                self._maybe_capture()
            else:
                for _ in range(int(n)):
                    orig(1)
                    self._maybe_capture()

        self._orig_step = orig
        self.engine._step_locked = wrapped

    def uninstall(self) -> None:
        if self._orig_step is not None:
            self.engine._step_locked = self._orig_step
            self._orig_step = None

    def snapshot(self) -> dict[str, Any]:
        with self.recorder._lock:
            return {
                "mode": self.recorder._current_mode,
                "thoughts": list(self.recorder._thoughts),
                "tools": copy.deepcopy(list(self.recorder._tool_calls)),
                "verification": copy.deepcopy(self.recorder._verification),
                "script_status": self.recorder._script_status,
                "hud_note": self.recorder._hud_note,
                "status": self.recorder._status,
            }

    def _append(self) -> None:
        self.frames.append({
            "qpos": self.engine.data.qpos.copy(),
            "snap": self.snapshot(),
            "sim_t": float(self.engine.data.time),
        })

    def _maybe_capture(self) -> None:
        t = float(self.engine.data.time)
        if self._next_t is None:
            self._next_t = t
        if t + 1e-12 >= self._next_t - 1e-9:
            self._append()
            self._next_t = t + self.period

    def add_dwell(self, seconds: float) -> None:
        n = max(1, int(round(float(seconds) * self.fps)))
        qpos = self.engine.data.qpos.copy()
        snap = self.snapshot()
        for _ in range(n):
            self.frames.append({"qpos": qpos.copy(), "snap": copy.deepcopy(snap),
                                "sim_t": float(self.engine.data.time)})
        # Capture immediately on the next physics step after a dwell.
        self._next_t = float(self.engine.data.time) - self.period


def _mark_masked_failures(recorder: AttemptRecorder, results: list[dict[str, Any]], n_calls: int) -> None:
    """For masked failed-history calls, show failed/infeasible results clearly in the HUD."""
    with recorder._lock:
        entries = list(recorder._tool_calls)[-n_calls:]
        for res, entry in zip(results, entries):
            data = res.get("data") if isinstance(res.get("data"), dict) else {}
            err = res.get("error")
            failed = (not res.get("ok")) or (data.get("converged") is False) or (data.get("reached") is False)
            if failed:
                entry["ok"] = False
                if err:
                    code = err.get("code") if isinstance(err, dict) else str(err)
                    if code and "→" not in str(entry.get("args")):
                        entry["args"] = (str(entry.get("args", "")) + f" → {code}")[:220]
                elif data.get("converged") is False:
                    entry["args"] = (str(entry.get("args", "")) + " → converged=false")[:220]
                elif data.get("reached") is False:
                    entry["args"] = (str(entry.get("args", "")) + " → reached=false")[:220]


def render_episode(row: dict[str, Any], seeds: dict[str, Any], out_dir: Path,
                   fps: float, overwrite: bool) -> dict[str, Any]:
    sample_id = str(row["sample_id"])
    label = str(row["label"])
    task_id = str(row["metadata"]["task_id"])
    objective = str(row["objective"])
    task = {"task_id": task_id, **TASKS_V2[task_id]}
    subdir = out_dir / label
    subdir.mkdir(parents=True, exist_ok=True)
    out_path = subdir / f"{sample_id}.mp4"
    if out_path.is_file() and not overwrite:
        return {"sample_id": sample_id, "label": label, "video": str(out_path), "skipped": True}

    work = Path(tempfile.mkdtemp(prefix=f"vid2_{task_id}_", dir="/tmp/opencode"))
    data_dir = work / "app_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig()
    cfg.robot = f"sim://rebot_b601_rs/{task_id}"
    cfg.storage.data_dir = str(data_dir)
    cfg.storage.config_file = str(data_dir / "config.yaml")
    cfg.perception.provider = "fallback"
    cfg.vla.backend = "none"
    cfg.sim.render_width = 320
    cfg.sim.render_height = 240
    app = HarnessApp(cfg)
    app.start()
    t_start = time.time()
    try:
        runner = TaskRunner(app, task_id, task, data_dir)
        runner.reset_and_seed(seeds)
        session = runner._new_session(objective, seeds)
        observer_cam = _observer_camera(app)
        recorder = AttemptRecorder(
            app, sample_id, attempt=1, session=session, output_root=work / "bundle",
            fps=fps, mode="Idle", auto_start=False, observer_camera=observer_cam,
        )
        recorder._status = "dataset replay"
        sampler = ReplaySampler(app.engine, recorder, fps)
        engine = app.engine
        n_calls = sum(len(m.get("tool_calls") or []) for m in row["messages"])
        masked_ids: list[str] = []
        for ann in row.get("loss_masks") or []:
            masked_ids.extend(str(x) for x in (ann.get("masked_tool_call_ids") or []))
        if label == "one_shot":
            recorder.set_hud_note(f"ONE-SHOT · verified shortest path · {n_calls} calls")
        else:
            recorder.set_hud_note("RECOVERY · masked failed history (loss_mask=0, not trained)")

        sampler.add_dwell(INTRO_S)
        sampler.install()

        replay_mismatches: list[dict[str, Any]] = []
        masked_history_diffs: list[dict[str, Any]] = []
        turns_replayed = 0
        calls_replayed = 0
        masked_calls_seen = 0
        seen_masked = False
        recovery_started = False
        final_text = ""
        msgs = row["messages"]
        for idx, msg in enumerate(msgs):
            if msg.get("role") != "assistant":
                continue
            calls = msg.get("tool_calls") or []
            text = str(msg.get("content") or "")
            if not calls:
                final_text = text
                continue
            ann = row["loss_masks"][idx] if idx < len(row["loss_masks"]) else {}
            masked = bool(ann.get("masked_tool_call_ids")) or not bool(ann.get("train"))
            if masked:
                seen_masked = True
                masked_calls_seen += len(calls)
                if label == "recovery":
                    recorder.set_hud_note("RECOVERY · masked failed history (loss_mask=0, not trained)")
            else:
                if label == "recovery" and seen_masked and not recovery_started:
                    # Mirror the real recovery: clean reset/reseed before the successful retry,
                    # while keeping recorder state/events clean (the internal reset is not a
                    # dataset instruction and must not appear in the HUD tool list).
                    unsub = recorder._unsub
                    if unsub is not None:
                        try:
                            unsub()
                        except Exception:
                            pass
                        recorder._unsub = None
                    try:
                        runner.reset_and_seed(seeds)
                    finally:
                        recorder._unsub = app.events.subscribe(recorder._on_event)
                    sampler._next_t = float(engine.data.time) - sampler.period
                    recorder.set_hud_note("RECOVERY · clean-reset retry · successful path (trainable)")
                    recovery_started = True
                if label == "one_shot":
                    recorder.set_hud_note(f"ONE-SHOT · verified shortest path · {n_calls} calls")

            recorder.add_thought(text)
            sampler.add_dwell(PRE_TURN_S)
            payload = [{"id": f"vid_t{turns_replayed}_{i}", "name": c["name"],
                        "arguments": copy.deepcopy(c.get("arguments") or {})}
                       for i, c in enumerate(calls)]
            out = session.submit_tool_calls(payload, assistant_text=text, metadata={"video_replay": True})
            results = list(out.get("results") or [])
            calls_replayed += len(calls)
            turns_replayed += 1
            if masked:
                _mark_masked_failures(recorder, results, len(results))
            recorded = _recorded_payloads(row, idx)
            if len(recorded) != len(results):
                (masked_history_diffs if masked else replay_mismatches).append(
                    {"turn": idx, "reason": f"tool_count live={len(results)} rec={len(recorded)}"})
            for live_res, rec in zip(results, recorded):
                diffs = _compare_live_recorded(live_res, rec.get("payload") or {})
                if diffs:
                    item = {
                        "turn": idx, "masked": masked, "tool": live_res.get("name"),
                        "recorded_tool": rec.get("name"), "diffs": diffs,
                    }
                    (masked_history_diffs if masked else replay_mismatches).append(item)
            sampler.add_dwell(POST_TURN_S)

        # Final assistant text, verification badge and dwell.
        recorder.set_mode("Verification", detail="dataset replay verified", lock=False)
        if final_text:
            recorder.add_thought(final_text)
        verification = (row.get("metadata") or {}).get("verification") or {}
        note = f"{label} · {n_calls} tool calls · exact dataset replay"
        if label == "recovery":
            note += f" · {masked_calls_seen} masked failed calls"
        recorder.set_verification(outcome="success", verified=bool(verification.get("verified", True)), note=note)
        if label == "recovery":
            recorder.set_hud_note("RECOVERY · successful shortest path · masked failed history excluded from loss")
        else:
            recorder.set_hud_note(f"ONE-SHOT · verified shortest path · {n_calls} calls")
        sampler.add_dwell(FINAL_S)
        sampler.uninstall()

        # Resolve POV camera names from the actual model-facing cameras used by the row.
        available = list(engine.camera_names())
        ordered = _ordered_cameras(row, task)
        pov_names: list[str] = []
        for cam in ordered:
            resolved = _resolve_camera(cam, available)
            if resolved and resolved not in pov_names:
                pov_names.append(resolved)
            if len(pov_names) >= 2:
                break
        for n in available:
            if n not in pov_names:
                pov_names.append(n)
            if len(pov_names) >= 2:
                break
        pov_names = pov_names[:2]
        if not pov_names:
            raise RuntimeError(f"No POV cameras available for {sample_id}")

        # Determine which frame ranges are masked vs trainable for the header note snapshot.
        frames = sampler.frames
        if not frames:
            raise RuntimeError(f"No frames captured for {sample_id}")
        tmp_mp4 = work / "video.mp4"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}", "-r", str(fps), "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-profile:v", "baseline", "-level", "3.1", "-bf", "0", "-g", "24",
            "-pix_fmt", "yuv420p", "-video_track_timescale", "1000",
            "-movflags", "+faststart", str(tmp_mp4),
        ]
        ff = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        t_render = time.time()
        for fi, fr in enumerate(frames):
            with engine.lock:
                engine.data.qpos[:] = fr["qpos"]
                mujoco.mj_forward(engine.model, engine.data)
            obs, _ = engine.render_observer(
                width=OBSERVER_WIDTH, height=OBSERVER_HEIGHT,
                lookat=observer_cam["lookat"], distance=float(observer_cam["distance"]),
                azimuth=float(observer_cam["azimuth"]), elevation=float(observer_cam["elevation"]),
                show_contacts=False,
            )
            canvas = np.full((VIDEO_HEIGHT, VIDEO_WIDTH, 3), 14, dtype=np.uint8)
            canvas[:, :OBSERVER_WIDTH] = recorder._resize_tile(np.asarray(obs, dtype=np.uint8),
                                                                OBSERVER_WIDTH, OBSERVER_HEIGHT)
            for ti in range(2):
                x0 = OBSERVER_WIDTH
                y0 = ti * POV_HEIGHT
                if ti < len(pov_names):
                    rgb, _ = engine.render(pov_names[ti], width=POV_WIDTH, height=POV_HEIGHT)
                    canvas[y0:y0 + POV_HEIGHT, x0:x0 + POV_WIDTH] = recorder._resize_tile(
                        np.asarray(rgb, dtype=np.uint8), POV_WIDTH, POV_HEIGHT)
                    recorder._label_tile(canvas, x0, y0,
                                         f"ROBOT POV · {pov_names[ti]} (model-facing)")
                else:
                    canvas[y0:y0 + POV_HEIGHT, x0:x0 + POV_WIDTH] = recorder._placeholder(
                        POV_WIDTH, POV_HEIGHT, "No second robot camera")
            recorder._label_tile(
                canvas, 0, OBSERVER_HEIGHT - 22,
                "EXTERNAL OBSERVER (operator/post-attempt only — never sent to model)")
            snap = fr["snap"]
            with recorder._lock:
                recorder._current_mode = snap["mode"]
                recorder._thoughts = deque(snap["thoughts"][-4:], maxlen=4)
                recorder._tool_calls = deque(copy.deepcopy(snap["tools"][-6:]), maxlen=6)
                recorder._verification = copy.deepcopy(snap["verification"])
                recorder._script_status = snap["script_status"]
                recorder._hud_note = snap["hud_note"]
                recorder._status = "dataset replay"
                recorder._started_at = 0.0
                recorder._stopped_at = fi / fps
                recorder._frame_count = fi + 1
                recorder._fps = fps
            frame = recorder._composite_hud(canvas)
            if ff.stdin is not None:
                ff.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        if ff.stdin is not None:
            ff.stdin.close()
        try:
            ff.wait(timeout=180)
        except Exception:
            ff.kill()
        err = ff.stderr.read() if ff.stderr is not None else b""
        if ff.returncode != 0:
            raise RuntimeError(f"ffmpeg failed for {sample_id}: {err.decode('utf-8', 'replace')[-400:]}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp_mp4), str(out_path))
        render_s = time.time() - t_render
        total_s = time.time() - t_start
        entry = {
            "sample_id": sample_id,
            "label": label,
            "task_id": task_id,
            "objective": objective,
            "video": str(out_path.relative_to(out_dir)),
            "resolution": [VIDEO_WIDTH, VIDEO_HEIGHT],
            "fps": fps,
            "frames": len(frames),
            "duration_s": round(len(frames) / fps, 3),
            "thinking_turns": turns_replayed,
            "tool_calls": calls_replayed,
            "masked_failed_calls": masked_calls_seen,
            "recorded_tool_calls": n_calls,
            "recorded_masked_call_ids": masked_ids,
            "pov_cameras": pov_names,
            "observer_camera": observer_cam,
            "verification": verification,
            "replay_result_mismatches": replay_mismatches[:20],
            "masked_history_result_differences": masked_history_diffs[:20],
            "replay_exact": len(replay_mismatches) == 0,
            "render_s": round(render_s, 2),
            "elapsed_s": round(total_s, 2),
        }
        print(f"[{sample_id}] {label} frames={len(frames)} dur={entry['duration_s']}s "
              f"calls={calls_replayed} masked={masked_calls_seen} "
              f"mismatches={len(replay_mismatches)} ({total_s:.1f}s)", flush=True)
        if replay_mismatches:
            for m in replay_mismatches[:3]:
                print("   MISMATCH", json.dumps(m, default=str)[:400], flush=True)
        if masked_history_diffs:
            print(f"   masked-history compacted-result notes: {len(masked_history_diffs)} (trainable replay exact)", flush=True)
        return entry
    finally:
        try:
            app.shutdown()
        except Exception:
            pass
        shutil.rmtree(work, ignore_errors=True)


def _write_index(out_dir: Path, entries: list[dict[str, Any]]) -> None:
    rec = [e for e in entries if e.get("label") == "recovery"]
    one = [e for e in entries if e.get("label") == "one_shot"]

    def card(e: dict[str, Any]) -> str:
        note = (f"masked failed calls: {e['masked_failed_calls']} · " if e["label"] == "recovery" else "")
        var_en = "".join(f"<li>{p}</li>" for p in (e.get("prompt_variations") or []))
        var_pt = "".join(f"<li>{p}</li>" for p in (e.get("prompt_variations_pt_br") or []))
        var_html = (f'<div class="var"><strong>Prompt variations:</strong><ul>{var_en}</ul></div>' if var_en else "")
        pt_html = (f'<div class="var ptbr"><strong>Variações em português (pt-BR):</strong><ul>{var_pt}</ul></div>' if var_pt else "")
        return (
            f'<div class="card {e["label"]}"><h3>{e["sample_id"]}</h3>'
            f'<div class="meta">{e["label"]} · {e["tool_calls"]} dataset calls · '
            f'{note}{e["duration_s"]}s · replay_exact={e["replay_exact"]}</div>'
            f'<div class="obj">{e["objective"]}</div>{var_html}{pt_html}'
            f'<video controls preload="metadata" src="{e["video"]}"></video></div>'
        )

    html = (
        '<!doctype html><html><head><meta charset="utf-8"><title>Clean v2 dataset HUD videos</title>'
        '<style>body{font-family:system-ui,sans-serif;background:#0e1218;color:#e6edf6;margin:20px}'
        'h1{margin-bottom:4px}.sub{color:#9fb0c8;margin-bottom:18px}'
        'h2{margin-top:28px;border-bottom:1px solid #2b3544;padding-bottom:6px}'
        '.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:16px}'
        '.card{background:#161c25;border:1px solid #2b3544;border-radius:10px;padding:12px}'
        '.card.recovery{border-color:#9a6b1f}.card h3{margin:0 0 4px;font-size:15px}'
        '.meta{color:#9fb0c8;font-size:12px;margin-bottom:4px}.obj{font-size:12px;color:#c9d7e8;margin-bottom:8px}.var{font-size:12px;color:#ddd6fe;background:#1e1733;border-left:3px solid #8b5cf6;padding:6px 8px;margin-bottom:8px}.var.ptbr{color:#cffafe;background:#102329;border-left-color:#06b6d4}.var ul{margin:4px 0 0 18px;padding:0}.var li{margin:2px 0}'
        'video{width:100%;border-radius:6px;background:#000}</style></head><body>'
        '<h1>Clean shortest-valid-path dataset v2 — exact-instruction HUD videos</h1>'
        '<div class="sub">Exact dataset tool calls replayed through production HarnessApp/POVSession/ToolRegistry '
        'from clean reset/reseed. HUD: Agent/AttemptRecorder layout (observer + model-facing robot POVs, '
        'thinking snippets, tool calls/results, mode, verification). Recovery videos show masked failed history '
        '(loss_mask=0) followed by a clean-reset successful retry.</div>'
        f'<h2>Recovery ({len(rec)})</h2><div class="grid">{"".join(card(e) for e in rec)}</div>'
        f'<h2>One-shot ({len(one)})</h2><div class="grid">{"".join(card(e) for e in one)}</div>'
        '</body></html>'
    )
    (out_dir / "index.html").write_text(html, encoding="utf-8")


def _render_row_worker(payload: tuple[dict[str, Any], dict[str, Any], str, float, bool]) -> dict[str, Any]:
    row, seeds, out_dir, fps, overwrite = payload
    sid = str(row["sample_id"])
    try:
        return render_episode(row, seeds, Path(out_dir), float(fps), bool(overwrite))
    except Exception as exc:  # keep other video renders running
        import traceback
        traceback.print_exc()
        return {"sample_id": sid, "label": row["label"],
                "task_id": row["metadata"]["task_id"],
                "error": f"{type(exc).__name__}: {exc}", "video": None}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=str(ROOT / "datasets" / "grpo_dataset_v2"))
    ap.add_argument("--out", default=str(ROOT / "datasets" / "grpo_dataset_v2_videos"))
    ap.add_argument("--samples", nargs="*", default=None)
    ap.add_argument("--fps", type=float, default=FPS)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workers", type=int, default=1,
                    help="Parallel isolated video renderer processes (each starts its own HarnessApp).")
    args = ap.parse_args(argv)
    dataset = Path(args.dataset)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in (dataset / "sft.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    seeds_map = manifest["reproducibility"]["episodes"]
    if args.samples:
        wanted = set(args.samples)
        rows = [r for r in rows if r["sample_id"] in wanted or r["metadata"]["task_id"] in wanted]
    # Keep recovery first, then one_shot, deterministic by sample id.
    rows.sort(key=lambda r: (0 if r["label"] == "recovery" else 1, r["sample_id"]))
    results: list[dict[str, Any]] = []
    manifest_path = out_dir / "manifest.json"
    prev_entries: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file():
        try:
            prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for e in prev_manifest.get("episodes") or []:
                if e.get("sample_id") and e.get("video"):
                    prev_entries[str(e["sample_id"])] = e
        except Exception:
            prev_entries = {}

    def _reuse_existing(e: dict[str, Any]) -> dict[str, Any]:
        return prev_entries.get(str(e.get("sample_id")), e)

    def _write_progress() -> None:
        ordered = sorted(results, key=lambda e: (
            0 if e.get("label") == "recovery" else 1, str(e.get("sample_id") or "")))
        manifest_path.write_text(json.dumps({
            "schema": "zion_agent.dataset_v2_hud_videos.v1",
            "dataset": str(dataset),
            "fps": float(args.fps),
            "resolution": [VIDEO_WIDTH, VIDEO_HEIGHT],
            "episodes": ordered,
            "complete": len(results) == len(rows),
        }, indent=2, default=str), encoding="utf-8")
        if all(r.get("video") for r in ordered):
            _write_index(out_dir, ordered)

    workers = max(1, int(args.workers))
    if workers > 1 and len(rows) > 1:
        ctx = multiprocessing.get_context("spawn")
        payloads = [(row, seeds_map[row["sample_id"]], str(out_dir), float(args.fps),
                     bool(args.overwrite)) for row in rows]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            future_map = {pool.submit(_render_row_worker, p): p[0]["sample_id"] for p in payloads}
            for fut in concurrent.futures.as_completed(future_map):
                sid = future_map[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = {"sample_id": sid, "error": f"{type(exc).__name__}: {exc}", "video": None}
                if res.get("skipped"):
                    res = _reuse_existing(res)
                results.append(res)
                _write_progress()
    else:
        for i, row in enumerate(rows):
            sid = row["sample_id"]
            print(f"=== [{i+1}/{len(rows)}] {sid} ({row['label']}) ===", flush=True)
            try:
                res = render_episode(row, seeds_map[sid], out_dir, float(args.fps), bool(args.overwrite))
            except Exception as exc:
                import traceback
                traceback.print_exc()
                res = {"sample_id": sid, "label": row["label"], "task_id": row["metadata"]["task_id"],
                       "error": f"{type(exc).__name__}: {exc}", "video": None}
            if res.get("skipped"):
                res = _reuse_existing(res)
            results.append(res)
            _write_progress()
    print(f"DONE {len(results)} videos -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
