"""Per-attempt MP4 recording, HUD compositing and diagnostic bundles.

Every task attempt can be recorded without the desktop UI (headless) using this
module.  The recorder captures the **real** MuJoCo engine state on a dedicated
worker thread:

* left panel  – external observer free camera (operator / post-attempt debug only),
* right top   – robot POV RGB camera from the actual model-facing camera,
* right bottom– second robot POV camera (e.g. wrist) or a depth-derived preview.

A translucent top-left HUD (OpenCode-inspired) is composited into every frame
with compact thinking snippets, recent tool calls/arguments/status, the active
mode (``SAM 3.1`` / ``Code as Policy`` / ``SmolVLA`` / ``Verification``) and the
verification verdict.  Frames are piped to ``ffmpeg`` (H.264 MP4, yuv420p,
faststart).

On :meth:`AttemptRecorder.stop` the recorder writes a self-contained diagnostic
bundle under ``data/testing/attempts/<task_id>/attempt_<NN>/`` with: meta,
initial/final state, model-facing context/prompt/tools, tool call trace,
copied observation images, SAM 3.1 perception metadata (masks stay as compact
RLE metadata; no standalone black-and-white mask images are written),
Code-as-Policy source/execution records, logs/events, verification, diagnosis
and (only when supplied post-attempt) privileged ground-truth diagnostics.
Privileged data never enters model-facing context.
"""

from __future__ import annotations

import copy
import json
import logging
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

BUNDLE_FORMAT = "zion_agent.attempt_bundle.v1"
# Headless composed video dimensions (observer + two robot POV tiles).
VIDEO_WIDTH = 960
VIDEO_HEIGHT = 480
OBSERVER_WIDTH = 640
OBSERVER_HEIGHT = 480
POV_WIDTH = 320
POV_HEIGHT = 240

_MODE_COLORS = {
    "SAM 3.1": (46, 196, 235),
    "Code as Policy": (104, 220, 120),
    "SmolVLA": (255, 176, 72),
    "VLA (NOT SmolVLA)": (255, 176, 72),
    "Verification": (196, 143, 255),
    "Tool Control": (130, 190, 255),
    "Idle": (160, 167, 180),
}
_VERDICT_COLORS = {
    "success": (88, 214, 120),
    "successful_with_recovery": (88, 214, 120),
    "partial_success": (255, 196, 84),
    "failure": (255, 104, 104),
    "inconclusive": (190, 196, 206),
    "pending": (190, 196, 206),
}

_TOOL_MODE_MAP = {
    "localize_object": "SAM 3.1",
    "get_perception_status": "SAM 3.1",
    "get_segmentation_overlay": "SAM 3.1",
    "probe_geometry": "SAM 3.1",
    "get_depth_map": "SAM 3.1",
    "execute_python": "Code as Policy",
    "run_script": "Code as Policy",
    "save_script": "Code as Policy",
    "list_scripts": "Code as Policy",
    "get_script": "Code as Policy",
    "verify_grasp": "Verification",
    "check_collision": "Verification",
    "plan_trajectory": "Verification",
    "solve_ik": "Verification",
}
_SMOLVLA_TOOLS = {"wam_act", "stop_wam", "wam_wait", "wam_status", "wam_list_executions"}
_MOTION_TOOLS = {
    "move_to_pose",
    "move_linear",
    "move_relative",
    "move_to_joints",
    "move_joint",
    "move_trajectory",
    "move_home",
    "move_ready",
    "grasp_object",
    "set_gripper",
}


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _load_font(size: int, bold: bool = False, mono: bool = False) -> Any:
    """Load a readable system font, falling back to Pillow's bitmap default."""
    candidates: list[str] = []
    if mono:
        candidates += [
            "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
        if bold:
            candidates.insert(0, "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf")
    else:
        candidates += [
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for path in candidates:
        try:
            if Path(path).exists():
                return ImageFont.truetype(path, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default()
    except Exception:  # pragma: no cover
        return None


def _fit_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: int) -> str:
    """Truncate ``text`` with an ellipsis so it fits ``max_width`` pixels."""
    text = " ".join(str(text).split())
    if not text:
        return ""
    try:
        if draw.textlength(text, font=font) <= max_width:
            return text
    except Exception:
        if len(text) * 7 <= max_width:
            return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        try:
            w = draw.textlength(text[:mid] + "…", font=font)
        except Exception:
            w = (mid + 1) * 7
        if w <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return (text[:lo].rstrip() + "…") if lo < len(text) else text


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: int, max_lines: int = 2) -> list[str]:
    """Word-wrap compact text into at most ``max_lines`` fitted lines."""
    words = " ".join(str(text).split()).split(" ")
    lines: list[str] = []
    cur = ""
    for word in words:
        probe = (cur + " " + word).strip()
        try:
            w = draw.textlength(probe, font=font)
        except Exception:
            w = len(probe) * 7
        if w <= max_width or not cur:
            cur = probe
        else:
            lines.append(cur)
            cur = word
            if len(lines) >= max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    if not lines:
        return []
    if len(lines) == max_lines:
        consumed = " ".join(lines)
        if len(consumed.split()) < len(words):
            lines[-1] = _fit_text(draw, lines[-1] + " …", font, max_width)
    return [_fit_text(draw, ln, font, max_width) for ln in lines]


def _mask_from_rle(rle: dict[str, Any]) -> np.ndarray | None:
    """Decode COCO-style uncompressed column-major RLE into a boolean mask."""
    try:
        size = rle.get("size")
        if not size or len(size) != 2:
            return None
        h, w = int(size[0]), int(size[1])
        flat = np.zeros(h * w, dtype=bool)
        pos = 0
        val = False
        for c in rle.get("counts") or []:
            c = int(c)
            if c < 0 or pos + c > flat.size:
                return None
            if val and c:
                flat[pos : pos + c] = True
            pos += c
            val = not val
        if pos != flat.size:
            return None
        return flat.reshape((h, w), order="F")
    except Exception:
        return None


def _strip_base64(obj: Any) -> Any:
    """Recursively replace huge base64 payloads while preserving structure."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for key, val in obj.items():
            if key in ("image_base64", "data") and isinstance(val, str) and len(val) > 256:
                out[key] = f"<base64 omitted: {len(val)} chars>"
            else:
                out[key] = _strip_base64(val)
        return out
    if isinstance(obj, list):
        return [_strip_base64(v) for v in obj]
    return obj


def _collect_paths(obj: Any, keys: tuple[str, ...] = ()) -> list[str]:
    """Collect existing file paths referenced by common image/observation keys."""
    out: list[str] = []
    path_keys = keys or (
        "saved_path",
        "overlay_path",
        "source_image_path",
        "npy_path",
        "path",
        "image_path",
        "depth_path",
    )
    if isinstance(obj, dict):
        for key, val in obj.items():
            if key in path_keys and isinstance(val, str) and val and Path(val).is_file():
                out.append(val)
            elif key in ("llm_images", "images") and isinstance(val, list):
                for item in val:
                    if isinstance(item, dict):
                        p = item.get("path")
                        if isinstance(p, str) and Path(p).is_file():
                            out.append(p)
                    elif isinstance(item, str) and Path(item).is_file():
                        out.append(item)
            elif isinstance(val, (dict, list)):
                out.extend(_collect_paths(val, keys))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_collect_paths(item, keys))
    return out


class AttemptRecorder:
    """Record one task attempt to HUD-annotated MP4 + diagnostic bundle.

    Args:
        app: :class:`~zion_agent.app.HarnessApp` (or compatible double).
        task_id: Stable task identifier used for the attempt folder.
        attempt: Attempt number (1-based); ``None`` picks the next unused number.
        session: Optional :class:`~zion_agent.testing.interaction.POVSession` whose
            assistant messages provide thinking snippets and whose trace is saved.
        output_root: Override root directory (default ``<data_dir>/testing/attempts``).
        fps: Capture/encode frames per second (default 5).
        mode_lock: Initial mode and whether to lock it (for the SmolVLA clip).
        auto_start: Start the capture thread/ffmpeg immediately.
    """

    def __init__(
        self,
        app: Any,
        task_id: str,
        attempt: int | None = None,
        *,
        session: Any = None,
        output_root: str | Path | None = None,
        fps: float = 5.0,
        mode: str = "Idle",
        mode_lock: bool = False,
        auto_start: bool = True,
        observer_camera: dict[str, Any] | None = None,
    ):
        self.app = app
        self.task_id = str(task_id).strip() or "task"
        safe_task = "".join(c if c.isalnum() or c in "_-." else "_" for c in self.task_id)
        self._task_slug = safe_task
        root = Path(output_root) if output_root else Path(app.data_dir) / "testing" / "attempts" / safe_task
        root.mkdir(parents=True, exist_ok=True)
        if attempt is None:
            existing = []
            for p in root.glob("attempt_*"):
                try:
                    existing.append(int(p.name.split("_", 1)[1]))
                except Exception:
                    continue
            attempt = (max(existing) + 1) if existing else 1
        self.attempt = int(attempt)
        self.bundle_dir = root / f"attempt_{self.attempt:02d}"
        self.bundle_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("frames", "observations", "perception", "scripts", "logs"):
            (self.bundle_dir / sub).mkdir(parents=True, exist_ok=True)
        self.session = session
        self.fps = max(1.0, float(fps))
        self._observer_cam = dict(
            observer_camera
            or {
                "lookat": [0.28, 0.0, 0.16],
                "distance": 1.15,
                "azimuth": 130.0,
                "elevation": -35.0,
            }
        )
        self._lock = threading.RLock()
        self._current_mode = mode
        self._mode_locked = bool(mode_lock)
        self._mode_history: list[dict[str, Any]] = []
        self._thoughts: deque[str] = deque(maxlen=4)
        self._last_session_message_count = 0
        self._tool_calls: deque[dict[str, Any]] = deque(maxlen=6)
        self._pending_tools: dict[str, deque[dict[str, Any]]] = {}
        self._script_status = ""
        self._hud_note = ""
        self._verification: dict[str, Any] = {"outcome": "pending", "verified": None, "note": ""}
        self._status = "running"
        self._started_at = time.time()
        self._stopped_at: float | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._ffmpeg: subprocess.Popen | None = None
        self._video_path = self.bundle_dir / "attempt.mp4"
        self._video_error = ""
        self._frame_count = 0
        self._encoded_frames = 0
        self._last_keyframe_ts = 0.0
        self._last_frame_wall: float | None = None
        self._keyframes: list[str] = []
        self._capture_errors: list[str] = []
        self._initial_state = self._snapshot_state()
        self._unsub = None
        try:
            self._unsub = app.events.subscribe(self._on_event)
        except Exception:  # pragma: no cover - event bus optional in doubles
            self._unsub = None
        self._set_mode(mode, reason="init", lock=mode_lock)
        if auto_start:
            self.start()

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    @property
    def mode(self) -> str:
        with self._lock:
            return self._current_mode

    @property
    def is_recording(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def start(self) -> dict[str, Any]:
        """Start the capture thread and ffmpeg encoder (idempotent)."""
        with self._lock:
            if self._thread is not None:
                return {"ok": True, "bundle_dir": str(self.bundle_dir), "already_started": True}
            self._started_at = time.time()
            self._stop_event.clear()
            self._start_ffmpeg()
            self._thread = threading.Thread(target=self._capture_loop, name="attempt-recorder", daemon=True)
            self._thread.start()
            return {"ok": True, "bundle_dir": str(self.bundle_dir), "video_path": str(self._video_path)}

    def _start_ffmpeg(self) -> None:
        if shutil.which("ffmpeg") is None:
            self._video_error = "ffmpeg executable not found; keyframes are still saved"
            return
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self._video_path),
        ]
        try:
            self._ffmpeg = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
            )
        except Exception as exc:  # pragma: no cover - environment dependent
            self._video_error = f"could not launch ffmpeg: {exc}"
            self._ffmpeg = None

    def stop(
        self,
        *,
        verification: dict[str, Any] | None = None,
        diagnosis: dict[str, Any] | None = None,
        privileged: dict[str, Any] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Stop capture, finalise the MP4 and write the diagnostic bundle."""
        with self._lock:
            if self._stopped_at is not None:
                return self.summary()
            if verification is not None:
                self.set_verification(
                    outcome=str(verification.get("outcome") or verification.get("classification") or "inconclusive"),
                    verified=verification.get("verified"),
                    note=str(verification.get("reason") or verification.get("message") or ""),
                )
            self._status = "completed"
            self._stop_event.set()
            thread = self._thread
        if thread is not None:
            thread.join(timeout=max(10.0, 4.0 / self.fps + 6.0))
        with self._lock:
            self._close_ffmpeg()
            self._stopped_at = time.time()
            if self._unsub is not None:
                try:
                    self._unsub()
                except Exception:
                    pass
                self._unsub = None
        self._final_state = self._snapshot_state()
        summary = self._write_bundle(verification=verification, diagnosis=diagnosis, privileged=privileged, meta=meta)
        return summary

    def attach_verification(
        self,
        verification: dict[str, Any],
        *,
        diagnosis: dict[str, Any] | None = None,
        privileged: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist/update verification + post-attempt diagnosis after recording stopped."""
        outcome = str(verification.get("outcome") or verification.get("classification") or "inconclusive")
        self.set_verification(
            outcome=outcome,
            verified=verification.get("verified"),
            note=str(verification.get("reason") or verification.get("message") or ""),
        )
        paths = []
        for name, payload in (("verification.json", verification), ("diagnosis.json", diagnosis)):
            if payload is not None:
                p = self.bundle_dir / name
                p.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
                paths.append(str(p))
        if privileged is not None:
            p = self.bundle_dir / "privileged_post_attempt.json"
            p.write_text(
                json.dumps(
                    {
                        "note": "POST-ATTEMPT privileged diagnostics only; never supplied to the model under test.",
                        **privileged,
                    },
                    indent=2,
                    default=_json_default,
                ),
                encoding="utf-8",
            )
            paths.append(str(p))
        return {"ok": True, "bundle_dir": str(self.bundle_dir), "files": paths}

    def summary(self) -> dict[str, Any]:
        """JSON-serialisable status/result summary for this attempt."""
        with self._lock:
            return {
                "ok": True,
                "task_id": self.task_id,
                "attempt": self.attempt,
                "bundle_dir": str(self.bundle_dir),
                "video_path": str(self._video_path) if self._video_path.exists() else "",
                "video_error": self._video_error,
                "frames_captured": self._frame_count,
                "encoded_frames": self._encoded_frames,
                "keyframes": list(self._keyframes),
                "duration_s": round((self._stopped_at or time.time()) - self._started_at, 3),
                "mode": self._current_mode,
                "tool_calls": len(self._tool_calls),
                "verification": dict(self._verification),
            }

    # ------------------------------------------------------------------ #
    # Live state updates
    # ------------------------------------------------------------------ #

    def set_mode(self, mode: str, *, detail: str = "", lock: bool | None = None) -> None:
        """Set the active mode shown in the HUD (optionally locking it)."""
        self._set_mode(mode, reason=detail or "explicit", lock=lock)

    def _set_mode(self, mode: str, *, reason: str = "", lock: bool | None = None) -> None:
        with self._lock:
            if lock is not None:
                self._mode_locked = bool(lock)
            mode = str(mode or "Idle")
            changed = mode != self._current_mode
            self._current_mode = mode
            if changed or not self._mode_history:
                self._mode_history.append({"ts": time.time(), "mode": mode, "reason": reason})
                if len(self._mode_history) > 200:
                    self._mode_history = self._mode_history[-200:]

    def add_thought(self, text: str) -> None:
        """Append a compact model/operator thinking snippet for the HUD."""
        text = " ".join(str(text or "").split())
        if not text:
            return
        with self._lock:
            if self._thoughts and self._thoughts[-1] == text:
                return
            self._thoughts.append(text[:400])

    def set_script_status(self, text: str) -> None:
        """Set the Code-as-Policy status line shown in the HUD."""
        with self._lock:
            self._script_status = " ".join(str(text or "").split())[:240]

    def set_hud_note(self, text: str) -> None:
        """Set an optional short context/label line shown in the HUD."""
        with self._lock:
            self._hud_note = " ".join(str(text or "").split())[:220]

    def set_verification(self, *, outcome: str, verified: bool | None = None, note: str = "") -> None:
        """Set the verification verdict displayed in the HUD."""
        outcome = str(outcome or "pending")
        with self._lock:
            self._verification = {
                "outcome": outcome,
                "verified": verified,
                "note": " ".join(str(note or "").split())[:240],
                "ts": time.time(),
            }

    def record_tool(
        self, name: str, arguments: Any = None, *, ok: bool | None = None, duration_ms: float | None = None
    ) -> None:
        """Record one tool invocation (used when tools execute outside the event bus)."""
        with self._lock:
            self._record_tool_locked(str(name), arguments, ok=ok, duration_ms=duration_ms)

    def _record_tool_locked(
        self, name: str, arguments: Any, *, ok: bool | None, duration_ms: float | None, origin: str = ""
    ) -> None:
        try:
            args_text = json.dumps(arguments or {}, sort_keys=True, default=_json_default)
        except Exception:
            args_text = str(arguments)
        entry = {
            "ts": time.time(),
            "name": name,
            "args": args_text[:220],
            "ok": ok,
            "duration_ms": duration_ms,
        }
        self._tool_calls.append(entry)
        nested_in_script = origin == "python" and self._current_mode == "Code as Policy"
        if not self._mode_locked and not nested_in_script:
            if name in _SMOLVLA_TOOLS:
                mode = self._smolvla_mode_label()
            else:
                mode = _TOOL_MODE_MAP.get(name)
                if mode is None and name in _MOTION_TOOLS:
                    mode = "Code as Policy" if self._current_mode == "Code as Policy" else "Tool Control"
            if mode:
                self._set_mode(mode, reason=f"tool:{name}")

    def _smolvla_mode_label(self) -> str:
        try:
            st = self.app.vla.status()
            if st.get("is_smolvla"):
                return "SmolVLA"
            return "VLA (NOT SmolVLA)"
        except Exception:
            return "SmolVLA"

    def _on_event(self, event: Any) -> None:
        try:
            kind = getattr(event, "kind", "")
            data = getattr(event, "data", {}) or {}
            if kind == "tool.call":
                with self._lock:
                    self._record_tool_locked(
                        str(data.get("tool") or "?"),
                        data.get("arguments"),
                        ok=None,
                        duration_ms=None,
                        origin=str(data.get("origin") or ""),
                    )
                    self._pending_tools.setdefault(str(data.get("tool") or "?"), deque()).append(self._tool_calls[-1])
            elif kind == "tool.result":
                with self._lock:
                    tool = str(data.get("tool") or "?")
                    queue = self._pending_tools.get(tool)
                    if queue:
                        entry = queue.popleft()
                        entry["ok"] = bool(data.get("ok"))
                        entry["duration_ms"] = data.get("duration_ms")
                        if not data.get("ok") and isinstance(data.get("error"), dict):
                            entry["args"] = (entry.get("args", "") + " → " + str(data["error"].get("code") or "error"))[
                                :220
                            ]
            elif kind in ("python.executed", "python.executing"):
                with self._lock:
                    ok = data.get("ok")
                    detail = data.get("status") or data.get("duration_ms")
                    self._script_status = f"{kind.split('.')[-1]} ok={ok} {detail or ''}".strip()
                    if not self._mode_locked:
                        self._set_mode("Code as Policy", reason=kind)
            elif kind == "perception.result":
                with self._lock:
                    if not self._mode_locked:
                        self._set_mode("SAM 3.1", reason="perception.result")
                    n = data.get("instance_count")
                    self._script_status = (
                        f"SAM 3.1 {data.get('provider', '')}: {n} instance(s) {data.get('latency_ms', '?')} ms"
                    )
            elif kind in ("vla.started", "vla.finished"):
                with self._lock:
                    if not self._mode_locked:
                        self._set_mode(
                            self._smolvla_mode_label() if data.get("is_smolvla") else "VLA (NOT SmolVLA)", reason=kind
                        )
        except Exception:  # pragma: no cover - recorder must never break tool execution
            logger.exception("AttemptRecorder event handling failed")

    # ------------------------------------------------------------------ #
    # Capture / compositing
    # ------------------------------------------------------------------ #

    def _capture_loop(self) -> None:
        period = 1.0 / self.fps
        next_ts = time.monotonic()
        while not self._stop_event.is_set():
            try:
                self._sync_session_thoughts()
                frame = self._capture_frame()
                self._write_frame(frame)
            except Exception as exc:  # pragma: no cover - diagnostics only
                with self._lock:
                    if len(self._capture_errors) < 20:
                        self._capture_errors.append(f"{type(exc).__name__}: {exc}")
            next_ts += period
            wait = next_ts - time.monotonic()
            if wait > 0:
                self._stop_event.wait(wait)
            else:
                next_ts = time.monotonic()

    def _sync_session_thoughts(self) -> None:
        session = self.session
        if session is None:
            return
        try:
            lock = getattr(session, "_lock", None)
            acquired = True
            if lock is not None:
                try:
                    acquired = bool(lock.acquire(timeout=0.02))
                except Exception:
                    acquired = bool(lock.acquire(False))
                if not acquired:
                    return
            try:
                messages = list(getattr(session, "messages", []) or [])
            finally:
                if lock is not None and acquired:
                    lock.release()
            start = self._last_session_message_count
            if start > len(messages):
                start = 0
            for msg in messages[start:]:
                if getattr(msg, "role", "") != "assistant":
                    continue
                content = getattr(msg, "content", "")
                if isinstance(content, list):
                    content = " ".join(str(c.get("text") or "") for c in content if isinstance(c, dict))
                text = " ".join(str(content or "").split())
                if text:
                    self.add_thought(text)
                elif getattr(msg, "tool_calls", None):
                    names = [getattr(c, "name", "?") for c in msg.tool_calls]
                    self.add_thought("call " + ", ".join(names))
            self._last_session_message_count = len(messages)
        except Exception:  # pragma: no cover
            pass

    def _capture_frame(self) -> np.ndarray:
        canvas = np.full((VIDEO_HEIGHT, VIDEO_WIDTH, 3), 14, dtype=np.uint8)
        engine = getattr(self.app, "engine", None)
        robot = getattr(self.app, "robot", None)
        observer_tile: np.ndarray | None = None
        if engine is not None and robot is not None and getattr(robot, "is_connected", False):
            try:
                cam = self._observer_cam
                rgb, _ = engine.render_observer(
                    width=OBSERVER_WIDTH,
                    height=OBSERVER_HEIGHT,
                    lookat=cam.get("lookat", [0.36, 0.0, 0.18]),
                    distance=float(cam.get("distance", 0.78)),
                    azimuth=float(cam.get("azimuth", 140.0)),
                    elevation=float(cam.get("elevation", -24.0)),
                    show_contacts=False,
                )
                observer_tile = np.asarray(rgb, dtype=np.uint8)
            except Exception as exc:
                self._add_capture_error(f"observer: {type(exc).__name__}: {exc}")
        if observer_tile is None:
            observer_tile = self._placeholder(OBSERVER_WIDTH, OBSERVER_HEIGHT, "External observer unavailable")
        canvas[:, :OBSERVER_WIDTH] = self._resize_tile(observer_tile, OBSERVER_WIDTH, OBSERVER_HEIGHT)

        pov_tiles: list[tuple[str, np.ndarray]] = []
        if engine is not None:
            try:
                names = list(engine.camera_names())
            except Exception:
                names = []
            ordered = sorted(
                names,
                key=lambda n: (0 if "overhead" in n else 1 if "wrist" in n else 2, n),
            )[:2]
            for name in ordered:
                try:
                    rgb, _ = engine.render(name, width=POV_WIDTH, height=POV_HEIGHT)
                    pov_tiles.append((name, np.asarray(rgb, dtype=np.uint8)))
                except Exception as exc:
                    self._add_capture_error(f"pov {name}: {type(exc).__name__}: {exc}")
        elif self.app is not None:
            try:
                cams = [m["camera_id"] for m in self.app.cameras.list_cameras() if m.get("enabled", True)][:2]
                for name in cams:
                    frame = self.app.cameras.capture(name, width=POV_WIDTH, height=POV_HEIGHT, emit_event=False)
                    try:
                        if frame.rgb is not None:
                            pov_tiles.append((name, np.asarray(frame.rgb, dtype=np.uint8)))
                    finally:
                        frame.release()
            except Exception as exc:
                self._add_capture_error(f"camera: {type(exc).__name__}: {exc}")

        for idx in range(2):
            x0 = OBSERVER_WIDTH
            y0 = idx * POV_HEIGHT
            if idx < len(pov_tiles):
                name, rgb = pov_tiles[idx]
                canvas[y0 : y0 + POV_HEIGHT, x0 : x0 + POV_WIDTH] = self._resize_tile(rgb, POV_WIDTH, POV_HEIGHT)
                self._label_tile(canvas, x0, y0, f"ROBOT POV · {name} (model-facing)")
            else:
                tile = self._placeholder(POV_WIDTH, POV_HEIGHT, "No second robot camera")
                canvas[y0 : y0 + POV_HEIGHT, x0 : x0 + POV_WIDTH] = tile
        self._label_tile(
            canvas, 0, OBSERVER_HEIGHT - 22, "EXTERNAL OBSERVER (operator/post-attempt only — never sent to model)"
        )
        return self._composite_hud(canvas)

    def _add_capture_error(self, msg: str) -> None:
        with self._lock:
            if len(self._capture_errors) < 20 and msg not in self._capture_errors:
                self._capture_errors.append(msg)

    @staticmethod
    def _resize_tile(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
        if rgb.shape[1] == width and rgb.shape[0] == height:
            return rgb
        img = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8), mode="RGB")
        img = img.resize((width, height), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.uint8)

    @staticmethod
    def _placeholder(width: int, height: int, text: str) -> np.ndarray:
        img = Image.new("RGB", (width, height), (12, 16, 22))
        draw = ImageDraw.Draw(img)
        font = _load_font(16, mono=True)
        draw.text((12, height // 2 - 8), text, fill=(120, 132, 150), font=font)
        return np.asarray(img, dtype=np.uint8)

    @staticmethod
    def _label_tile(canvas: np.ndarray, x: int, y: int, text: str) -> None:
        img = Image.fromarray(canvas, mode="RGB")
        draw = ImageDraw.Draw(img, "RGBA")
        font = _load_font(12, mono=True)
        try:
            w = int(draw.textlength(text, font=font)) + 12
        except Exception:
            w = len(text) * 7 + 12
        draw.rectangle([x + 6, y + 4, x + 6 + w, y + 22], fill=(8, 10, 14, 175))
        draw.text((x + 12, y + 7), text, fill=(205, 216, 230, 235), font=font)
        canvas[:] = np.asarray(img, dtype=np.uint8)

    def _composite_hud(self, canvas: np.ndarray) -> np.ndarray:
        base = Image.fromarray(canvas, mode="RGB").convert("RGBA")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        with self._lock:
            mode = self._current_mode
            thoughts = list(self._thoughts)
            tools = list(self._tool_calls)
            verification = dict(self._verification)
            script_status = self._script_status
            hud_note = self._hud_note
            status = self._status
            elapsed = (self._stopped_at or time.time()) - self._started_at
            frame_no = self._frame_count
        font_title = _load_font(15, bold=True, mono=True)
        font_body = _load_font(12, mono=True)
        font_small = _load_font(10, mono=True)

        x0, y0 = 10, 10
        width = 604
        pad = 10
        inner_w = width - 2 * pad
        lines: list[tuple[str, Any, tuple[int, int, int, int]]] = []
        # Header
        mode_color = _MODE_COLORS.get(mode, (160, 167, 180))
        header_left = f"OpenCode · {self._task_slug} · attempt {self.attempt:02d}"
        lines.append(("header", header_left, (235, 240, 247, 245)))
        # Persistent task objective (exact instruction for the recorded interaction).
        objective = ""
        if self.session is not None:
            try:
                objective = " ".join(str(getattr(self.session, "objective", "") or "").split())
            except Exception:
                objective = ""
        if objective:
            for wr in _wrap_text(draw, "GOAL: " + objective, font_body, inner_w, max_lines=2):
                lines.append(("goal", wr, (210, 224, 242, 240)))
        if hud_note:
            note_color = (
                (255, 196, 94, 245)
                if any(k in hud_note.lower() for k in ("recovery", "masked"))
                else (126, 224, 160, 245)
            )
            lines.append(("note", _fit_text(draw, "● " + hud_note, font_body, inner_w), note_color))
        # Thinking snippets (latest 2)
        for thought in thoughts[-2:]:
            wrapped = _wrap_text(draw, thought, font_body, inner_w - 18, max_lines=1)
            for wr in wrapped:
                lines.append(("think", "› " + wr, (176, 196, 220, 240)))
        # Tool calls (latest 4)
        for entry in list(tools)[-4:]:
            ok = entry.get("ok")
            mark = "✓" if ok is True else "✗" if ok is False else "…"
            dur = entry.get("duration_ms")
            dur_txt = f" {float(dur):.0f}ms" if isinstance(dur, (int, float)) else ""
            call = f"{mark} {entry.get('name')}({entry.get('args', '')[:120]}){dur_txt}"
            call = _fit_text(draw, call, font_body, inner_w)
            color = (
                (120, 224, 142, 240) if ok is True else (255, 126, 126, 240) if ok is False else (230, 220, 150, 240)
            )
            lines.append(("tool", call, color))
        if script_status:
            lines.append(
                ("script", _fit_text(draw, "CODE: " + script_status, font_body, inner_w), (150, 224, 160, 235))
            )
        outcome = str(verification.get("outcome") or "pending")
        verified = verification.get("verified")
        verdict_color = _VERDICT_COLORS.get(outcome, (200, 206, 216, 240))
        vline = f"VERIFY: {outcome.upper()}"
        if verified is not None:
            vline += f" (verified={bool(verified)})"
        if verification.get("note"):
            vline += " · " + str(verification["note"])
        vline = _fit_text(draw, vline, font_body, inner_w)
        lines.append(("verify", vline, verdict_color))

        line_h = 17
        height = pad * 2 + 24 + len(lines) * line_h + 14
        # Translucent rounded panel
        draw.rounded_rectangle(
            [x0, y0, x0 + width, y0 + height], radius=10, fill=(9, 12, 17, 198), outline=(70, 84, 104, 220), width=1
        )
        draw.rectangle([x0, y0 + 8, x0 + 4, y0 + height - 8], fill=(*mode_color, 245))
        y = y0 + pad
        # Header row with mode pill on the right
        mode_font = _load_font(12, bold=True, mono=True)
        try:
            pill_w = int(draw.textlength(mode, font=mode_font)) + 16
        except Exception:
            pill_w = len(mode) * 7 + 16
        draw.text(
            (x0 + pad + 4, y),
            _fit_text(draw, lines[0][1], font_title, inner_w - pill_w - 14),
            fill=lines[0][2],
            font=font_title,
        )
        pill_x1 = x0 + width - pad
        pill_x0 = pill_x1 - pill_w
        draw.rounded_rectangle([pill_x0, y - 1, pill_x1, y + 18], radius=7, fill=(*mode_color, 235))
        draw.text((pill_x0 + 8, y + 2), mode, fill=(8, 12, 18, 255), font=mode_font)
        y += 24
        for kind, text, color in lines[1:]:
            draw.text((x0 + pad + 4, y), text, fill=color, font=font_body)
            y += line_h
        # Footer small status line
        foot = f"{status} · {elapsed:5.1f}s · frame {frame_no} · fps {self.fps:g}"
        draw.text((x0 + pad + 4, y0 + height - 15), foot, fill=(150, 162, 180, 220), font=font_small)
        composed = Image.alpha_composite(base, overlay).convert("RGB")
        return np.asarray(composed, dtype=np.uint8)

    def _write_frame(self, frame: np.ndarray) -> None:
        t = time.time()
        with self._lock:
            self._frame_count += 1
            frame_no = self._frame_count
            # Encode at the configured fps in real time: if this capture arrived
            # later than one frame period (software rendering/SAM latency), repeat
            # it so the MP4 duration matches wall-clock time instead of speeding up.
            dup = 1
            if self._last_frame_wall is not None:
                gap = max(0.0, t - self._last_frame_wall)
                dup = max(1, min(25, int(round(gap * self.fps))))
            self._last_frame_wall = t
            should_keyframe = frame_no == 1 or (t - self._last_keyframe_ts >= 2.0 and len(self._keyframes) < 30)
            if should_keyframe:
                self._last_keyframe_ts = t
                kf_path = self.bundle_dir / "frames" / f"keyframe_{frame_no:05d}.png"
                self._keyframes.append(str(kf_path))
            else:
                kf_path = None
        if kf_path is not None:
            try:
                Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8), mode="RGB").save(kf_path)
            except Exception:
                pass
        ffmpeg = self._ffmpeg
        if ffmpeg is not None and ffmpeg.stdin is not None:
            try:
                raw = np.ascontiguousarray(frame, dtype=np.uint8).tobytes()
                for _ in range(dup):
                    ffmpeg.stdin.write(raw)
                with self._lock:
                    self._encoded_frames += dup
            except Exception as exc:
                with self._lock:
                    if not self._video_error:
                        self._video_error = f"ffmpeg pipe error: {exc}"
                self._close_ffmpeg()

    def _close_ffmpeg(self) -> None:
        proc = self._ffmpeg
        self._ffmpeg = None
        if proc is None:
            return
        try:
            _, err = proc.communicate(timeout=20.0)
            if proc.returncode not in (0, None) and not self._video_error:
                self._video_error = (err or b"").decode("utf-8", "replace")[-400:]
        except Exception:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.kill()
            except Exception:
                pass
            if not self._video_error:
                self._video_error = "ffmpeg finalisation timed out or failed"

    # ------------------------------------------------------------------ #
    # Snapshot / bundle export
    # ------------------------------------------------------------------ #

    def _snapshot_state(self) -> dict[str, Any]:
        app = self.app
        out: dict[str, Any] = {"ts": time.time()}
        try:
            out["environment"] = app.environment_snapshot()
        except Exception as exc:
            out["environment"] = {"error": f"{type(exc).__name__}: {exc}"}
        robot = getattr(app, "robot", None)
        if robot is not None:
            try:
                out["robot_state"] = robot.get_state().to_dict()
            except Exception as exc:
                out["robot_state_error"] = f"{type(exc).__name__}: {exc}"
            out["robot_id"] = getattr(robot, "robot_id", "")
            out["robot_kind"] = getattr(robot, "kind", "")
        engine = getattr(app, "engine", None)
        if engine is not None:
            try:
                out["scene"] = engine.scene
                out["camera_names"] = engine.camera_names()
            except Exception:
                pass
        try:
            out["cameras"] = app.cameras.list_cameras()
        except Exception:
            pass
        try:
            out["perception_status"] = app.perception.status()
        except Exception as exc:
            out["perception_status"] = {"error": str(exc)}
        try:
            out["vla_status"] = app.vla.status()
        except Exception as exc:
            out["vla_status"] = {"error": str(exc)}
        return out

    def _mode_and_clock(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "attempt": self.attempt,
            "started_at": self._started_at,
            "stopped_at": self._stopped_at,
            "fps": self.fps,
            "mode_history": copy.deepcopy(self._mode_history),
            "thoughts": list(self._thoughts),
            "verification_hud": copy.deepcopy(self._verification),
            "capture_errors": list(self._capture_errors),
        }

    def _write_bundle(
        self,
        *,
        verification: dict[str, Any] | None,
        diagnosis: dict[str, Any] | None,
        privileged: dict[str, Any] | None,
        meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        bundle = self.bundle_dir
        written: list[str] = []

        def write_json(name: str, payload: Any) -> None:
            p = bundle / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
            written.append(str(p))

        def write_text(name: str, text: str) -> None:
            p = bundle / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
            written.append(str(p))

        session_record: dict[str, Any] = {}
        model_snapshot: dict[str, Any] = {}
        if self.session is not None:
            try:
                session_record = self.session.to_dict(include_image_data=False)
            except Exception as exc:
                session_record = {"error": f"{type(exc).__name__}: {exc}"}
            try:
                model_snapshot = self.session.model_snapshot()
            except Exception:
                model_snapshot = {}
            try:
                write_text(
                    "system_prompt.txt", str((model_snapshot.get("model_facing") or {}).get("system_prompt") or "")
                )
            except Exception:
                pass
            try:
                tools = self.session.current_tools()
            except Exception:
                tools = []
            try:
                registry_meta = [
                    {
                        "name": t.name,
                        "category": t.category,
                        "description": t.description,
                        "input_schema": t.input_schema,
                        "side_effects": t.side_effects,
                        "returns": t.returns,
                        "destructive": t.destructive,
                        "exposed_to_sandbox": t.exposed_to_sandbox,
                    }
                    for t in self.app.tool_registry.list()
                ]
            except Exception:
                registry_meta = []
            write_json("tools.json", {"session_tools": tools, "registry_metadata": registry_meta})
            write_json("session.json", _strip_base64(session_record))
            write_json("context.json", _strip_base64(model_snapshot))
            write_json("messages.json", _strip_base64(session_record.get("messages") or []))
            trace = session_record.get("tool_calls") or []
            write_json("tool_calls.json", _strip_base64(trace))
            self._save_observations_and_perception(bundle, trace, write_json, written)
            self._save_scripts(bundle, trace, write_text, write_json)
        else:
            write_json("session.json", {"note": "Recorder was not attached to a POV session."})

        write_json("initial_state.json", self._initial_state)
        write_json("final_state.json", getattr(self, "_final_state", self._snapshot_state()))
        try:
            events = self.app.events.history()
            ev_payload = [
                {"ts": e.ts, "kind": e.kind, "source": e.source, "data": _strip_base64(e.data)} for e in events[-500:]
            ]
        except Exception:
            ev_payload = []
        write_json("logs/events_tail.json", ev_payload)
        failed = [
            {"tool": t.get("name"), "error": t.get("error"), "arguments": t.get("arguments")}
            for t in (session_record.get("tool_calls") or [])
            if not t.get("ok")
        ]
        write_json("logs/failed_tool_calls.json", failed)
        for log_name in ("sam_server.log", "vla_server.log", "ui.log"):
            src = Path(self.app.data_dir) / "logs" / log_name
            if src.is_file():
                try:
                    dst = bundle / "logs" / log_name
                    tail = src.read_text(encoding="utf-8", errors="replace").splitlines()[-400:]
                    dst.write_text("\n".join(tail), encoding="utf-8")
                    written.append(str(dst))
                except Exception:
                    pass
        if verification is not None:
            write_json("verification.json", verification)
        else:
            write_json("verification.json", copy.deepcopy(self._verification))
        if diagnosis is not None:
            write_json("diagnosis.json", diagnosis)
        if privileged is not None:
            write_json(
                "privileged_post_attempt.json",
                {
                    "note": "POST-ATTEMPT privileged diagnostics only; never supplied to the model under test.",
                    **privileged,
                },
            )
        mode = getattr(self, "_current_mode", "Idle")
        meta_payload = {
            "format": BUNDLE_FORMAT,
            "task_id": self.task_id,
            "attempt": self.attempt,
            "bundle_dir": str(bundle),
            "started_at": self._started_at,
            "stopped_at": self._stopped_at,
            "duration_s": round((self._stopped_at or time.time()) - self._started_at, 3),
            "fps": self.fps,
            "mode": mode,
            "frames_captured": self._frame_count,
            "encoded_frames": self._encoded_frames,
            "video_path": str(self._video_path) if self._video_path.exists() else "",
            "video_error": self._video_error,
            "keyframes": list(self._keyframes),
            "capture_errors": list(self._capture_errors),
            "session_id": getattr(self.session, "session_id", ""),
            "robot_id": getattr(getattr(self.app, "robot", None), "robot_id", ""),
            "scene": getattr(getattr(self.app, "engine", None), "scene", ""),
            "mode_history": copy.deepcopy(self._mode_history),
            "hud_verification": copy.deepcopy(self._verification),
            "extra": dict(meta or {}),
        }
        write_json("meta.json", meta_payload)
        manifest = {
            "format": BUNDLE_FORMAT,
            "created_at": time.time(),
            "files": sorted(written + [str(self._video_path)] if self._video_path.exists() else written),
        }
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {
            "ok": True,
            "task_id": self.task_id,
            "attempt": self.attempt,
            "bundle_dir": str(bundle),
            "video_path": meta_payload["video_path"],
            "video_error": self._video_error,
            "frames_captured": self._frame_count,
            "encoded_frames": self._encoded_frames,
            "keyframes": list(self._keyframes),
            "duration_s": meta_payload["duration_s"],
            "mode": mode,
            "verification": copy.deepcopy(self._verification),
            "files_written": len(written),
        }

    def _save_observations_and_perception(
        self, bundle: Path, trace: list[dict[str, Any]], write_json: Any, written: list[str]
    ) -> None:
        copied: dict[str, str] = {}
        for src in _collect_paths(trace):
            try:
                sp = Path(src)
                if not sp.is_file():
                    continue
                dst = bundle / "observations" / sp.name
                if not dst.exists():
                    shutil.copy2(sp, dst)
                copied[src] = str(dst)
                if str(dst) not in written:
                    written.append(str(dst))
            except Exception:
                continue
        write_json(
            "observations/manifest.json",
            {"copied": copied, "note": "Exact image/depth files returned by tools; paths mapped to bundle copies."},
        )
        perception_calls: list[dict[str, Any]] = []
        for tr in trace:
            if tr.get("name") != "localize_object":
                continue
            res = tr.get("result") or {}
            data = res.get("data") if isinstance(res, dict) else {}
            if not isinstance(data, dict):
                continue
            req_id = str(data.get("request_id") or f"call_{len(perception_calls)}")
            entry = {
                "request_id": req_id,
                "tool_call_id": tr.get("id"),
                "arguments": tr.get("arguments"),
                "provider": data.get("provider"),
                "model_id": data.get("model_id"),
                "backend_kind": data.get("backend_kind"),
                "prompts": data.get("prompts"),
                "latency_ms": data.get("latency_ms"),
                "image_width": data.get("image_width"),
                "image_height": data.get("image_height"),
                "thresholds": data.get("thresholds"),
                "camera": data.get("camera"),
                "camera_name": data.get("camera_name"),
                "spatial_available": data.get("spatial_available"),
                "source_image_path": data.get("source_image_path"),
                "overlay_path": data.get("overlay_path"),
                "instances": [],
                "note": "Masks stay as compact RLE metadata; the composited overlay is copied with observations.",
            }
            for inst in data.get("instances") or []:
                if not isinstance(inst, dict):
                    continue
                rec = {
                    k: inst.get(k)
                    for k in (
                        "id",
                        "label",
                        "score",
                        "bbox_xyxy",
                        "area_px",
                        "centroid_px",
                        "spatial",
                        "pose",
                        "grasp_suggestion",
                        "track_id",
                    )
                    if k in inst
                }
                rle = inst.get("mask_rle")
                if isinstance(rle, dict):
                    rec["mask_rle"] = rle
                entry["instances"].append(rec)
            perception_calls.append(entry)
        write_json(
            "perception/calls.json",
            {
                "note": "SAM 3.1 inputs (copied overlays/source images) and metadata; no standalone B&W mask PNGs.",
                "calls": perception_calls,
            },
        )

    def _save_scripts(self, bundle: Path, trace: list[dict[str, Any]], write_text: Any, write_json: Any) -> None:
        idx = 0
        for tr in trace:
            if tr.get("name") not in ("execute_python", "run_script"):
                continue
            idx += 1
            args = tr.get("arguments") or {}
            res = tr.get("result") or {}
            data = res.get("data") if isinstance(res, dict) else {}
            if not isinstance(data, dict):
                data = {}
            code = (
                data.get("code")
                or args.get("code")
                or (f"run_script(name={args.get('name')!r}, folder={args.get('folder')!r})")
            )
            write_text(f"scripts/script_{idx:02d}.py", str(code))
            payload = {
                "tool": tr.get("name"),
                "arguments": args,
                "ok": tr.get("ok"),
                "error": tr.get("error"),
                "duration_ms": tr.get("duration_ms"),
                "result": {
                    k: data.get(k)
                    for k in (
                        "ok",
                        "stdout",
                        "result",
                        "return_value",
                        "error",
                        "traceback",
                        "timed_out",
                        "duration_ms",
                        "tool_exchanges",
                        "script_config_history",
                        "robot_state_before",
                        "robot_state_after",
                        "execution_environment",
                    )
                    if k in data
                },
            }
            write_json(f"scripts/script_{idx:02d}_record.json", _strip_base64(payload))

    # ------------------------------------------------------------------ #
    # Context-manager helper
    # ------------------------------------------------------------------ #

    def __enter__(self) -> "AttemptRecorder":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.stop(
            verification={
                "outcome": "failure" if exc_type is not None else "pending",
                "verified": False if exc_type is not None else None,
                "reason": f"recorder context exception: {exc_type.__name__}: {exc}" if exc_type else "",
            }
        )
        return False
