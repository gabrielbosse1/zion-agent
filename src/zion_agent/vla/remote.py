"""Remote SmolVLA backend: delegates action prediction to ``scripts/vla_server.py``.

Protocol (JSON/HTTP):
    ``GET  /health``  -> server/model status
    ``POST /load``    -> load SmolVLA weights on the server
    ``POST /unload``  -> free weights on the server
    ``POST /predict`` -> {"task", "images": {camera: base64 JPEG}, "state": [deg...]}
                         -> {"ok", "actions": [[7 joint targets]...], "latency_ms", "done"?}

The **client-side execution loop lives here**, on the robot side: the server
only predicts action chunks; the harness validates them and sends joint
commands through the standard robot interface, honouring timeouts and
cancellation between actions.  This keeps robot control local and lets the
model run on a different machine.  A dead server never crashes the harness:
failures surface as a failed execution with a readable error.
"""

from __future__ import annotations

import base64
import io
from typing import Any

from ..robots.base import JOINT_NAMES
from .base import VLABackend, VLAError, VLAExecution, VLAHooks, VLARequest, VLAStatus, map_action_to_joint_targets

SMOLVLA_MODEL_ID = "lerobot/smolvla_base (SmolVLA)"


class RemoteSmolVLABackend(VLABackend):
    """Client for the SmolVLA inference server with local action execution.

    Args:
        base_url: Server URL (e.g. ``http://192.168.1.20:8766``).
        checkpoint: Informational checkpoint name (used when loading remotely).
        timeout_s: HTTP request timeout for ``/predict`` and ``/load``.
        control_fps: Frequency used to convert consecutive actions into joint
            commands (each action is executed with ``duration_s=1/control_fps``).
        context_provider: Returns ``{"robot", "cameras"}`` for the active harness.
    """

    name = "remote_smolvla"
    kind = "remote_smolvla"
    is_smolvla = True

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8766",
        *,
        checkpoint: str = SMOLVLA_MODEL_ID,
        timeout_s: float = 120.0,
        control_fps: float = 5.0,
        context_provider: Any = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.checkpoint = checkpoint
        self.timeout_s = float(timeout_s)
        self.control_fps = float(control_fps)
        self._ctx = context_provider or (lambda: {})
        self.model_id = checkpoint
        self._last_error = ""
        self._last_health: dict[str, Any] = {}

    # -- HTTP --------------------------------------------------------------- #

    def _request(
        self, method: str, path: str, payload: dict[str, Any] | None = None, timeout: float | None = None
    ) -> dict[str, Any]:
        import requests

        url = f"{self.base_url}{path}"
        try:
            if method == "GET":
                resp = requests.get(url, timeout=timeout or 3.0)
            else:
                resp = requests.post(url, json=payload or {}, timeout=timeout or self.timeout_s)
        except requests.exceptions.Timeout as exc:
            raise VLAError("timeout", f"VLA server timed out at {url}: {exc}") from exc
        except requests.exceptions.ConnectionError as exc:
            raise VLAError(
                "unavailable", f"Cannot reach VLA server at {self.base_url}. Is scripts/vla_server.py running? ({exc})"
            ) from exc
        except Exception as exc:
            raise VLAError("unavailable", f"VLA server request failed: {exc}") from exc
        try:
            body = resp.json()
        except Exception:
            body = None
        if resp.status_code >= 400:
            err = (body or {}).get("error") if isinstance(body, dict) else None
            msg = (
                err.get("message", f"HTTP {resp.status_code}") if isinstance(err, dict) else f"HTTP {resp.status_code}"
            )
            raise VLAError("execution_failed", f"VLA server error: {msg}")
        if not isinstance(body, dict):
            raise VLAError("invalid_response", "VLA server returned non-JSON response.")
        return body

    def health(self, timeout: float = 2.0) -> dict[str, Any]:
        """Probe ``/health`` (raises :class:`VLAError` when unreachable)."""
        body = self._request("GET", "/health", timeout=timeout)
        self._last_health = body
        if body.get("model_id"):
            self.model_id = str(body["model_id"])
        return body

    # -- lifecycle ---------------------------------------------------------- #

    @property
    def is_loaded(self) -> bool:
        return bool(self._last_health.get("loaded", False))

    def load(self, *, force: bool = False) -> None:
        """Ask the server to load SmolVLA weights."""
        try:
            body = self._request("POST", "/load", {"checkpoint": self.checkpoint}, timeout=max(self.timeout_s, 600.0))
        except VLAError as exc:
            self._last_error = exc.message
            raise
        self._last_health = body
        if body.get("model_id"):
            self.model_id = str(body["model_id"])

    def unload(self) -> None:
        """Ask the server to free SmolVLA weights (errors recorded, not raised)."""
        try:
            self._request("POST", "/unload", {}, timeout=10.0)
        except VLAError as exc:
            self._last_error = exc.message

    def status(self) -> VLAStatus:
        details: dict[str, Any] = {"url": self.base_url, "checkpoint": self.checkpoint}
        try:
            h = self.health(timeout=2.0)
        except VLAError as exc:
            return VLAStatus(
                backend=self.name,
                kind=self.kind,
                is_smolvla=True,
                available=False,
                loaded=False,
                reason=f"SmolVLA server unavailable at {self.base_url}: {exc.message}",
                model_id=self.checkpoint,
                details=details,
            )
        details.update(
            {k: h.get(k) for k in ("ram_mb", "device", "backend", "dtype", "load_seconds", "chunk_size") if k in h}
        )
        loaded = bool(h.get("loaded"))
        return VLAStatus(
            backend=self.name,
            kind=self.kind,
            is_smolvla=True,
            available=True,
            loaded=loaded,
            reason=(
                f"Remote SmolVLA server healthy at {self.base_url} "
                f"({'loaded' if loaded else 'model not loaded; loads on /load or first predict'}, "
                f"RAM {h.get('ram_mb', '?')} MB)."
            ),
            model_id=self.model_id,
            details=details,
        )

    # -- execution ---------------------------------------------------------- #

    def _encode_cameras(self, cameras: Any, names: list[str] | None) -> dict[str, str]:
        """Capture RGB from selected cameras and JPEG/base64 encode them."""
        metas = cameras.list_cameras()
        if names:
            selected = list(names)
        else:
            selected = [m["camera_id"] for m in metas if m.get("enabled", True)]
            selected = selected[:2]  # keep the request small on 8 GB machines
        images: dict[str, str] = {}
        for name in selected:
            frame = cameras.capture(name, rgb=True, depth=False, emit_event=False)
            try:
                if frame.rgb is None:
                    continue
                buf = io.BytesIO()
                from PIL import Image

                Image.fromarray(frame.rgb, mode="RGB").save(buf, format="JPEG", quality=85)
                key = frame.camera.split(":")[-1]
                images[key] = base64.b64encode(buf.getvalue()).decode("ascii")
            finally:
                frame.release()
        return images

    def run(self, execution: VLAExecution, request: VLARequest, hooks: VLAHooks) -> dict[str, Any]:
        ctx = self._ctx() or {}
        robot = ctx.get("robot")
        cameras = ctx.get("cameras")
        if robot is None or not getattr(robot, "is_connected", False):
            raise VLAError("unavailable", "No connected robot to execute SmolVLA actions on.")
        if cameras is None:
            raise VLAError("unavailable", "Camera manager unavailable for SmolVLA observations.")
        max_steps = int(request.max_steps or execution.max_steps)
        control_dt = 1.0 / max(1.0, self.control_fps)
        step = 0
        chunks = 0
        last_latency: float | None = None
        hooks.log("server_health", "checking", url=self.base_url)
        try:
            self.health(timeout=min(5.0, hooks.remaining_s()))
        except VLAError as exc:
            raise VLAError("unavailable", exc.message) from exc
        while step < max_steps:
            hooks.check()
            state = robot.get_state().to_dict()
            state_vec = [float(state["joint_positions_deg"].get(j, 0.0)) for j in JOINT_NAMES]
            images = self._encode_cameras(cameras, request.cameras)
            if not images:
                raise VLAError("execution_failed", "No camera images available for the SmolVLA observation.")
            payload = {
                "task": request.task,
                "images": images,
                "state": state_vec,
                "state_names": list(JOINT_NAMES),
                "options": dict(request.options),
            }
            hooks.check()
            body = self._request(
                "POST", "/predict", payload, timeout=min(max(self.timeout_s, 5.0), max(1.0, hooks.remaining_s()))
            )
            if not body.get("ok", False):
                err = body.get("error") or {}
                raise VLAError(
                    "execution_failed", f"VLA server prediction failed: {err.get('message', 'unknown error')}"
                )
            actions = body.get("actions") or []
            last_latency = body.get("latency_ms", last_latency)
            if body.get("model_id"):
                self.model_id = str(body["model_id"])
            if not actions:
                raise VLAError("execution_failed", "VLA server returned no actions.")
            chunks += 1
            hooks.log("predict_chunk", "ok", chunk=chunks, actions=len(actions), latency_ms=last_latency)
            for action in actions:
                hooks.check()
                targets, _vlim, map_note = map_action_to_joint_targets(
                    action,
                    robot,
                    control_dt=control_dt,
                    options=request.options,
                )
                hooks.log("action_mapping", "ok", note=map_note, action_dim=len(action), step=step + 1)
                res = robot.command_joints(
                    {k: v for k, v in targets.items() if k != "gripper"},
                    duration_s=control_dt,
                    timeout_s=min(5.0, max(0.5, hooks.remaining_s())),
                )
                robot.set_gripper(
                    max(0.0, min(100.0, targets["gripper"] / 2.7)), timeout_s=min(3.0, max(0.5, hooks.remaining_s()))
                )
                step += 1
                execution.progress = min(0.99, step / max(1, max_steps))
                execution.message = f"Executing SmolVLA actions (step {step}/{max_steps})"
                hooks.log(
                    "execute_action",
                    "ok" if res.ok else "failed",
                    step=step,
                    reached=res.reached,
                    message=str(res.message)[:120],
                )
                if step >= max_steps or body.get("done"):
                    break
            if body.get("done"):
                break
        hooks.log("finished", "ok", steps=step, chunks=chunks)
        return {
            "state": "succeeded",
            "message": (
                f"Remote SmolVLA execution finished after {step} steps ({chunks} prediction chunk(s)). "
                "NOT verified: inspect the environment to confirm the task was actually achieved."
            ),
            "result": {
                "steps_executed": step,
                "prediction_chunks": chunks,
                "last_prediction_latency_ms": last_latency,
                "model_id": self.model_id,
                "checkpoint": self.checkpoint,
                "server_url": self.base_url,
            },
        }
