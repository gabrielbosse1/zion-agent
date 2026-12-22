"""In-process SmolVLA backend (LeRobot) with lazy loading and resource checks.

Status: implemented against the LeRobot 0.7 policy API
(``SmolVLAPolicy.from_pretrained``, ``make_smolvla_pre_post_processors``,
``predict_action_chunk``).  **Not tested locally**: LeRobot + torch are not
installed in the base environment and the base checkpoint was not downloaded
on the 8 GB target.  For a resource-friendly setup use ``remote`` with
``scripts/vla_server.py`` in the separate AI environment/machine.

The backend refuses to load unless the free-RAM check passes (or the user
explicitly enabled ``allow_low_memory``), unloads on request and runs the
same observation → action chunk → robot command loop as the remote backend.
"""

from __future__ import annotations

import gc
import importlib.util
import os
import threading
import time
from typing import Any

import numpy as np

from ..resources import MODEL_FOOTPRINTS, MemoryMonitor, check_resources
from ..robots.base import JOINT_NAMES
from ..rocm import configure_rocm_env
from .base import VLABackend, VLAError, VLAExecution, VLAHooks, VLARequest, VLAStatus, map_action_to_joint_targets

SMOLVLA_WARNING = (
    "Local SmolVLA inference through LeRobot has not been validated on the 8 GB CPU-only target. "
    "Expect slow action-chunk generation; prefer the remote backend for interactive control."
)


def _present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class LocalSmolVLABackend(VLABackend):
    """In-process SmolVLA policy (LeRobot) with CPU/GPU device selection.

    Args:
        checkpoint: LeRobot policy id or local directory (``lerobot/smolvla_base``).
        device: ``cpu`` or ``cuda``.
        control_fps: Duration per action command (``1/control_fps`` seconds).
        required_free_ram_mb: Free RAM required before loading.
        allow_low_memory: Proceed even when the resource check fails.
        monitor: Memory monitor for the admission check.
        context_provider: Returns ``{"robot", "cameras"}`` for the active harness.
    """

    name = "local_smolvla"
    kind = "local_smolvla"
    is_smolvla = True

    def __init__(
        self,
        checkpoint: str = "lerobot/smolvla_base",
        *,
        device: str = "cpu",
        control_fps: float = 5.0,
        required_free_ram_mb: int = 2500,
        allow_low_memory: bool = False,
        monitor: MemoryMonitor | None = None,
        context_provider: Any = None,
    ):
        self.checkpoint = checkpoint
        self.device = device
        self.control_fps = float(control_fps)
        self.required_free_ram_mb = int(required_free_ram_mb)
        self.allow_low_memory = bool(allow_low_memory)
        self.monitor = monitor or MemoryMonitor()
        self._ctx = context_provider or (lambda: {})
        self.model_id = checkpoint
        self._policy: Any = None
        self._preprocessor: Any = None
        self._postprocessor: Any = None
        self._torch: Any = None
        self._load_error = ""
        self._load_seconds: float | None = None
        self._lock = threading.RLock()
        self._loaded = False

    # -- availability ------------------------------------------------------- #

    def check_availability(self) -> tuple[bool, str]:
        missing = [p for p in ("torch", "lerobot", "transformers") if not _present(p)]
        if missing:
            return False, (
                f"Missing packages for local SmolVLA: {', '.join(missing)}. "
                "Install the AI environment (scripts/setup_ai_env.sh) or use the remote VLA backend."
            )
        MODEL_FOOTPRINTS["smolvla"]
        check = check_resources(
            self.monitor,
            "SmolVLA local",
            self.required_free_ram_mb,
            reserve_mb=700,
            override=self.allow_low_memory,
        )
        if not check.ok:
            return False, check.reason
        return True, check.reason

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, *, force: bool = False) -> None:
        """Load the SmolVLA policy and its pre/post processors."""
        with self._lock:
            if self._loaded:
                return
            ok, reason = self.check_availability()
            if not ok:
                self._load_error = reason
                raise VLAError("unavailable", f"Cannot load SmolVLA locally: {reason}")
            t0 = time.time()
            try:
                configure_rocm_env()
                import torch
                from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
                from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

                self._torch = torch
                if self.device in ("auto", ""):
                    self.device = "cuda" if torch.cuda.is_available() else "cpu"
                policy = SmolVLAPolicy.from_pretrained(self.checkpoint)
                policy.to(self.device)
                policy.eval()
                cfg = policy.config
                cfg.device = self.device
                stats = {}
                try:
                    from safetensors import safe_open

                    ckpt = self.checkpoint
                    if os.path.isdir(ckpt):
                        sp = os.path.join(ckpt, "policy_preprocessor_step_5_normalizer_processor.safetensors")
                        if os.path.isfile(sp):
                            grouped = {}
                            with safe_open(sp, framework="pt", device="cpu") as sf:
                                for flat_key in sf.keys():
                                    parts = flat_key.rsplit(".", 2)
                                    if len(parts) == 3:
                                        prefix, feature, stat = parts
                                        grouped.setdefault(prefix, {}).setdefault(feature, {})[stat] = sf.get_tensor(
                                            flat_key
                                        ).float()
                            if grouped:
                                prefix = next((p for p in grouped if p.endswith("so100.buffer")), sorted(grouped)[0])
                                stats = grouped[prefix]
                                if "action" in stats and "observation.state" not in stats:
                                    stats["observation.state"] = {k: v.clone() for k, v in stats["action"].items()}
                except Exception:
                    stats = {}
                try:
                    pre, post = make_smolvla_pre_post_processors(cfg, dataset_stats=stats or None)
                except Exception as exc:  # processors are required for normalisation
                    raise RuntimeError(f"Could not build SmolVLA pre/post processors: {exc}") from exc
                self._state_dim = (
                    int(cfg.input_features.get("observation.state").shape[0])
                    if "observation.state" in cfg.input_features
                    else 7
                )
                self._action_dim = int(next(iter(cfg.output_features.values())).shape[0]) if cfg.output_features else 7
                self._image_keys = sorted(k for k in cfg.input_features if k.startswith("observation.images."))
                self._policy, self._preprocessor, self._postprocessor = policy, pre, post
                self._loaded = True
                self._load_error = ""
                self._load_seconds = round(time.time() - t0, 2)
            except VLAError:
                raise
            except Exception as exc:
                self._policy = None
                self._loaded = False
                self._load_error = f"{type(exc).__name__}: {exc}"
                raise VLAError("unavailable", f"Failed to load SmolVLA: {self._load_error}") from exc

    def unload(self) -> None:
        """Release the policy and processor references."""
        with self._lock:
            self._policy = None
            self._preprocessor = None
            self._postprocessor = None
            self._loaded = False
            gc.collect()

    def status(self) -> VLAStatus:
        ok, reason = self.check_availability()
        if self._loaded:
            ok = True
            reason = f"SmolVLA loaded in-process ({self.checkpoint}, {self.device}); load took {self._load_seconds}s"
        fp = MODEL_FOOTPRINTS["smolvla"]
        return VLAStatus(
            backend=self.name,
            kind=self.kind,
            is_smolvla=True,
            available=bool(ok),
            loaded=self._loaded,
            reason=reason,
            model_id=self.checkpoint,
            memory_mb_estimate=fp.weight_mb_by_dtype.get("float32", 1800.0) + 1200.0,
            details={
                "checkpoint": self.checkpoint,
                "device": self.device,
                "warning": SMOLVLA_WARNING,
                "last_error": self._load_error,
            },
        )

    # -- inference ---------------------------------------------------------- #

    def _predict(self, task: str, images: dict[str, Any], state: list[float]) -> np.ndarray:
        torch = self._torch
        policy = self._policy
        assert torch is not None and policy is not None
        state_arr = np.asarray(state, dtype=np.float32).reshape(-1)
        state_dim = getattr(self, "_state_dim", len(state_arr))
        if len(state_arr) == 7 and state_dim == 6:
            sel = state_arr[[0, 1, 2, 3, 5, 6]]
        elif len(state_arr) >= state_dim:
            sel = state_arr[:state_dim]
        else:
            sel = np.pad(state_arr, (0, state_dim - len(state_arr)))
        obs: dict[str, Any] = {"task": task, "observation.state": torch.tensor(sel, dtype=torch.float32)}
        image_keys = getattr(self, "_image_keys", [])
        incoming = sorted(images.keys())
        for i, key in enumerate(image_keys):
            src = incoming[i] if i < len(incoming) else (incoming[0] if incoming else None)
            if src is None:
                continue
            rgb = np.ascontiguousarray(images[src], dtype=np.uint8)
            obs[key] = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        batch = self._preprocessor(obs)
        if isinstance(batch, dict):
            keep = set(image_keys) | {
                "observation.state",
                "observation.language.tokens",
                "observation.language.attention_mask",
                "task",
            }
            batch = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in batch.items() if k in keep}
        with torch.inference_mode():
            actions = policy.predict_action_chunk(batch)
        try:
            actions = self._postprocessor(actions)
        except Exception:
            pass
        if hasattr(actions, "detach"):
            arr = actions.detach().to("cpu").float().numpy()
        else:
            arr = np.asarray(actions, dtype=np.float32)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def run(self, execution: VLAExecution, request: VLARequest, hooks: VLAHooks) -> dict[str, Any]:
        ctx = self._ctx() or {}
        robot = ctx.get("robot")
        cameras = ctx.get("cameras")
        if robot is None or not getattr(robot, "is_connected", False):
            raise VLAError("unavailable", "No connected robot to execute SmolVLA actions on.")
        if cameras is None:
            raise VLAError("unavailable", "Camera manager unavailable for SmolVLA observations.")
        if not self._loaded:
            self.load()
        max_steps = int(request.max_steps or execution.max_steps)
        control_dt = 1.0 / max(1.0, self.control_fps)
        step = 0
        chunks = 0
        hooks.log("local_policy_ready", "ok", checkpoint=self.checkpoint, device=self.device)
        while step < max_steps:
            hooks.check()
            st = robot.get_state()
            state = [float(st.joint_positions_deg.get(j, 0.0)) for j in JOINT_NAMES]
            names = request.cameras or [m["camera_id"] for m in cameras.list_cameras() if m.get("enabled", True)][:2]
            images: dict[str, Any] = {}
            for name in names:
                frame = cameras.capture(name, rgb=True, depth=False, emit_event=False)
                if frame.rgb is not None:
                    images[frame.camera.split(":")[-1]] = frame.rgb
            if not images:
                raise VLAError("execution_failed", "No camera images available for SmolVLA.")
            t0 = time.perf_counter()
            actions = self._predict(request.task, images, state)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            chunks += 1
            hooks.log("predict_chunk", "ok", chunk=chunks, actions=int(len(actions)), latency_ms=latency_ms)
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
                execution.message = f"Executing local SmolVLA actions (step {step}/{max_steps})"
                hooks.log("execute_action", "ok" if res.ok else "failed", step=step, reached=res.reached)
                if step >= max_steps:
                    break
        hooks.log("finished", "ok", steps=step, chunks=chunks)
        return {
            "state": "succeeded",
            "message": (
                f"Local SmolVLA execution finished after {step} steps. NOT verified: inspect the "
                "environment to confirm the task was actually achieved."
            ),
            "result": {"steps_executed": step, "prediction_chunks": chunks, "checkpoint": self.checkpoint},
            "warnings": [SMOLVLA_WARNING],
        }
