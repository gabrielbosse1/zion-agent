"""SAM 3.1 local inference providers (transformers in-process, or local subprocess server).

Both providers run the **real SAM 3.1 image model** (``Sam3Model`` from
transformers >= 5 with a SAM 3.1 checkpoint such as ``unsloth/sam3.1`` BF16).
They never substitute another model.  Before loading, a resource check
(:func:`zion_agent.resources.check_resources`) verifies that the machine has
enough free RAM; when it fails, :class:`PerceptionError` ``incompatible`` is
raised with the measured numbers unless the user explicitly enabled
``allow_low_memory``.

``Sam31LocalProvider``      loads the model inside the harness process
                            (``backend_kind="local_cpu"``).  For the 8 GB target
                            this is only recommended when the UI/simulation are
                            not running or after measuring with the benchmark.
``LocalSam31ServerProvider`` launches ``scripts/sam_server.py`` in the separate
                            ``.venv-ai`` interpreter (``backend_kind="local_subprocess"``)
                            and talks to it over the same HTTP protocol as a
                            remote server.  Unloading terminates the process so
                            the OS reclaims every byte of model memory.
"""

from __future__ import annotations

import atexit
import gc
import hashlib
import importlib.util
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..resources import MODEL_FOOTPRINTS, MemoryMonitor, check_resources
from ..rocm import configure_rocm_env
from .base import (
    PerceptionError,
    ProviderStatus,
    SegmentationInstance,
    SegmentationProvider,
    SegmentationResponse,
)
from .remote import SAM31_MODEL_ID, RemoteSegmentationProvider

logger = logging.getLogger(__name__)

# Ungated transformers-format SAM 3.1 weights (SAM License). facebook/sam3.1 itself is gated
# and ships a non-transformers checkpoint. The revision pins every download.
SAM31_REPO_ID = "unsloth/sam3.1"
SAM31_REVISION = "cd3538905f98152ba184d2791fc5aa5d06e2ae45"

REQUIRED_MODEL_FILES = ("model.safetensors", "config.json", "processor_config.json", "tokenizer.json")
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SERVER_SCRIPT = PROJECT_ROOT / "scripts" / "sam_server.py"


def ensure_weights(model_dir: str | Path) -> Path:
    """Download the pinned SAM 3.1 revision once and return its directory.

    Explicit action only: the desktop app never calls this. A marker file records the
    revision so a checkpoint from another revision is never used silently.
    """
    target = Path(model_dir)
    if not target.is_absolute():
        target = PROJECT_ROOT / target
    marker = target / ".revision"
    complete = all((target / f).is_file() for f in REQUIRED_MODEL_FILES)
    if not (complete and marker.is_file() and marker.read_text().strip() == SAM31_REVISION):
        from huggingface_hub import snapshot_download

        snapshot_download(
            SAM31_REPO_ID,
            revision=SAM31_REVISION,
            local_dir=str(target),
            allow_patterns=["*.json", "model.safetensors", "*.txt", "*.jinja"],
        )
        marker.write_text(SAM31_REVISION + "\n")
    return target


def _pkg_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def resolve_python_for_ai(project_root: Path | None = None, explicit: str | None = None) -> str | None:
    """Locate the AI-environment interpreter (``.venv-ai``) for the local SAM server.

    Returns ``None`` when no suitable interpreter is found.  An explicit path
    always wins.
    """
    if explicit:
        return explicit if Path(explicit).exists() else None
    root = project_root or PROJECT_ROOT
    candidates = []
    if os.name == "nt":
        candidates.append(root / ".venv-ai" / "Scripts" / "python.exe")
    else:
        candidates.extend([root / ".venv-ai" / "bin" / "python", root / ".venv-ai" / "bin" / "python3"])
    for c in candidates:
        if c.exists():
            return str(c)
    # Fall back to the current interpreter only if it has the AI stack.
    if _pkg_present("torch") and _pkg_present("transformers"):
        return sys.executable
    return None


class Sam31LocalProvider(SegmentationProvider):
    """In-process SAM 3.1 (transformers ``Sam3Model``) with resource gating.

    Args:
        model_dir: Directory with a SAM 3.1 transformers checkpoint
            (``model.safetensors``, ``config.json``, ``processor_config.json``,
            tokenizer files) — e.g. ``models/sam3.1``.
        dtype: ``bfloat16`` (default, ~1.6 GB weights) or ``float32`` (~3.3 GB).
        num_threads: torch CPU threads (0 = auto, capped at 8).
        min_free_ram_mb: Unused legacy parameter kept for config compatibility.
        required_free_ram_mb: Free RAM required in addition to the OS reserve.
        allow_low_memory: Proceed even if the resource check fails (risky).
        monitor: Memory monitor used for the check and reporting.
        reserve_mb: Reserved free RAM for OS/UI.
    """

    name = "sam31_local_transformers"
    model_id = SAM31_MODEL_ID
    backend_kind = "local_cpu"
    is_sam31 = True

    def __init__(
        self,
        model_dir: str | Path,
        *,
        dtype: str = "float32",
        num_threads: int = 0,
        min_free_ram_mb: int = 2500,
        required_free_ram_mb: int = 3800,
        allow_low_memory: bool = False,
        monitor: MemoryMonitor | None = None,
        reserve_mb: int = 700,
        device: str = "auto",
    ):
        self.model_dir = Path(model_dir)
        self.device = device
        if not self.model_dir.is_absolute():
            self.model_dir = (PROJECT_ROOT / self.model_dir).resolve()
        # float32 is the default because bfloat16 is pathologically slow on CPUs without AVX-512 BF16.
        self.dtype_name = dtype if dtype in ("bfloat16", "float32") else "float32"
        self.num_threads = int(num_threads)
        self.required_free_ram_mb = int(required_free_ram_mb)
        self.allow_low_memory = bool(allow_low_memory)
        self.monitor = monitor or MemoryMonitor()
        self.reserve_mb = int(reserve_mb)
        self._model: Any = None
        self._processor: Any = None
        self._torch: Any = None
        self._seen: tuple[bytes, Any] | None = None  # the last picture and what the image encoder made of it
        self._loaded = False
        self._load_error = ""
        self._last_latency_ms: float | None = None
        self._load_seconds: float | None = None
        self._load_lock = threading.RLock()

    # -- availability ------------------------------------------------------- #

    def check_availability(self) -> tuple[bool, str, dict[str, Any]]:
        """Cheap check (no heavy imports): files, packages and free RAM."""
        details: dict[str, Any] = {"model_dir": str(self.model_dir), "dtype": self.dtype_name}
        missing = [f for f in REQUIRED_MODEL_FILES if not (self.model_dir / f).exists()]
        if missing:
            return (
                False,
                (
                    f"SAM 3.1 checkpoint files missing in {self.model_dir}: {', '.join(missing)}. "
                    "Download the BF16 checkpoint (unsloth/sam3.1) or use the remote/local_subprocess provider."
                ),
                details,
            )
        missing_pkgs = [p for p in ("torch", "transformers", "PIL", "safetensors") if not _pkg_present(p)]
        if missing_pkgs:
            return (
                False,
                (
                    f"AI packages missing in this interpreter: {', '.join(missing_pkgs)}. "
                    "Run the harness from the AI environment or use the local_subprocess/remote provider."
                ),
                details,
            )
        try:
            from importlib.metadata import version

            ver = version("transformers")
            major = int(ver.split(".")[0])
            details["transformers_version"] = ver
            if major < 5:
                return False, f"transformers>=5 is required for Sam3Model (found {ver}).", details
        except Exception:
            pass
        fp = MODEL_FOOTPRINTS["sam3.1"]
        weights_mb = fp.weight_mb_by_dtype.get("bfloat16" if self.dtype_name == "bfloat16" else "float32", 1603.0)
        # Measured local peak RSS ~3.7 GB with float32 weights (3.34 GB) -> weights + ~0.6 GB runtime.
        required = max(self.required_free_ram_mb, int(weights_mb) + 600)
        details["estimated_weights_mb"] = weights_mb
        check = check_resources(
            self.monitor, "SAM 3.1 local", required, reserve_mb=self.reserve_mb, override=self.allow_low_memory
        )
        details.update({"required_free_ram_mb": required, "check": check.to_dict()})
        if not check.ok:
            return False, check.reason, details
        return True, check.reason, details

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def status(self) -> ProviderStatus:
        ok, reason, details = self.check_availability()
        if self._loaded:
            ok = True
            reason = f"loaded in this process (load took {self._load_seconds}s)"
        elif self._load_error and not ok:
            reason = f"{reason} (last load error: {self._load_error})"
        fp = MODEL_FOOTPRINTS["sam3.1"]
        est = fp.weight_mb_by_dtype.get("bfloat16" if self.dtype_name == "bfloat16" else "float32", 1603.0) + 600.0
        return ProviderStatus(
            name=self.name,
            model_id=self.model_id,
            backend_kind=self.backend_kind,
            available=bool(ok),
            loaded=self._loaded,
            reason=reason,
            memory_mb_estimate=est,
            last_latency_ms=self._last_latency_ms,
            last_error=self._load_error,
            details=details,
        )

    # -- lifecycle ---------------------------------------------------------- #

    def load(self, *, force: bool = False) -> None:
        """Load SAM 3.1 into memory after the resource check passes."""
        with self._load_lock:
            if self._loaded:
                return
            ok, reason, details = self.check_availability()
            if not ok and not (self.allow_low_memory and "WARNING" in reason):
                self._load_error = reason
                code = "incompatible" if "RAM" in reason or "budget" in reason else "unavailable"
                raise PerceptionError(code, f"Cannot load SAM 3.1 locally: {reason}", details)
            t0 = time.time()
            try:
                configure_rocm_env()
                import torch
                from transformers import Sam3Model, Sam3Processor

                if self.num_threads > 0:
                    torch.set_num_threads(self.num_threads)
                else:
                    torch.set_num_threads(max(1, min(os.cpu_count() or 1, 8)))
                if self.device in ("auto", ""):
                    cuda_mod = getattr(torch, "cuda", None)
                    cuda_ok = (
                        bool(getattr(cuda_mod, "is_available", lambda: False)()) if cuda_mod is not None else False
                    )
                    self.device = "cuda" if cuda_ok else "cpu"
                if self.device == "cuda" and self.dtype_name == "bfloat16":
                    self.dtype_name = "float16"
                dtype = {
                    "bfloat16": getattr(torch, "bfloat16", torch.float32),
                    "float16": getattr(torch, "float16", torch.float32),
                }.get(self.dtype_name, torch.float32)
                self._torch = torch
                self._model = Sam3Model.from_pretrained(str(self.model_dir), dtype=dtype)
                if hasattr(self._model, "to"):
                    self._model.to(self.device)
                if hasattr(self._model, "eval"):
                    self._model.eval()
                self._processor = Sam3Processor.from_pretrained(str(self.model_dir))
                self._loaded = True
                self._load_error = ""
                self._load_seconds = round(time.time() - t0, 2)
            except PerceptionError:
                raise
            except Exception as exc:
                self._model = None
                self._processor = None
                self._loaded = False
                self._load_error = f"{type(exc).__name__}: {exc}"
                raise PerceptionError("inference_failed", f"Failed to load SAM 3.1: {self._load_error}") from exc

    def unload(self) -> None:
        """Drop model references and collect garbage so memory returns to the OS."""
        with self._load_lock:
            self._model = None
            self._processor = None
            self._torch = None
            self._seen = None
            self._loaded = False
            gc.collect()

    # -- inference ---------------------------------------------------------- #

    def segment(
        self,
        image_rgb: np.ndarray,
        prompts: list[str],
        *,
        box_threshold: float = 0.5,
        mask_threshold: float = 0.5,
        max_masks: int = 8,
        timeout_s: float | None = None,
    ) -> SegmentationResponse:
        """Run SAM 3.1 text-prompted instance segmentation on one image."""
        img, prompt_list = self._validate_request(image_rgb, prompts)
        if not self._loaded:
            self.load()
        torch = self._torch
        model = self._model
        processor = self._processor
        assert torch is not None and model is not None and processor is not None
        t0 = time.perf_counter()
        h, w = img.shape[:2]
        from PIL import Image

        pil = Image.fromarray(img, mode="RGB")
        dtype = {
            "bfloat16": getattr(torch, "bfloat16", torch.float32),
            "float16": getattr(torch, "float16", torch.float32),
        }.get(self.dtype_name, torch.float32)
        instances: list[SegmentationInstance] = []
        try:
            with torch.inference_mode():
                # Most of the time goes into the picture, so more phrases about the same one cost little.
                picture = hashlib.sha256(f"{w}x{h}".encode() + img.tobytes()).digest()
                seen = self._seen
                if seen is None or seen[0] != picture:
                    pixels = processor(images=pil, return_tensors="pt")["pixel_values"]
                    self._seen = seen = None  # frees the last one first
                    seen = picture, model.get_vision_features(pixels.to(dtype=dtype).to(device=self.device))
                    self._seen = seen
                for prompt in prompt_list:
                    words = processor(text=prompt, return_tensors="pt").to(device=self.device)
                    outputs = model(vision_embeds=seen[1], **words)
                    results = processor.post_process_instance_segmentation(
                        outputs,
                        threshold=float(box_threshold),
                        mask_threshold=float(mask_threshold),
                        target_sizes=[(h, w)],
                    )
                    res = results[0] if results else {}
                    masks, boxes, scores = res.get("masks"), res.get("boxes"), res.get("scores")
                    if masks is None or scores is None or len(scores) == 0:
                        continue
                    masks_np = (
                        masks.detach().to(torch.float32).cpu().numpy() > 0.5
                        if hasattr(masks, "detach")
                        else np.asarray(masks) > 0.5
                    )
                    boxes_np = (
                        boxes.detach().to(torch.float32).cpu().numpy()
                        if hasattr(boxes, "detach")
                        else np.asarray(boxes, dtype=float)
                    )
                    scores_np = (
                        scores.detach().to(torch.float32).cpu().numpy()
                        if hasattr(scores, "detach")
                        else np.asarray(scores, dtype=float)
                    )
                    new_insts = SegmentationProvider._instances_from_arrays(
                        masks_np, boxes_np, scores_np, [prompt], (h, w), max_masks=max(1, int(max_masks))
                    )
                    for inst in new_insts:
                        inst.label = prompt
                        instances.append(inst)
        except MemoryError as exc:
            gc.collect()
            raise PerceptionError("out_of_memory", f"SAM 3.1 inference ran out of memory: {exc}") from exc
        except PerceptionError:
            raise
        except Exception as exc:
            raise PerceptionError("inference_failed", f"SAM 3.1 inference failed: {type(exc).__name__}: {exc}") from exc
        instances.sort(key=lambda i: -i.score)
        instances = instances[: max(1, int(max_masks))]
        for i, inst in enumerate(instances):
            inst.id = i
        latency = (time.perf_counter() - t0) * 1000.0
        self._last_latency_ms = round(latency, 2)
        return SegmentationResponse(
            provider=self.name,
            model_id=self.model_id,
            backend_kind=self.backend_kind,
            prompts=prompt_list,
            instances=instances,
            latency_ms=latency,
            image_width=w,
            image_height=h,
            note=f"SAM 3.1 local CPU inference (transformers Sam3Model, {self.dtype_name}).",
        )


def _free_port() -> int:
    """Ask the OS for an unused localhost TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LocalSam31ServerProvider(RemoteSegmentationProvider):
    """SAM 3.1 running in a separate local server process (``.venv-ai``).

    The provider starts ``scripts/sam_server.py`` on demand, waits for its
    ``/health`` endpoint, and uses the same HTTP protocol as a remote server.
    :meth:`unload` calls ``/unload`` and terminates the process, returning all
    model memory to the OS.

    Args:
        model_dir: SAM 3.1 checkpoint directory (see :class:`Sam31LocalProvider`).
        python_exe: Interpreter with torch/transformers (defaults to
            ``.venv-ai/bin/python`` in the project root).
        script_path: Path to ``sam_server.py``.
        dtype / threads: Forwarded to the server.
        startup_timeout_s: Max seconds to wait for ``/health`` after spawning.
        request_timeout_s: Timeout for ``/segment`` and ``/load`` requests.
        port: Fixed port (0 = pick a free port).
        log_path: Where server stdout/stderr are written.
    """

    name = "sam31_local_subprocess"
    backend_kind = "local_subprocess"
    is_sam31 = True

    def __init__(
        self,
        model_dir: str | Path,
        *,
        python_exe: str | None = None,
        script_path: str | Path | None = None,
        dtype: str = "bfloat16",
        threads: int = 0,
        device: str = "auto",
        startup_timeout_s: float = 60.0,
        request_timeout_s: float = 600.0,
        port: int = 0,
        log_path: str | Path | None = None,
    ):
        self.model_dir = Path(model_dir)
        if not self.model_dir.is_absolute():
            self.model_dir = (PROJECT_ROOT / self.model_dir).resolve()
        self.python_exe = resolve_python_for_ai(PROJECT_ROOT, python_exe)
        self.script_path = Path(script_path) if script_path else DEFAULT_SERVER_SCRIPT
        self.dtype = dtype
        self.threads = int(threads)
        self.device = device
        self.startup_timeout_s = float(startup_timeout_s)
        self.request_timeout_s = float(request_timeout_s)
        self._fixed_port = int(port)
        self._port = 0
        self._proc: subprocess.Popen | None = None
        self._log_fh: Any = None
        self._log_path = Path(log_path) if log_path else (PROJECT_ROOT / "data" / "logs" / "sam_server.log")
        self._proc_lock = threading.RLock()
        self._last_error = ""
        super().__init__(base_url="http://127.0.0.1:1", timeout_s=request_timeout_s, health_timeout_s=1.0)
        self.atexit_registered = False

    # -- pre-flight --------------------------------------------------------- #

    def preflight(self) -> tuple[bool, str]:
        """Check interpreter, server script and checkpoint before spawning."""
        if not self.python_exe:
            return False, (
                "AI environment not found. Create it with 'scripts/setup_ai_env.sh' "
                "(installs torch, torchvision, transformers into .venv-ai) or use the remote provider."
            )
        if not self.script_path.exists():
            return False, f"SAM server script not found: {self.script_path}"
        missing = [f for f in REQUIRED_MODEL_FILES if not (self.model_dir / f).exists()]
        if missing:
            return False, (
                f"SAM 3.1 checkpoint files missing in {self.model_dir}: {', '.join(missing)}. "
                "Run scripts/download_models.py or use the remote provider."
            )
        return True, "ready to start on demand"

    # -- process management ------------------------------------------------- #

    def _alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _ensure_started(self) -> None:
        with self._proc_lock:
            if self._alive():
                return
            ok, reason = self.preflight()
            if not ok:
                raise PerceptionError("unavailable", reason)
            port = self._fixed_port or _free_port()
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = open(self._log_path, "a", encoding="utf-8")
            cmd = [
                str(self.python_exe),
                "-u",
                str(self.script_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--model-dir",
                str(self.model_dir),
                "--dtype",
                self.dtype,
                "--threads",
                str(self.threads),
                "--device",
                str(self.device),
            ]
            configure_rocm_env()
            env = dict(os.environ)
            env.setdefault("PYTHONUNBUFFERED", "1")
            env.setdefault("TOKENIZERS_PARALLELISM", "false")
            creationflags = 0
            if os.name == "nt":  # pragma: no cover
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdout=self._log_fh,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    env=env,
                    cwd=str(PROJECT_ROOT),
                    creationflags=creationflags,
                )
            except OSError as exc:
                self._close_log()
                raise PerceptionError("unavailable", f"Could not start SAM server: {exc}") from exc
            self._port = port
            self.url = f"http://127.0.0.1:{port}"
            self.base_url = self.url
            if not self.atexit_registered:
                atexit.register(self._atexit_cleanup)
                self.atexit_registered = True
            deadline = time.monotonic() + self.startup_timeout_s
            last_err = "server did not answer /health"
            while time.monotonic() < deadline:
                if not self._alive():
                    tail = self._log_tail()
                    self._close_log()
                    code, self._proc = self._proc.returncode if self._proc else "?", None
                    raise PerceptionError(
                        "unavailable",
                        f"SAM server exited during start-up (code {code}). {tail}",
                    )
                try:
                    self.health(timeout=1.0)
                    return
                except PerceptionError as exc:
                    last_err = exc.message
                    time.sleep(0.25)
            self._terminate_locked()
            raise PerceptionError(
                "timeout", f"SAM server did not become healthy within {self.startup_timeout_s:g} s: {last_err}"
            )

    def _log_tail(self, n_lines: int = 8) -> str:
        try:
            lines = self._log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            return " | ".join(lines[-n_lines:])[-800:]
        except Exception:
            return ""

    def _close_log(self) -> None:
        try:
            if self._log_fh is not None:
                self._log_fh.close()
        except Exception:
            pass
        self._log_fh = None

    def _terminate_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=8.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=3.0)
                except Exception:
                    pass
        self._close_log()

    def _atexit_cleanup(self) -> None:  # pragma: no cover - process teardown
        try:
            self.terminate()
        except Exception:
            pass

    def terminate(self) -> None:
        """Terminate the local server process without an HTTP round-trip."""
        with self._proc_lock:
            self._terminate_locked()
            self._port = 0

    # -- provider API ------------------------------------------------------- #

    def status(self) -> ProviderStatus:
        pre_ok, pre_reason = self.preflight()
        loaded = False
        details: dict[str, Any] = {
            "model_dir": str(self.model_dir),
            "python_exe": self.python_exe or "",
            "log_path": str(self._log_path),
            "device": self.device,
        }
        if self._alive():
            details["pid"] = self._proc.pid if self._proc else None
            try:
                h = self.health(timeout=1.5)
                loaded = bool(h.get("loaded"))
                self.model_id = str(h.get("model_id") or self.model_id)
                details.update(
                    {
                        "ram_mb": h.get("ram_mb"),
                        "load_seconds": h.get("load_seconds"),
                        "last_latency_ms": h.get("last_latency_ms"),
                        "inference_count": h.get("inference_count"),
                        "device": h.get("device", self.device),
                        "dtype": h.get("dtype"),
                    }
                )
                if loaded:
                    return ProviderStatus(
                        name=self.name,
                        model_id=self.model_id,
                        backend_kind=self.backend_kind,
                        available=True,
                        loaded=True,
                        reason=f"SAM 3.1 server running (pid {self._proc.pid if self._proc else '?'}, RAM {h.get('ram_mb')} MB, {h.get('backend', '')})",
                        last_latency_ms=h.get("last_latency_ms") or self._last_latency_ms,
                        last_error=self._last_error,
                        details=details,
                    )
                pre_reason = f"server process running, model not loaded yet (loads on first segmentation). {pre_reason}"
            except PerceptionError as exc:
                pre_reason = f"server running but unhealthy: {exc.message}"
        if not pre_ok and not self._alive():
            return ProviderStatus(
                name=self.name,
                model_id=self.model_id,
                backend_kind=self.backend_kind,
                available=False,
                loaded=False,
                reason=pre_reason,
                last_error=self._last_error or pre_reason,
                details=details,
            )
        return ProviderStatus(
            name=self.name,
            model_id=self.model_id,
            backend_kind=self.backend_kind,
            available=True,
            loaded=loaded,
            reason=pre_reason,
            last_latency_ms=self._last_latency_ms,
            last_error=self._last_error,
            details=details,
        )

    def load(self, *, force: bool = False) -> None:
        """Start the server if needed and ask it to load SAM 3.1 weights now."""
        self._ensure_started()
        try:
            self._request("POST", "/load", {}, timeout=self.request_timeout_s)
        except PerceptionError as exc:
            self._last_error = exc.message
            raise

    def unload(self) -> None:
        """Ask the server to free weights, then terminate the process entirely."""
        with self._proc_lock:
            if self._alive():
                try:
                    self._request("POST", "/unload", {}, timeout=5.0)
                except PerceptionError:
                    pass
            self._terminate_locked()

    def segment(
        self,
        image_rgb: np.ndarray,
        prompts: list[str],
        *,
        box_threshold: float = 0.5,
        mask_threshold: float = 0.5,
        max_masks: int = 8,
        timeout_s: float | None = None,
    ) -> SegmentationResponse:
        self._ensure_started()
        try:
            return super().segment(
                image_rgb,
                prompts,
                box_threshold=box_threshold,
                mask_threshold=mask_threshold,
                max_masks=max_masks,
                timeout_s=timeout_s or self.request_timeout_s,
            )
        except PerceptionError as exc:
            self._last_error = exc.message
            raise
