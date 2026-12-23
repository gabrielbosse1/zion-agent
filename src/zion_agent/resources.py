"""Memory monitoring, resource budgets and capability detection.

The harness targets machines with **8 GB RAM and no dedicated GPU**.  Nothing in
this module imports heavy AI libraries: availability is probed with
``importlib.util.find_spec`` and memory figures come from :mod:`psutil`.

Key public API:
    * :class:`MemoryMonitor` – current/peak process memory, system memory and
      CPU utilisation, plus optional bounded background sampling.
    * :func:`check_resources` – decide whether an optional subsystem (SAM 3.1,
      SmolVLA) may be loaded, producing a user-readable reason when it may not.
    * :func:`release_memory` – give unused memory back after a model or scene is gone.
    * :func:`detect_capabilities` – hardware/software capability report shown in
      the UI and stored in benchmark output.
"""

from __future__ import annotations

import ctypes
import gc
import glob
import importlib.util
import logging
import os
import platform
import shutil
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import psutil

logger = logging.getLogger(__name__)


def bytes_to_mb(n: float) -> float:
    """Convert bytes to mebibytes rounded to one decimal."""
    return round(float(n) / (1024.0 * 1024.0), 1)


# --------------------------------------------------------------------------- #
# Model footprint registry (documented estimates, see docs/models.md)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ModelFootprint:
    """Known/estimated resource requirements of an optional AI model.

    Attributes:
        key: Registry key (``sam3.1`` / ``smolvla``).
        display_name: Human readable name.
        params_millions: Parameter count in millions.
        weight_mb_by_dtype: Weight file size in MiB by dtype.
        default_dtype: Dtype used for local CPU inference.
        required_free_ram_mb: Free system RAM required before loading.
        cpu_vendor_support: Short note on CPU feasibility.
        source: Where the numbers come from.
        measured_local: Whether local CPU inference was actually measured on
            the 8 GB target machine.
    """

    key: str
    display_name: str
    params_millions: float
    weight_mb_by_dtype: dict[str, float]
    default_dtype: str
    required_free_ram_mb: int
    cpu_supported: bool
    cpu_note: str
    source: str
    measured_local: bool = False


MODEL_FOOTPRINTS: dict[str, ModelFootprint] = {
    "sam3.1": ModelFootprint(
        key="sam3.1",
        display_name="SAM 3.1 (Segment Anything with Concepts, Object Multiplex)",
        params_millions=841.0,
        # Official facebook/sam3.1 checkpoint sam3.1_multiplex.pt = 3,502,755,717 bytes (fp32).
        # unsloth/sam3.1 BF16 re-quantisation = 1,680,935,372 bytes.
        weight_mb_by_dtype={"float32": 3341.0, "bfloat16": 1603.0, "int8": 946.0},
        default_dtype="float32",
        required_free_ram_mb=3800,
        cpu_supported=True,
        cpu_note=(
            "Measured on the target (i5-1235U, 8 GB, no GPU, transformers Sam3Model, 6 threads): float32 loads in "
            "~7 s and runs one prompt in ~110 s at ~3.7 GB peak RSS; bfloat16 on this AVX2-only CPU did not finish the "
            "first 1008x1008 forward pass within 14 minutes. Works, but ~2 min per prompt is not interactive: use the "
            "remote or local_subprocess backend when a GPU machine is available."
        ),
        source=(
            "Checkpoint sizes (facebook/sam3.1 fp32 3.50 GB; unsloth/sam3.1 BF16 1.68 GB) and local CPU measurement "
            "recorded in docs/models.md"
        ),
        measured_local=True,
    ),
    "smolvla": ModelFootprint(
        key="smolvla",
        display_name="SmolVLA (LeRobot, ~450M parameters)",
        params_millions=450.0,
        weight_mb_by_dtype={"float32": 1800.0, "bfloat16": 900.0},
        default_dtype="float32",
        required_free_ram_mb=2500,
        cpu_supported=True,
        cpu_note=(
            "CPU inference is possible in principle via LeRobot on CPU, but "
            "flow-matching action generation is slow; remote inference is "
            "recommended for interactive control on 8 GB machines."
        ),
        source="LeRobot documentation (estimate, not downloaded or measured on target machine)",
        measured_local=False,
    ),
}


# --------------------------------------------------------------------------- #
# Memory monitoring
# --------------------------------------------------------------------------- #


@dataclass
class MemorySnapshot:
    """A point-in-time resource measurement (all memory values in MiB)."""

    ts: float
    process_rss_mb: float
    process_vms_mb: float
    system_total_mb: float
    system_available_mb: float
    system_used_percent: float
    process_cpu_percent: float
    system_cpu_percent: float
    thread_count: int
    open_files: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResourceCheck:
    """Result of a resource admission check."""

    ok: bool
    label: str
    reason: str
    required_mb: int = 0
    available_mb: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def release_memory() -> None:
    """Give memory that nothing uses any more back to the system and to the GPU.

    Models and simulations are webs of objects that point at each other, and the C library keeps what
    they free. Without this, a second model or scene comes on top of the first one.
    """
    gc.collect()
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):  # another C library
            pass
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


class MemoryMonitor:
    """Tracks process and system memory/CPU with bounded history.

    Args:
        history_size: Maximum number of samples kept in memory.
        process: Optional ``psutil.Process`` (defaults to the current process).
    """

    def __init__(self, history_size: int = 240, process: psutil.Process | None = None):
        self._proc = process or psutil.Process(os.getpid())
        self._history: deque[MemorySnapshot] = deque(maxlen=history_size)
        self._lock = threading.RLock()
        self._peak_rss_mb = 0.0
        self._baseline_rss_mb: float | None = None
        self._sampler: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._interval = 1.0
        self._last_snapshot: MemorySnapshot | None = None
        # Prime cpu_percent so the first real reading is meaningful.
        try:
            psutil.cpu_percent(interval=None)
            self._proc.cpu_percent(interval=None)
        except Exception:  # pragma: no cover - platform quirk
            pass

    # -- single sample ------------------------------------------------------ #

    def snapshot(self) -> MemorySnapshot:
        """Take a snapshot, update peak statistics and append to history."""
        try:
            mi = self._proc.memory_info()
            rss_mb = bytes_to_mb(mi.rss)
            vms_mb = bytes_to_mb(mi.vms)
        except psutil.Error:  # pragma: no cover
            rss_mb = vms_mb = 0.0
        vm = psutil.virtual_memory()
        try:
            cpu_p = self._proc.cpu_percent(interval=None)
        except psutil.Error:  # pragma: no cover
            cpu_p = 0.0
        sys_cpu = psutil.cpu_percent(interval=None)
        try:
            threads = self._proc.num_threads()
            open_files = len(self._proc.open_files())
        except psutil.Error:  # pragma: no cover
            threads = 0
            open_files = 0
        snap = MemorySnapshot(
            ts=time.time(),
            process_rss_mb=rss_mb,
            process_vms_mb=vms_mb,
            system_total_mb=bytes_to_mb(vm.total),
            system_available_mb=bytes_to_mb(vm.available),
            system_used_percent=float(vm.percent),
            process_cpu_percent=float(cpu_p),
            system_cpu_percent=float(sys_cpu),
            thread_count=threads,
            open_files=open_files,
        )
        with self._lock:
            self._history.append(snap)
            self._last_snapshot = snap
            if rss_mb > self._peak_rss_mb:
                self._peak_rss_mb = rss_mb
        return snap

    def latest(self) -> MemorySnapshot:
        """Return the latest snapshot, sampling if none exists or it is stale."""
        with self._lock:
            snap = self._last_snapshot
        if snap is None:
            return self.snapshot()
        return snap

    def history(self) -> list[MemorySnapshot]:
        """Return a copy of the bounded sample history (oldest first)."""
        with self._lock:
            return list(self._history)

    # -- background sampling ------------------------------------------------ #

    def start_sampling(self, interval_s: float = 1.0) -> None:
        """Start a single daemon sampling thread (idempotent)."""
        if self._sampler is not None and self._sampler.is_alive():
            return
        self._interval = max(0.1, float(interval_s))
        self._stop_evt.clear()
        self._sampler = threading.Thread(target=self._sample_loop, name="memory-monitor", daemon=True)
        self._sampler.start()

    def stop_sampling(self, timeout: float = 2.0) -> None:
        """Stop the sampling thread if running."""
        self._stop_evt.set()
        if self._sampler is not None:
            self._sampler.join(timeout=timeout)
            self._sampler = None

    def _sample_loop(self) -> None:
        while not self._stop_evt.wait(self._interval):
            try:
                self.snapshot()
            except Exception:  # pragma: no cover - never kill the sampler
                logger.exception("Memory sampling failed")

    # -- derived metrics ---------------------------------------------------- #

    @property
    def peak_rss_mb(self) -> float:
        """Highest process RSS observed since creation or last reset."""
        with self._lock:
            return self._peak_rss_mb

    @property
    def baseline_rss_mb(self) -> float:
        """RSS at first snapshot (application startup baseline)."""
        with self._lock:
            if self._baseline_rss_mb is None:
                self._baseline_rss_mb = self.latest().process_rss_mb
            return self._baseline_rss_mb

    def reset_peak(self) -> None:
        """Reset the peak RSS watermark to the current RSS."""
        with self._lock:
            self._peak_rss_mb = self.latest().process_rss_mb

    def start_phase(self) -> None:
        """Record a new baseline (alias of :meth:`reset_peak`) for benchmarks."""
        self.reset_peak()

    def available_mb(self) -> float:
        """Currently available system memory in MiB."""
        return bytes_to_mb(psutil.virtual_memory().available)

    def process_rss_mb(self) -> float:
        """Current process RSS in MiB."""
        return bytes_to_mb(self._proc.memory_info().rss)


# --------------------------------------------------------------------------- #
# Admission checks
# --------------------------------------------------------------------------- #


def check_resources(
    monitor: MemoryMonitor,
    label: str,
    required_mb: int,
    *,
    reserve_mb: int = 700,
    process_budget_mb: int | None = None,
    override: bool = False,
) -> ResourceCheck:
    """Check whether an optional subsystem may be loaded right now.

    Loading is allowed when **both**:
      * free system RAM (including swap-backed availability reported by the OS)
        is at least ``required_mb + reserve_mb``, and
      * when ``process_budget_mb`` is given, current process RSS plus
        ``required_mb`` stays within that subsystem budget.

    Args:
        monitor: Memory monitor used for measurements.
        label: Subsystem name used in the reason text (e.g. ``"SAM 3.1 local"``).
        required_mb: Expected additional memory for the subsystem.
        reserve_mb: Memory that must stay free for the OS and UI.
        process_budget_mb: Optional per-subsystem process budget.
        override: User explicitly allowed low-memory loading.  The check is
            still evaluated and reported, but ``ok`` becomes ``True`` with a
            warning in ``reason``.

    Returns:
        :class:`ResourceCheck` describing the decision.
    """
    rss = monitor.process_rss_mb()
    avail = monitor.available_mb()
    need_avail = required_mb + reserve_mb
    reasons: list[str] = []
    ok = True
    if avail < need_avail:
        ok = False
        reasons.append(
            f"only {avail:.0f} MiB RAM available; {label} needs about "
            f"{required_mb} MiB plus a {reserve_mb} MiB reserve ({need_avail} MiB)"
        )
    if process_budget_mb is not None and rss + required_mb > process_budget_mb:
        ok = False
        reasons.append(
            f"process RSS {rss:.0f} MiB + {required_mb} MiB exceeds the {label} budget of {process_budget_mb} MiB"
        )
    if not ok and override:
        return ResourceCheck(
            ok=True,
            label=label,
            reason=(
                f"WARNING: low-memory override is enabled but {'; '.join(reasons)}. "
                "The system may swap heavily or be terminated by the OOM killer."
            ),
            required_mb=required_mb,
            available_mb=avail,
            details={"rss_mb": rss, "override": True},
        )
    if ok:
        reason = f"{avail:.0f} MiB available (needs {need_avail} MiB including reserve); process RSS {rss:.0f} MiB"
    else:
        reason = "; ".join(reasons)
    return ResourceCheck(
        ok=ok,
        label=label,
        reason=reason,
        required_mb=required_mb,
        available_mb=avail,
        details={"rss_mb": rss, "override": False},
    )


# --------------------------------------------------------------------------- #
# Capability detection
# --------------------------------------------------------------------------- #


def _pkg_available(name: str) -> bool:
    """Return True if a module can be imported without importing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _has_cuda_device() -> bool:
    """Heuristic CUDA presence check that never imports torch."""
    if glob.glob("/dev/nvidia[0-9]*"):
        return True
    return shutil.which("nvidia-smi") is not None


def detect_capabilities() -> dict[str, Any]:
    """Probe hardware and installed optional packages.

    The function is cheap and side-effect free: it never imports optional heavy
    packages and never downloads anything.  Returned dict keys:
    ``platform``, ``python``, ``cpu_count``, ``ram_total_gb``, ``ram_available_gb``,
    ``cuda_device_present``, ``packages``, ``can_interfaces``, ``video_devices``,
    ``realsense_usb_devices``, ``display``.
    """
    vm = psutil.virtual_memory()
    packages = {
        name: _pkg_available(mod)
        for name, mod in {
            "mujoco": "mujoco",
            "motorbridge": "motorbridge",
            "pyrealsense2": "pyrealsense2",
            "cv2": "cv2",
            "torch": "torch",
            "transformers": "transformers",
            "lerobot": "lerobot",
            "sam3": "sam3",
            "openwakeword": "openwakeword",
            "pvporcupine": "pvporcupine",
            "faster_whisper": "faster_whisper",
            "sounddevice": "sounddevice",
            "pyarrow": "pyarrow",
        }.items()
    }
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "cpu_count": os.cpu_count() or 0,
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "cuda_device_present": _has_cuda_device(),
        "packages": packages,
        "can_interfaces": sorted(Path(p).name for p in glob.glob("/sys/class/net/can*")),
        "video_devices": sorted(glob.glob("/dev/video*")),
        "realsense_usb_devices": sorted(glob.glob("/dev/bus/usb/*/*")),
        "display": bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
    }
