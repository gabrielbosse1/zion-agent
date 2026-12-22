"""Resource benchmark for the 8 GB CPU-only target.

Measures (each phase uses the real harness and real MuJoCo simulation):

1. application startup memory (import + ``HarnessApp`` construction),
2. idle memory after connecting the simulation,
3. simulation memory, physics throughput, motion and IK latency,
4. camera pipeline memory and RGB-D / preview capture throughput,
5. segmentation memory/throughput when a provider is available — the classical
   *fallback* segmenter is measured as a camera-pipeline baseline, and SAM 3.1
   is only measured if explicitly requested and supported (otherwise the
   result states why it was skipped; no model weights are downloaded here),
6. peak memory during integrated operation (simulation + cameras + segmentation),
7. CPU utilisation per phase,
8. simulation and perception throughput.

The runner never loads AI weights implicitly.  Run it with::

    scripts/benchmark.sh            # or: .venv/bin/python scripts/benchmark.py
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from ..app import HarnessApp
from ..config import AppConfig
from ..resources import detect_capabilities
from ..version_info import VERSION


class _CpuSampler:
    """Background sampler for process RSS peak and process CPU utilisation during a phase."""

    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.proc = psutil.Process()
        self.peak_rss_mb = 0.0
        self.cpu_samples: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                rss = self.proc.memory_info().rss / (1024 * 1024)
                self.peak_rss_mb = max(self.peak_rss_mb, rss)
                self.cpu_samples.append(self.proc.cpu_percent(interval=None))
            except Exception:  # pragma: no cover
                pass
            self._stop.wait(self.interval)

    def __enter__(self) -> "_CpuSampler":
        self.proc.cpu_percent(interval=None)
        self.peak_rss_mb = self.proc.memory_info().rss / (1024 * 1024)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)

    @property
    def mean_cpu_percent(self) -> float:
        vals = [v for v in self.cpu_samples if v is not None]
        return round(sum(vals) / len(vals), 1) if vals else 0.0


def _new_app(data_dir: Path, *, robot: str = "sim://rebot_b601_rs/pick_place", connect: bool = True) -> HarnessApp:
    cfg = AppConfig()
    cfg.storage.data_dir = str(data_dir)
    cfg.robot = robot
    cfg.perception.provider = "fallback"
    return HarnessApp(cfg, connect=connect)


def run_benchmarks(
    *,
    quick: bool = False,
    sam_provider: str | None = None,
    out_dir: str | Path | None = None,
    keep_temp: bool = False,
) -> dict[str, Any]:
    """Run all benchmark phases and return a structured result dict.

    Args:
        quick: Use smaller iteration counts (for tests / smoke runs).
        sam_provider: Optional perception provider name to benchmark in the
            segmentation phase (e.g. ``"fallback"``, ``"remote"``,
            ``"local_transformers"``).  ``None`` measures the fallback
            baseline only.  SAM 3.1 is never loaded unless explicitly named
            here and its availability/resource checks pass.
        out_dir: If given, writes ``benchmark_results.json`` and
            ``benchmark_results.md`` there.
        keep_temp: Keep the temporary data directory (default: delete).

    Returns:
        Dict with ``environment``, ``phases``, ``summary``, ``limitations``.
    """
    scale = 0.25 if quick else 1.0
    work = Path(
        tempfile.mkdtemp(prefix="zion_agent_bench_", dir=str(out_dir) if out_dir and Path(out_dir).is_dir() else None)
    )
    phases: dict[str, Any] = {}

    # --- 0. fresh-process startup / idle probes ---------------------------- #
    # Spawn clean interpreters so benchmark imports do not inflate startup numbers.
    fresh: dict[str, Any] = {}
    for key, robot_uri, idle, connect in (
        ("simulation_app", "sim://rebot_b601_rs/pick_place", 1.0 if quick else 2.0, True),
        ("no_robot_app", "", 0.3 if quick else 1.0, False),
    ):
        try:
            import subprocess
            import sys

            cmd = [sys.executable, "-m", "zion_agent.benchmarks.startup_probe", "--idle", str(idle)]
            if robot_uri:
                cmd += ["--robot", robot_uri]
            if not connect:
                cmd.append("--no-connect")
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=180,
                env={
                    **os.environ,
                    "PYTHONPATH": str(Path(__file__).resolve().parents[2])
                    + os.pathsep
                    + os.environ.get("PYTHONPATH", ""),
                },
            )
            lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip().startswith("{")]
            fresh[key] = (
                json.loads(lines[-1])
                if proc.returncode == 0 and lines
                else {"error": (proc.stderr or proc.stdout)[-400:]}
            )
        except Exception as exc:  # pragma: no cover - probe is best effort
            fresh[key] = {"error": f"{type(exc).__name__}: {exc}"}
    phases["startup_fresh_process"] = fresh.get("simulation_app", {"error": "probe did not run"})
    phases["no_robot_fresh_process"] = fresh.get("no_robot_app", {"error": "probe did not run"})

    monitor = psutil.Process()
    rss_before = monitor.memory_info().rss / (1024 * 1024)
    t0 = time.perf_counter()

    # --- 1. in-process construct & startup --------------------------------- #
    app = _new_app(work / "data_main")
    t_construct = time.perf_counter() - t0
    rss_after_construct = monitor.memory_info().rss / (1024 * 1024)
    with _CpuSampler() as cpu:
        t_start = time.perf_counter()
        app.start()
        startup_s = time.perf_counter() - t_start
    phases["startup"] = {
        "rss_before_import_mb": round(rss_before, 1),
        "rss_after_construct_mb": round(rss_after_construct, 1),
        "rss_after_start_mb": round(cpu.peak_rss_mb, 1),
        "construct_s": round(t_construct, 3),
        "start_connect_sim_s": round(startup_s, 3),
        "note": "In-process values (include benchmark/psutil imports); see startup_fresh_process for clean startup numbers.",
    }

    # --- 2. idle ----------------------------------------------------------- #
    idle_s = 0.5 if quick else 2.0
    with _CpuSampler() as cpu:
        time.sleep(idle_s)
    phases["idle"] = {
        "duration_s": idle_s,
        "rss_mb": round(monitor.memory_info().rss / (1024 * 1024), 1),
        "peak_rss_mb": round(cpu.peak_rss_mb, 1),
        "mean_cpu_percent": cpu.mean_cpu_percent,
        "system_available_mb": round(psutil.virtual_memory().available / (1024 * 1024), 1),
    }

    # --- 3. simulation ----------------------------------------------------- #
    engine = app.engine
    robot = app.robot
    n_steps = int(300 * scale) or 50
    with _CpuSampler() as cpu:
        t = time.perf_counter()
        engine.step(n_steps)
        physics_s = time.perf_counter() - t
        t = time.perf_counter()
        robot.command_joints({"shoulder_lift": 45.0, "elbow_flex": 60.0, "wrist_flex": -15.0}, duration_s=1.0)
        motion_s = time.perf_counter() - t
        n_ik = int(20 * scale) or 5
        t = time.perf_counter()
        for i in range(n_ik):
            engine.solve_ik([0.30 + 0.002 * i, -0.08, 0.20])
        ik_s = time.perf_counter() - t
        robot.command_joints({"shoulder_lift": 0.0, "elbow_flex": 0.0, "wrist_flex": 0.0}, duration_s=1.0)
    phases["simulation"] = {
        "scene": engine.scene,
        "physics_steps": n_steps,
        "physics_steps_per_s": int(n_steps / max(physics_s, 1e-9)),
        "physics_ms_per_step": round(physics_s / n_steps * 1000.0, 4),
        "one_second_motion_wall_s": round(motion_s, 3),
        "ik_solves": n_ik,
        "ik_ms_per_solve": round(ik_s / n_ik * 1000.0, 2),
        "peak_rss_mb": round(cpu.peak_rss_mb, 1),
        "mean_cpu_percent": cpu.mean_cpu_percent,
    }

    # --- 4. camera pipeline ------------------------------------------------ #
    n_cap = int(20 * scale) or 5
    cam = app.cameras
    with _CpuSampler() as cpu:
        t = time.perf_counter()
        for _ in range(n_cap):
            f = cam.capture("overhead", rgb=True, depth=True, emit_event=False)
            f.release()
        rgbd_s = time.perf_counter() - t
        t = time.perf_counter()
        for _ in range(n_cap):
            f = cam.capture("overhead", rgb=True, depth=False, emit_event=False)
            f.release()
        rgb_s = time.perf_counter() - t
        t = time.perf_counter()
        for _ in range(n_cap):
            f = cam.capture("wrist", rgb=True, depth=False, emit_event=False)
            f.release()
        wrist_s = time.perf_counter() - t
    phases["camera_pipeline"] = {
        "resolution": list(app.config.sim_resolution()),
        "overhead_rgbd_ms_per_capture": round(rgbd_s / n_cap * 1000.0, 2),
        "overhead_rgbd_fps": round(n_cap / max(rgbd_s, 1e-9), 1),
        "overhead_rgb_ms_per_capture": round(rgb_s / n_cap * 1000.0, 2),
        "overhead_rgb_fps": round(n_cap / max(rgb_s, 1e-9), 1),
        "wrist_rgb_ms_per_capture": round(wrist_s / n_cap * 1000.0, 2),
        "peak_rss_mb": round(cpu.peak_rss_mb, 1),
        "mean_cpu_percent": cpu.mean_cpu_percent,
        "note": "No frames are cached between captures; each capture allocates and releases its buffers.",
    }

    # --- 5 & 6. integrated operation: segmentation + cameras + sim --------- #
    provider_name = sam_provider or "fallback"
    app.perception.set_provider(provider_name)
    st = app.perception.status()
    seg_phase: dict[str, Any] = {
        "requested_provider": provider_name,
        "provider": st.get("provider"),
        "model_id": st.get("model_id"),
        "backend_kind": st.get("backend_kind"),
        "is_sam31": st.get("is_sam31"),
        "available": st.get("available"),
        "loaded": st.get("loaded"),
        "reason": st.get("reason"),
    }
    n_seg = int(5 * scale) or 2
    if not st.get("available"):
        seg_phase.update({"ran": False, "note": "Provider not available; nothing was loaded or measured."})
    else:
        # If this is a SAM 3.1 provider, this is the only place that triggers model loading.
        with _CpuSampler() as cpu:
            t = time.perf_counter()
            ok_runs = 0
            error = ""
            for _ in range(n_seg):
                try:
                    app.perception.segment(
                        cam, "overhead", ["red cube", "green bin"], save_overlay=False, save_source=False
                    )
                    ok_runs += 1
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    break
            seg_s = time.perf_counter() - t
            # Integrated loop: one robot move + RGB-D capture + segmentation per iteration.
            t_int = time.perf_counter()
            for i in range(n_seg):
                try:
                    app.perception.segment(cam, "overhead", ["red cube"], save_overlay=False, save_source=False)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    break
            integrated_s = time.perf_counter() - t_int
            status_after = app.perception.status()
            app.perception.unload()
        seg_phase.update(
            {
                "ran": True,
                "runs": ok_runs,
                "error": error,
                "ms_per_request": round(seg_s / max(1, ok_runs) * 1000.0, 1) if ok_runs else None,
                "requests_per_s": round(ok_runs / max(seg_s, 1e-9), 3) if ok_runs else 0.0,
                "integrated_runs": n_seg,
                "integrated_ms_per_iteration": round(integrated_s / max(1, n_seg) * 1000.0, 1),
                "ram_mb_after_load": status_after.get("details", {}).get("ram_mb"),
                "peak_rss_mb": round(cpu.peak_rss_mb, 1),
                "mean_cpu_percent": cpu.mean_cpu_percent,
            }
        )
        if provider_name == "fallback":
            seg_phase["note"] = (
                "Fallback colour-region segmenter (NOT SAM 3.1): baseline for the camera-to-mask "
                "pipeline only, no semantic recognition."
            )
    phases["segmentation"] = seg_phase

    # --- 7. peak integrated operation -------------------------------------- #
    with _CpuSampler() as cpu:
        for _ in range(max(2, int(5 * scale))):
            f = cam.capture("overhead", rgb=True, depth=True, emit_event=False)
            _ = app.perception.segment_rgb(f.rgb, ["red cube"]) if app.perception.status().get("available") else None
            f.release()
        robot.command_joints({"shoulder_lift": 30.0, "elbow_flex": 40.0}, duration_s=0.5)
    phases["integrated_peak"] = {
        "peak_rss_mb": round(cpu.peak_rss_mb, 1),
        "mean_cpu_percent": cpu.mean_cpu_percent,
        "system_available_mb": round(psutil.virtual_memory().available / (1024 * 1024), 1),
        "note": "RGB-D camera + segmentation provider + robot motion active in one process.",
    }

    # --- 8. lighter alternative: no-robot (no simulation connect) baseline -- #
    app.shutdown()
    idle2 = _new_app(work / "data_no_robot", connect=False)
    idle2.start()
    phases["no_robot_idle"] = {
        "rss_mb": round(monitor.memory_info().rss / (1024 * 1024), 1),
        "note": "Harness started without connecting a robot (no MuJoCo model/hardware loaded).",
    }
    idle2.shutdown()

    # --- summary ----------------------------------------------------------- #
    inproc_phases = {k: v for k, v in phases.items() if isinstance(v, dict) and "peak_rss_mb" in v or k in ("idle",)}
    peak = max(
        float(v.get("peak_rss_mb", v.get("rss_mb", v.get("rss_after_start_mb", 0))) or 0)
        for v in inproc_phases.values()
    )
    fresh_sim = phases.get("startup_fresh_process") or {}
    fresh_no_robot = phases.get("no_robot_fresh_process") or {}
    result: dict[str, Any] = {
        "version": VERSION,
        "timestamp": time.time(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "quick": quick,
        "environment": detect_capabilities(),
        "phases": phases,
        "summary": {
            "startup_rss_mb": fresh_sim.get("rss_after_start_mb", phases["startup"]["rss_after_start_mb"]),
            "idle_rss_mb": fresh_sim.get("rss_idle_mb", phases["idle"]["rss_mb"]),
            "python_baseline_rss_mb": fresh_sim.get("rss_python_baseline_mb"),
            "simulation_peak_rss_mb": phases["simulation"]["peak_rss_mb"],
            "camera_peak_rss_mb": phases["camera_pipeline"]["peak_rss_mb"],
            "segmentation_peak_rss_mb": phases["segmentation"].get("peak_rss_mb"),
            "integrated_peak_rss_mb": phases["integrated_peak"]["peak_rss_mb"],
            "in_process_overall_peak_rss_mb": round(peak, 1),
            "no_robot_idle_rss_mb": fresh_no_robot.get("rss_idle_mb", phases["no_robot_idle"]["rss_mb"]),
            "overall_peak_rss_mb": round(peak, 1),
            "note": (
                "startup_rss_mb, idle_rss_mb and no_robot_idle_rss_mb come from clean subprocess probes; the other "
                "peak values come from the single in-process benchmark run (which already includes numpy, psutil and "
                "the harness imports), so they overestimate the standalone application's footprint."
            ),
        },
        "limitations": [
            "SAM 3.1 local CPU inference is only measured when explicitly requested via sam_provider and when weights/resources pass the admission check; otherwise it is reported as skipped.",
            "SmolVLA inference is not measured here (LeRobot/torch are not installed in the base environment and weights are not downloaded).",
            "RealSense / CAN hardware throughput requires physical devices; simulated equivalents are measured instead.",
            "CPU utilisation is the mean of process CPU% samples (100 = one fully busy core; multi-threaded phases can exceed 100).",
        ],
    }
    if out_dir is not None:
        write_reports(result, out_dir)
    if not keep_temp:
        shutil.rmtree(work, ignore_errors=True)
    else:
        result["temp_dir"] = str(work)
    return result


def render_markdown(result: dict[str, Any]) -> str:
    """Render a benchmark result dict as a Markdown report."""
    p = result["phases"]
    env = result["environment"]
    lines = [
        "# Resource benchmark results",
        "",
        f"- Zion Agent version: {result['version']}",
        f"- Platform: {result['platform']}",
        f"- CPU cores: {env['cpu_count']} | RAM: {env['ram_total_gb']} GB | CUDA device present: {env['cuda_device_present']}",
        f"- Quick mode: {result['quick']}",
        "",
        "## Summary (MiB)",
        "",
        "| Phase | Peak / current RSS (MiB) |",
        "|---|---|",
    ]
    s = result["summary"]
    for key in (
        "python_baseline_rss_mb",
        "startup_rss_mb",
        "idle_rss_mb",
        "simulation_peak_rss_mb",
        "camera_peak_rss_mb",
        "segmentation_peak_rss_mb",
        "integrated_peak_rss_mb",
        "no_robot_idle_rss_mb",
        "overall_peak_rss_mb",
    ):
        lines.append(f"| {key} | {s.get(key)} |")
    fs = p.get("startup_fresh_process") or {}
    if "error" not in fs:
        lines += [
            "",
            "## Fresh-process startup probe (clean interpreter)",
            "",
            f"- Python baseline {fs.get('rss_python_baseline_mb')} MiB → after harness import {fs.get('rss_after_import_mb')} MiB "
            f"({fs.get('import_s')} s) → after construct {fs.get('rss_after_construct_mb')} MiB ({fs.get('construct_s')} s) → "
            f"after start+connect {fs.get('rss_after_start_mb')} MiB ({fs.get('start_s')} s) → idle {fs.get('rss_idle_mb')} MiB",
        ]
    fn = p.get("no_robot_fresh_process") or {}
    if "error" not in fn:
        lines.append(
            f"- No-robot app (startup only, no simulation connect): after start {fn.get('rss_after_start_mb')} MiB → idle {fn.get('rss_idle_mb')} MiB"
        )
    lines += ["", "## Simulation", ""]
    sim = p["simulation"]
    lines += [
        f"- Scene: `{sim['scene']}`; physics throughput: **{sim['physics_steps_per_s']} steps/s** ({sim['physics_ms_per_step']} ms/step)",
        f"- 1 s of simulated joint motion executed in {sim['one_second_motion_wall_s']} s wall-clock",
        f"- IK: {sim['ik_ms_per_solve']} ms per solve ({sim['ik_solves']} solves)",
        f"- Peak RSS {sim['peak_rss_mb']} MiB, mean CPU {sim['mean_cpu_percent']}%",
        "",
        "## Camera pipeline",
        "",
        f"- Resolution {p['camera_pipeline']['resolution']}",
        f"- Overhead RGB-D: {p['camera_pipeline']['overhead_rgbd_ms_per_capture']} ms/frame ({p['camera_pipeline']['overhead_rgbd_fps']} fps)",
        f"- Overhead RGB: {p['camera_pipeline']['overhead_rgb_ms_per_capture']} ms/frame ({p['camera_pipeline']['overhead_rgb_fps']} fps)",
        f"- Wrist RGB: {p['camera_pipeline']['wrist_rgb_ms_per_capture']} ms/frame",
        f"- Peak RSS {p['camera_pipeline']['peak_rss_mb']} MiB, mean CPU {p['camera_pipeline']['mean_cpu_percent']}%",
        "",
        "## Segmentation",
        "",
        f"- Requested provider: `{p['segmentation'].get('requested_provider')}` -> {p['segmentation'].get('provider')} "
        f"({p['segmentation'].get('model_id')}; backend `{p['segmentation'].get('backend_kind')}`; is_sam31={p['segmentation'].get('is_sam31')})",
        f"- Ran: {p['segmentation'].get('ran')}",
    ]
    if p["segmentation"].get("ran"):
        sg = p["segmentation"]
        lines += [
            f"- {sg['ms_per_request']} ms per request ({sg['requests_per_s']} req/s), integrated loop {sg['integrated_ms_per_iteration']} ms/iteration",
            f"- Peak RSS {sg['peak_rss_mb']} MiB, mean CPU {sg['mean_cpu_percent']}%"
            + (f", server RAM {sg['ram_mb_after_load']} MB" if sg.get("ram_mb_after_load") else ""),
        ]
    elif p["segmentation"].get("note"):
        lines.append(f"- {p['segmentation']['note']}")
    lines += [
        "",
        "## Integrated peak",
        "",
        f"- Peak RSS {p['integrated_peak']['peak_rss_mb']} MiB, mean CPU {p['integrated_peak']['mean_cpu_percent']}%, "
        f"system available afterwards {p['integrated_peak']['system_available_mb']} MiB",
        "",
        "## Limitations",
        "",
    ]
    lines += [f"- {x}" for x in result["limitations"]]
    return "\n".join(lines) + "\n"


def write_reports(result: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    """Write ``benchmark_results.json`` and ``benchmark_results.md`` into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jp = out / "benchmark_results.json"
    mp = out / "benchmark_results.md"
    jp.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    mp.write_text(render_markdown(result), encoding="utf-8")
    return jp, mp
