# Resource benchmark results

- Zion Agent version: 0.1.0
- Platform: Linux-7.3.9-1-cachyos-x86_64-with-glibc2.44
- CPU cores: 6 | RAM: 15.52 GB | CUDA device present: False
- Quick mode: False

## Summary (MiB)

| Phase | Peak / current RSS (MiB) |
|---|---|
| python_baseline_rss_mb | 176.3 |
| startup_rss_mb | 1286.1 |
| idle_rss_mb | 1286.1 |
| simulation_peak_rss_mb | 1274.2 |
| camera_peak_rss_mb | 1358.6 |
| segmentation_peak_rss_mb | 1361.1 |
| integrated_peak_rss_mb | 1361.2 |
| no_robot_idle_rss_mb | 184.3 |
| overall_peak_rss_mb | 1361.2 |

## Fresh-process startup probe (clean interpreter)

- Python baseline 176.3 MiB → after harness import 176.3 MiB (0.0 s) → after construct 184.2 MiB (0.027 s) → after start+connect 1286.1 MiB (0.707 s) → idle 1286.1 MiB
- No-robot app (startup only, no simulation connect): after start 184.3 MiB → idle 184.3 MiB

## Simulation

- Scene: `pick_place`; physics throughput: **4743 steps/s** (0.2108 ms/step)
- 1 s of simulated joint motion executed in 0.1 s wall-clock
- IK: 3.32 ms per solve (20 solves)
- Peak RSS 1274.2 MiB, mean CPU 84.8%

## Camera pipeline

- Resolution [320, 240]
- Overhead RGB-D: 32.27 ms/frame (31.0 fps)
- Overhead RGB: 5.2 ms/frame (192.2 fps)
- Wrist RGB: 30.5 ms/frame
- Peak RSS 1358.6 MiB, mean CPU 108.3%

## Segmentation

- Requested provider: `fallback` -> None (classical-colour-regions (NOT SAM 3.1); backend `fallback`; is_sam31=False)
- Ran: True
- 25.9 ms per request (38.612 req/s), integrated loop 24.8 ms/iteration
- Peak RSS 1361.1 MiB, mean CPU 74.8%

## Integrated peak

- Peak RSS 1361.2 MiB, mean CPU 72.7%, system available afterwards 6619.9 MiB

## Limitations

- SAM 3.1 local CPU inference is only measured when explicitly requested via sam_provider and when weights/resources pass the admission check; otherwise it is reported as skipped.
- SmolVLA inference is not measured here (LeRobot/torch are not installed in the base environment and weights are not downloaded).
- RealSense / CAN hardware throughput requires physical devices; simulated equivalents are measured instead.
- CPU utilisation is the mean of process CPU% samples (100 = one fully busy core; multi-threaded phases can exceed 100).
