# AI Models on the 8 GB CPU-only Target

This page records what was *investigated* and what was *measured* for the required models,
and how the harness keeps them optional. Nothing here is downloaded or loaded automatically.

## 1. Capability matrix

| Backend | Implemented | Tested with mocked inference | Tested with remote / server protocol | Tested with real local CPU inference | Feasible on target (i5-1235U, 8 GB, no GPU) |
|---|---|---|---|---|---|
| SAM 3.1 — `remote` (HTTP client → `scripts/sam_server.py`) | yes | yes (stub HTTP server) | yes (our real server handler + stub engine) | **no** (no GPU machine available) | n/a locally (server runs elsewhere) |
| SAM 3.1 — `local_subprocess` (server in `.venv-ai`, auto-started/terminated) | yes | yes (preflight + protocol tests) | yes | **no** | works in principle; ~2 min/prompt, ~3.7 GB -> only with low-memory override while the UI+sim are running |
| SAM 3.1 — `local_transformers` (in-process, `transformers.Sam3Model`) | yes | yes (fake torch/transformers stack) | – | **yes, real weights, float32 CPU** (standalone probe and provider probe on the pick_place simulation frame; see §2) | **yes but slow**: ~110–125 s per prompt, peak RSS ~3.7 GB; use the low-memory override while UI + sim are running |
| SAM 3.1 — official `sam3` package checkpoint (`facebook/sam3.1`, 3.5 GB fp32) | not used directly | – | – | no | gated on Hugging Face (manual approval); same weights as the BF16 re-quantisation, uncompressed fp32 |
| Classification fallback — classical colour-region segmenter | yes | – | – | yes (runs on CPU in ~0.1 s) | always; **NOT SAM 3.1**, no semantic recognition, prompts ignored |
| Mock segmenter (tests only) | yes | – | – | – | tests only |
| SmolVLA — `remote` (client + `scripts/vla_server.py`, LeRobot `SmolVLAPolicy`) | yes | yes (stub policy server) | yes (handler + fake runtime) | **no** | unknown; CPU flow-matching action generation is expected to be slow, remote GPU recommended |
| SmolVLA — `local` (in-process LeRobot) | yes | no | – | **no** | unknown; LeRobot + torch not installed in the base env, weights not downloaded |
| Demonstration backend ("scripted pick-and-place", perception + IK) | yes | – | – | yes (simulation) | works for simple pick-and-place; **NOT SmolVLA** |
| LLM providers (OpenAI-compatible, Anthropic, mock) | yes | yes (mocked HTTP) | – | no (not required in Stage 1) | depends on provider; remote recommended |
| Voice (openWakeWord/Porcupine, faster-whisper) | yes | – | – | no (packages not installed) | optional; faster-whisper tiny/base int8 is plausible, wake-word model for "Dum-E" must be trained/provided |

## 2. SAM 3.1 — investigation and measurements

**Model**: SAM 3.1 (Segment Anything with Concepts, *Object Multiplex*, released 2026-03-27)
detects/segments/tracks objects from text, point, box or mask prompts; ~841 M parameters; the
image encoder runs at 1008×1008; official checkpoint `facebook/sam3.1/sam3.1_multiplex.pt`
is 3.50 GB (fp32) and gated on Hugging Face (manual approval, SAM License). No
Hugging Face Transformers integration exists in the official repo, but transformers ≥ 5 ships
`Sam3Model`/`Sam3Processor`; the ungated re-quantisation `unsloth/sam3.1` provides the same
weights in BF16 (`model.safetensors`, 1.68 GB) plus INT8/FP8 variants. We downloaded the BF16
transformers-format checkpoint into `models/sam3.1-bf16` (1.6 GB, git-ignored) and installed
torch/torchvision CPU 2.16/0.29, transformers 5.27.1 in the separate AI environment `.venv-ai`.

**Local CPU measurements on the target machine** (i5-1235U, 2 P-cores + 8 E-cores, AVX2 only,
no AVX-512/AMX, 7.5 GiB RAM visible, no GPU; `torch.set_num_threads(6)`; input 320×240 frame,
internally resized by the processor to 1008×1008):

| Configuration | Load | First prompt | RSS | Result |
|---|---|---|---|---|
| BF16 weights (`dtype=bfloat16`, default in the model card) | 1.6 s (mmap) | **did not finish in 14.5 minutes** (235 % CPU, ~2.4 GB RSS) — aborted | ~2.4 GB | not usable: bf16 matmuls on this AVX2 CPU are pathologically slow |
| **FP32 weights on CPU** (`Sam3Model.from_pretrained(..., dtype=float32)`, same 1.68 GB BF16 file converted on load) | **7.1 s**, RSS 3.5 GB | **110.0 s** for prompt "red cube" → 1 instance, score 0.874 | **peak 3.7 GB** | **works**, ~2 min per prompt; no swap/OOM with the desktop running |

Raw logs: `docs/evidence/sam31_local_fp32_probe.log`, `docs/evidence/sam31_local_bf16_probe_aborted.log`,
probe script `docs/evidence/sam31_local_fp32_probe.py`, and `docs/evidence/sam31_provider_probe.log`
(run through `Sam31LocalProvider` with masks, 3-D spatial information and an overlay saved as
`docs/evidence/sam31_real_overlay.jpg`). Summary of the provider run:

**Real SAM 3.1 through `Sam31LocalProvider` on a rendered simulation frame** (`pick_place` scene,
arm in the ready pose, overhead camera 320×240, prompts `["red cube", "blue block", "yellow
cylinder", "green bin"]`, float32, 6 threads, low-memory override enabled because the desktop
held RAM): loaded in ~7 s, **4 prompts in 495.9 s (~124 s/prompt)**, 4 instances returned with
real 3-D spatial information computed from the simulator depth map + camera extrinsics:

| Prompt | SAM 3.1 score | Mask area | Median depth | World centroid from SAM mask + depth | Ground-truth body position (top surface) |
|---|---|---|---|---|---|
| red cube | 0.897 | 384 px | 0.675 m | (0.2692, −0.2125, 0.145) m | (0.27, −0.22, 0.1225) → top z = 0.145 ✓ |
| blue block | 0.865 | 150 px | 0.682 m | (0.3559, 0.0027, 0.138) m | (0.35, 0.00, 0.119) → top z = 0.138 ✓ |
| yellow cylinder | 0.583 | 206 px | 0.668 m | (0.3011, −0.0779, 0.152) m | (0.30, −0.08, 0.126) → top z = 0.152 ✓ |
| green bin | 0.501 | 4070 px | 0.710 m | (0.4752, 0.2273, 0.110) m | bin floor centre ≈ (0.47, 0.22, 0.11) ✓ |

Evidence: `docs/evidence/sam31_provider_probe.log`, input frame
`docs/evidence/sam31_real_input.png`, overlay `docs/evidence/sam31_real_overlay.png`. This is
genuine SAM 3.1 text-prompted segmentation of the simulation, with the harness's depth-based
spatial pipeline agreeing with ground truth to within a few millimetres. The connector scene
("ethernet port" / "ethernet cable" on primitive geometry) and the sorting zones have **not**
yet been evaluated with real SAM 3.1. After `unload()` the process RSS was ~0.96 GB (Python/
torch allocator keeps some freed pages); terminating the `local_subprocess` server returns
everything to the OS.

**Admission check defaults** (`PerceptionConfig`): `local_dtype="float32"`,
`required_free_ram_mb=3800` (weights 3341 MB + 600 MB runtime measured), reserve 700 MB →
needs ~4.5 GB free RAM. With the UI + simulation running (~2.7 GB free) the check fails and
the user must explicitly tick `allow_low_memory` (warning is shown; swap absorbs the rest).
Marginal notes:

* BF16 must **not** be the default on AVX2-only CPUs; the provider default and config default
  are float32 for this reason.
* The in-process provider needs both the harness dependencies (psutil, …) and the AI stack in
  the same interpreter. The supported local path on the target is `local_subprocess`: the
  harness starts `scripts/sam_server.py` with `.venv-ai/bin/python` (which needs only torch,
  torchvision, transformers, safetensors, pillow, numpy, psutil), talks to it over HTTP, and
  terminates it on unload, returning all memory to the OS.
* Mask/box quality was validated on the four `pick_place` prompts above (scores 0.50–0.90,
  spatial centroids matching ground truth); the `object_recognition` /
  `segmentation_quality` benchmark scenarios were not yet run end-to-end with the real model.

### Backends

```
provider = auto               remote (if healthy) → local_subprocess → local_transformers (if AI stack in-process)
provider = remote             RemoteSegmentationProvider(url)            → scripts/sam_server.py on any host (GPU recommended)
provider = local_subprocess   LocalSam31ServerProvider                  → starts .venv-ai server on 127.0.0.1:<free port>
provider = local_transformers Sam31LocalProvider                        → in-process transformers Sam3Model (float32)
provider = fallback           FallbackColorSegmenter                    → NOT SAM 3.1, colour regions only, explicitly labelled
provider = none               disabled
provider = mock               tests only
```

Server protocol (`scripts/sam_server.py`): `GET /health` → status/model/loaded/RSS/latency;
`POST /load`, `POST /unload`; `POST /segment` `{image_base64 (JPEG/PNG), prompts, box_threshold,
mask_threshold, max_masks}` → `{ok, model_id, latency_ms, instances:[{id,label,score,bbox_xyxy,
area_px,centroid_px,mask_rle:{size,counts}}]}`. Masks use COCO-style uncompressed RLE.
Errors are JSON `{ok:false,error:{code,message}}` with HTTP 4xx/5xx. Optional bearer token
(`--token` / `ZION_AGENT_SAM_TOKEN`); default bind 127.0.0.1; no TLS. The server is
self-contained and does not import `zion_agent`.

If local inference is not desired, run on a GPU host:

```bash
# on the GPU machine (CUDA torch):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install "transformers>=5.0" safetensors huggingface_hub pillow numpy
python scripts/sam_server.py --model-dir /path/to/sam3.1-bf16 --host 0.0.0.0 --port 8765 --preload --token SECRET
# in Zion Agent Configuration: provider = remote, Remote URL = http://gpu-host:8765
```

### Overlays attached to the reasoning model

`localize_object` (and `get_image`) save images and return `llm_images` references. The
segmentation overlay draws tinted masks, boxes, a `#index label score` badge, a centroid
crosshair with pixel coordinates `(cx, cy)` and an 8×8 pixel coordinate grid, so a
vision-capable reasoning model can refer to instances by `#id` and pixels when writing
policies. The agent loop base64-encodes those files and attaches them as a user message
after the tool messages when the provider declares `capabilities.vision` (OpenAI-compatible,
Anthropic, mock adapters do). The real SAM 3.1 overlay in `docs/evidence/` was produced by
the earlier plain renderer; the same call path now uses the annotated renderer (not re-run
with weights solely for the cosmetic change).

## 3. SmolVLA — investigation

* Architecture: SmolVLA (LeRobot) — SmolVLM-2 backbone (~450 M params) + flow-matching action
  expert; predicts action chunks from 1–3 camera images, robot state and a language task.
  Checkpoint `lerobot/smolvla_base` (ungated): `model.safetensors` 906.7 MB fp32 plus
  pre/post-processor and normalisation statistics; LeRobot expects observations keyed
  `observation.images.<camera>`, `observation.state` and `task`, and outputs actions in the
  dataset's normalised action space (post-processor un-normalises).
* Memory: ~0.9 GB weights + VLM activations + action-chunk denoising (default 10 flow steps);
  our admission default requires 2.5 GB free RAM.
* CPU inference: not measured (LeRobot + torch are not installed in the base environment and
  the checkpoint was not downloaded). Expect seconds per action chunk on this CPU; the
  intended deployment is the remote server or a GPU machine.
* Integration: `VLABackend` implementations `remote` (local execution loop, server predicts
  action chunks), `local` (in-process LeRobot `SmolVLAPolicy` + `make_smolvla_pre_post_processors`),
  `demonstration` (scripted perception + IK pick-and-place, **not SmolVLA**) and `mock` (tests).
  `scripts/vla_server.py` implements `/health`, `/load`, `/unload`, `/predict` (returns
  `actions` as joint targets in the harness convention; camera renaming via
  `options.camera_rename`). Protocol and lifecycle are tested with a stub runtime; real
  weights remain untested. Assumption to verify on first real run: the checkpoint's action
  dimension/units match the B601-RS 7-DoF joint vector and camera keys match
  (`observation.images.camera1/2/3` on the base checkpoint).
* Lifecycle guarantees in the harness: one execution at a time, progress, cooperative
  timeout, cancellation, completion event, `needs_verification=True` on every finished run,
  never auto-verified.

## 4. Reasoning LLM (future stage)

The LLM layer normalises tool schemas (OpenAI, Anthropic, Gemini, generic), tool arguments
(dict / JSON string / fenced / double-encoded), finish reasons, token usage (OpenAI,
Anthropic, Ollama, Gemini) and structured JSON output; reasoning text is only surfaced when
the API returns it. For this hardware a remote API or a small model served elsewhere is
recommended; nothing is required in Stage 1.

## 5. Voice models

* Wake word: openWakeWord (ONNX, CPU) or Picovoice Porcupine (needs access key and a custom
  `.ppn` keyword for names such as "Dum-E"); or any custom wake-word model through the
  `WakeWordBackend` interface. STT decoding can additionally match the wake word fuzzily
  ("dummy" → "Dum-E") with configurable aliases and sensitivity.
* STT: faster-whisper (`tiny`/`base`, int8 CPU) with language `en` or `pt`; `initial_prompt`
  biases recognition toward the custom vocabulary.
* Neither package is installed in the base environment; both are optional.


## 5. 2026-12-19 hardware migration: RX 6600M ROCm GPU measurements

The harness moved to a 16 GB RAM + **AMD Radeon RX 6600M (gfx1032, 8 GB VRAM)**
machine.  `scripts/rocm_env.sh` (sourced by start/server scripts; also applied
defensively before torch import in the servers/app) sets
`HSA_OVERRIDE_GFX_VERSION=10.3.0`, `HIP_VISIBLE_DEVICES=0`, `HSA_ENABLE_SDMA=0`,
`PYTORCH_ROCM_ARCH=gfx1030` (RX 6600M is gfx1032; gfx1030 is the supported
kernel target).  Without the override, HIP matmul fails with
`invalid device function`.

Measured on this machine (details `docs/evidence/rocm_rx6600m.md`):

| Model / stack | Backend | Result |
|---|---|---|
| torch 2.9.1+rocm6.4 / torchvision 0.24.1+rocm6.4 | `.venv-ai`, device `cuda` (=ROCm HIP) | device reports gfx1030 via override, 8.57 GB VRAM; matmul OK |
| SAM 3.1 (`unsloth/sam3.1` BF16 weights loaded as float16) | `local_subprocess` `scripts/sam_server.py`, `device=cuda`, `dtype=float16` | load 11–17 s; warm ~1.8–2.3 s/prompt (first prompt ~30 s cold); RSS ~4.3–4.6 GB; detected 4/4 connector ports on wrist at 0.79–0.84 and `blue connector` plug at 0.49–0.70 |
| SmolVLA base (`lerobot/smolvla_base`, 865 MB) | `remote` `scripts/vla_server.py` with LeRobot 0.7.1, `device=cuda` | preload 20.2 s, reload 10.8 s, action chunk (50×6) 0.68–1.16 s; RSS ~4.3–4.7 GB, ~2.2 GB VRAM; base checkpoint is **6-D SO-101**, adapted by explicit mapping onto the 7-D B601 (wrist_yaw held); did move the robot but did not complete pick-place (`docs/evidence/smolvla_control_clip.mp4`) |

LeRobot installation in `.venv-ai` keeps the ROCm torch (installed `lerobot
0.7.1 --no-deps` plus missing runtime deps).  The optional unrelated Praxis
policy import in LeRobot 0.7.1 touches a newer `torch._inductor` config key and
is patched to degrade gracefully on torch 2.9.  SmolVLA base normalisation stats
are recovered from the checkpoint's `policy_preprocessor_step_5_normalizer_processor.safetensors`
(`so100.buffer` prefix, used for `action` and `observation.state`).

Limitations: the local CPU measurements in §2–3 above remain valid for CPU-only
machines; GPU timings above are for this RX 6600M/RDNA2 machine only and are not
SmolVLA task-performance claims.


### Trained B601-RS checkpoint test (adrfm/pick_place_b601_smolvla_v1)

`models/pick_place_b601_smolvla_v1` (downloaded from
`adrfm/pick_place_b601_smolvla_v1`) was loaded on the RX 6600M ROCm GPU through
`scripts/vla_server.py`: `device=cuda`, load 32.4 s, `state_dim=7`,
`action_dim=7`, cameras `observation.images.front`/`observation.images.wrist`,
first `/predict` 5.96 s (cold), ~0.49 s warm for a 50×7 action chunk.  The
server now overrides the checkpoint's saved `cuda:1` device before loading,
parses both legacy prefixed and newer per-feature normalizer-stats keys, and
positionally fills unmatched expected camera slots.

Executed on the pick_place scene with the same robot-POV/HUD recorder and
independent verification as the earlier clip (attempt_06):
`partial_success` — 100 steps / 2 chunks moved the B601 smoothly to the green
bin area (final TCP `[0.450,0.190,0.177]` m, wrist camera looking into the bin)
but the red cube stayed untouched at `[0.27,-0.22,0.1225]`.  The model learned
B601 joint-space motion from a different real place-in-box scene with 50
episodes; it does not zero-shot solve this simulated cube/bin task.
Evidence: `docs/evidence/smolvla_trained_b601_attempt_06.mp4`.


### Default VLA setting

The VLA delegation subsystem is **disabled by default** (`VLAConfig.backend =
"none"`, `configs/default.yaml` `vla.backend: none`).  The app no longer starts
the scripted demonstration or a remote/local SmolVLA backend, and switching to
`mode: remote` only switches the fallback perception provider — it never
auto-enables or rewrites the VLA backend.  VLA execution is explicit opt-in only
(`vla.backend: demonstration|remote|local`), including `docs/evidence/` test
drivers such as `scripts/tasks/smolvla_clip.py`.  Existing saved configs that
still contain a different `vla.backend` remain untouched; edit the config/UI to
re-enable if ever needed.
