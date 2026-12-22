# Known Limitations and Untested Functionality

Nothing in this file is a claim of working functionality. If something is listed here it was
either not tested, tested only with mocks, or found infeasible on the target hardware.

## AI models

1. **SAM 3.1 local CPU inference on the 8 GB target is slow, not interactive.** Real weights
   (unsloth/sam3.1 BF16 checkpoint loaded as float32) ran successfully on CPU: load ~7 s,
   ~110–124 s per prompt, ~3.7 GB peak RSS. The BF16 dtype did not finish a single forward
   pass in 14.5 minutes on this AVX2-only CPU. With the UI + simulation running, free RAM is
   ~2.7 GB, so the admission check (≈4.5 GB needed) fails and loading requires the explicit
   `allow_low_memory` override (swap is used). **Recommended:** run `scripts/sam_server.py`
   on a GPU machine and use the `remote` provider.
2. **Real SAM 3.1 quality has only been checked on the four `pick_place` prompts** ("red cube",
   "blue block", "yellow cylinder", "green bin": scores 0.897 / 0.865 / 0.583 / 0.501, world
   centroids matching ground truth; docs/models.md §2). The sorting zones, the connector scene
   ("ethernet port" / "ethernet cable" on primitive geometry), clutter and partial occlusion
   have not been evaluated with real weights yet.
3. **The official `facebook/sam3.1` checkpoint (`sam3.1_multiplex.pt`) is gated** and was not
   downloaded; the harness uses the equivalent transformers-format BF16 re-quantisation
   (`unsloth/sam3.1`, same SAM License). The official `sam3` video/tracker pipeline is not
   integrated (image segmentation only; no video object tracking/multiplex).
4. **SmolVLA has not been run with real weights.** The local and remote backends, server
   protocol, timeouts, cancellation and verification notices are tested with a stub server
   and a fake runtime only. LeRobot is not installed in the base environment and
   `lerobot/smolvla_base` was not downloaded. Camera-key mapping, action normalisation and
   CPU latency are unverified assumptions.
5. **The demonstration VLA backend is not SmolVLA** and only handles "pick up <object> and
   place it in/on/into <target>" using perception + IK. It succeeded for the red cube → bin
   task in the pick_place scene; the yellow cylinder slipped from the scripted grasp. With
   the non-semantic fallback segmenter it manipulates anonymous regions (it never claims
   verified success).
6. **LLM providers were tested only against mocked HTTP responses** (OpenAI-compatible,
   Anthropic) and scripted mock providers. No real provider was called; there is no real
   LLM-driven long-horizon validation yet (Stage 2). The UI "Run agent loop on objective"
   button and `HarnessApp.run_agent` are wired to the provider layer and tested with a mock
   provider driving end-effector tools, but a real model's tool-calling reliability (choosing
   grasp pitch/yaw, recovering from `ik_unreachable`, verifying outcomes) is unverified.
   LLM-driven summarisation for context compaction is designed for but not implemented
   (compaction is deterministic/structured).
6b. **End-effector IK limits**: exact vertical top-down grasps (pitch 180°) and poses beyond
   the ±90° wrist range are infeasible in most of the workspace and return
   `ik_unreachable` without moving; the scripted demonstration and the docs therefore use
   tilted grasps (e.g. pitch 135° = 45° below horizontal). IK is numerical DLS (not
   analytic), so near singularities convergence can take longer or fail; callers can pass a
   seed (`seed_joint_positions` / `try_restarts`).
7. **Voice wake-word and STT engines are not installed; live audio capture is untested**
   (no microphone, no sounddevice, no openWakeWord/Porcupine model for "Dum-E", no
   faster-whisper). Only the pronunciation normaliser, fuzzy wake-word matcher, transcript
   pipeline and backend factories are tested.
8. **No vision-language "visual steering"** (marking grasp points on an image for a VLA)
   interface is implemented; the VLA request only carries a text task, cameras and options.

## Hardware

9. **Physical ReBot Arm B601-RS is untested.** Adapter logic (CAN IDs, MIT gains, sign
   convention, limits, e-stop, temperature/fault handling) is derived from upstream LeRobot
   and vendor sources and tested against a fake MotorBridge controller. Real CAN timing,
   zero-pose offsets, gripper force behaviour and thermal behaviour are unverified.
10. **Hardware Cartesian control is implemented but untested on the real arm.** The adapter
    computes TCP pose and DLS IK with a pure-NumPy model parsed from the vendored MJCF joint
    chain (verified against MuJoCo FK to sub-millimetre in simulation), and supports
    `solve_ik`, `move_cartesian` and `move_linear_cartesian` with the same grasp-angle
    convention as the simulation; all of it was validated against the fake MotorBridge
    controller only. Real joint zero offsets/backlash and motor tracking will add errors that
    the simulation does not have. `MockReBot` remains only as a physics-free unit-test
    double (not registry/UI supported) and has no IK.
11. **The RS gripper is driven in simple MIT position mode**, not LeRobot's force-limited
    impedance mode; gripping force/slip on real objects is unverified.
12. **RealSense cameras are untested on real devices.** Discovery, USB 2.0/3.0 profile
    negotiation, depth scaling and bounded buffering are tested with a fake driver only.
    No UVC/webcam backend is implemented (`cv2` not installed).
13. **No camera extrinsics calibration for physical cameras.** Spatial reasoning on real
    cameras returns camera-frame coordinates only (no world coordinates) until extrinsics
    are configured — and there is no UI for entering them yet.
14. **Windows scripts (`setup.bat`, `start.bat`) are untested**; SocketCAN hardware access is
    Linux-only; the physical adapter reports `driver_missing`/`hardware_error` cleanly on
    other platforms. Windows MuJoCo rendering relies on WGL (not tested here).
15. **Emergency stop on the physical arm disables torque; the arm falls.** No brake exists;
    a controlled "safe fold" on e-stop is not implemented in the UI (the vendor tool does a
    smooth return-to-zero, the adapter does not).

## Simulation

16. **Physics fidelity is limited by the upstream model.** It uses measured masses and
    inertias and the upstream collision meshes, but contacts/cable deformation are rigid-body
    approximations. The "Ethernet cable" is two rigid capsules + plug box; insertion is not
    physically modelled in detail.
17. **Rendering is software OpenGL** (~30 ms RGB, ~120 ms RGB-D at 320×240; first frame
    ~1–2 s). Larger resolutions/FPS in `normal` mode are slower; there is no GPU path.
18. **Simulation memory is ~1.1 GiB** because of the detailed visual meshes (646k vertices
    after removing inactive camera variants). Further reduction would need mesh decimation.
19. **No human/teleoperation control or video recording** in simulation (scripted or tool
    commands only).
20. `benchmarks/scenarios.py::scenario_object_sorting` zone containment is only partially
    evaluated (executions + final positions recorded; "in zone" thresholds when a semantic
    provider is configured are not asserted); `connector_manipulation` evaluates recognition
    + approach only.

## Data and exports

21. **LeRobot dataset compatibility is unverified.** Exports follow the v2 layout with JSONL
    rows referencing JPEG/depth files (Parquet only if `pyarrow` is installed, which it is
    not here) and were not loaded with the LeRobot loader. No MP4 video encoding.
22. **PyArrow/Parquet path is untested** in this environment.
23. Episodes/events grow on disk without automatic retention or pruning; the UI can delete
    episodes manually; delete `data/` to reset.
24. SQLite writes are synchronous per tool call / event (WAL); high-frequency loops (e.g.
    streaming every camera frame through tools) would be slow — there is no background data
    loader yet.

## UI / operations

25. **UI was exercised by automated offscreen tests and smoke-launched on the real display
    (`--smoke-seconds`), not manually clicked through by a human.** Layout on small screens
    may need scrolling; the window has a minimum size of 1180×760.
26. **No token/context numbers without an LLM provider** — the Usage view shows
    "Unavailable" and a heuristic estimate labelled as such.
27. **One VLA execution at a time and one simulation *world* at a time.** A simulation
    world or hardware roster can now contain **1 or 2 robots** (`RobotSystem`, dual-arm
    shared MuJoCo engine, `hardware.usb_robots`), but only the same robot model is
    supported within one dual simulation world, and dual physical USB/CAN hardware has not
    been tested on real arms (fake MotorBridge controller only).
28. **`live preview` performance** depends on the software renderer; preview captures run
    on worker threads with one in-flight request and drop frames when the UI lags.
29. **Camera setting changes for RealSense** (resolution/FPS/depth) require reconnecting the
    camera; `apply_camera` updates config and persisted values but does not restart a running
    RealSense pipeline.
30. **Config form omits a few fields** (`storage.data_dir` must be changed with `--data-dir`;
    `sim.render_width/height`, `context.token_budget` is stored but only informational;
    `ui.window_*` not editable in the UI).

## Tooling / security

31. **The Python sandbox is a restricted runtime, not an OS security boundary** against
    malicious native code: same OS user, no seccomp/container; however no file, network or
    process APIs are exposed and tool calls are validated/logged. POSIX `RLIMIT_AS` does not
    exist on Windows.
32. **No authentication/authorisation** on the local UI; the SAM/VLA inference servers are
    plain HTTP without TLS (bind 127.0.0.1 or use a token + VPN/SSH tunnel).
33. `scripts/setup.sh` / `setup.bat` were written after the environment was assembled
    incrementally with `uv`; the full setup script was not executed from scratch on a clean
    machine (individual commands were).
34. **Force feedback on the physical arm is an estimate, not a measurement.** The B601-RS
    has no force/torque sensor; `ReBotB601RSAdapter.get_effort()` labels its source
    `motor_torque` and converts actuator torque to force with an assumed 30 mm finger lever
    arm. This path is unit-level only and untested on hardware. In simulation force is the
    summed normal contact force on the finger geoms (`sim_contact`). Robots without any
    force source report `force_source="none"` and `grasp_object` refuses to run.
35. **`verify_grasp` visual confirmation depends on perception + depth.** If no segmentation
    provider is available or the object cannot be localised before/after the lift, it falls
    back to force/opening evidence and states so in `basis`/`notes`. With real local SAM 3.1
    (~2 min/prompt) it is slow; the test double (`tests/helpers.py`, NOT SAM 3.1) is used in
    automated tests.
36. **`ask_model` requires a configured reasoning LLM**, supports a JSON-Schema subset only
    (the same validator as tools), retries once, and has no multi-turn conversation memory
    beyond the supplied `context`. It is unavailable inside saved/run scripts when no
    provider is configured (clear error). The sandbox timeout includes LLM latency.
37. **Vision attachments require a vision-capable provider.** `llm_images` are base64-encoded
    and attached as user messages only when the provider declares `capabilities.vision`
    (OpenAI-compatible, Anthropic, mock). A text-only OpenAI-compatible server may reject
    image parts; no automatic image-description fallback is attempted. Overlays are JPEGs
    at the camera capture resolution; real SAM 3.1 was not re-run solely to regenerate the
    new grid/centroid overlay (the same renderer is used for every provider).
38. **Code-as-policy script library is file-based with no UI editor or per-script test
    runner.** Scripts are validated with sandbox AST rules and run with `run_script`; they
    have no parameters API (pass values via globals/tools or edit and version the script).
39. **Complex cloth-folding and Ethernet-plugging skills are not implemented.** The tool
    surface (IK, force-aware grasp, localize_object, ask_model, script library) is in place,
    but the simulation still has rigid primitives only (no deformable cloth, no detailed
    RJ45/latch/cable insertion physics), and no skill library for those tasks exists yet.

40. **Script-scoped end-effector configuration is intentionally temporary and primitive-based.**
    `configure_end_effector` changes apply only to the running Code-as-Policy execution and
    are discarded on completion, exception, timeout, cancellation or worker crash; they are
    rejected outside scripts (`not_in_script`). Tool collision geometry supports up to 8
    box/sphere/cylinder/capsule primitives and is only validated when the robot provides a
    geometric collision model (simulation); hardware adapters without a collision model reject
    tool geometry with `collision_model_unavailable` and Cartesian motion stays gated. There
    is no persistent per-robot tool profile yet (tool offsets must be re-declared per script).
    Script constraints may tighten but never loosen global safety limits. Physical LeRobot
    adapters and hardware collision-free planning remain unverified on real hardware.
41. **Only the real vendored ReBot Arm B601-RS model is supported.** The previous
    `so101_approx` primitive-geometry placeholder simulation model and the generic
    `hardware://lerobot/<type>` adapters (SO-101/SO-100/Koch/OpenArm/OMX/HopeJR/YAM and
    mobile/humanoid platforms) were removed/disabled under the strict real-model + LeRobot
    parity rule: they lacked real repository URDF/MJCF/meshes and could not match LeRobot's
    configuration identically in simulation and hardware. They remain discoverable only as
    explicitly unsupported/removed entries (never selectable/constructible);
    `set_simulation_robot` refuses removed models. `rebot_b601_rs` shares one canonical
    LeRobot RS config/limits/calibration/zero-home record (`robots/rebot_b601_config.py`)
    between simulation and hardware; effective soft limits are the LeRobot limits
    intersected with the vendored URDF/MJCF mechanical envelope. Scene switches still
    rebuild/reset the single simulation instance.

## Testing/POV subsystem (honest status)

42. **Unavailable evaluation scenarios are not implemented because their assets do not
    exist**: `phone_flat_on_table`, `fold_cloth`, `scoop_popcorn_narrow_container` and
    `narrow_opening_arm_motion` return `inconclusive` with an explicit unavailable reason.
    There is no thin phone asset, deformable cloth physics/scene, scoop/popcorn model or
    narrow-opening collision scene in the simulation.
43. **Autonomous evaluation was exercised only with scripted/mock LLM providers** (and the
    existing provider HTTP tests). A real external reasoning model driving the POV interface,
    long-horizon recovery and the iterative fix loop has not been run; the OpenCode HTTP API
    is tested with local requests, not with a live OpenCode agent session.
44. **Fix application is only automatic when a caller supplies `authorize_fix=True` and a
    fix handler** (backend/tests). The UI/OpenCode API records fix proposals and compares
    repeated runs, but does not edit harness source automatically. Rejected fixes (criteria/
    evaluator/test modification or safety weakening) are detected and recorded, but a
    rejected handler's earlier arbitrary side effects inside the process are not rolled back
    automatically (tests restore them explicitly).
45. **Observation inspection relies on data actually returned/saved by tools.** For
    `localize_object` without a saved depth map the inspector shows spatial metadata but
    refuses to render a depth map/point cloud from it; only `get_depth_map` observations
    (which save the `.npy` + intrinsics/camera pose) support depth previews/point clouds.
    Point clouds are deprojected samples, not meshes/surface reconstructions.
46. **UI zoom/comparison controls are basic** (wheel zoom, drag pan, two-image compare,
    latest-per-camera grid); there is no synchronized pan/zoom, mask color editor, time
    scrubber or per-pixel depth readout. UI tests are offscreen; no human click-through on a
    display was performed.
47. **OpenCode source inspection is read-only and path-allowlisted** (`src/`, `docs/`,
    `scripts/`, `tests/`, `config/`, top-level docs); it is not a general file-system API.
    The testing API is localhost HTTP with optional bearer token (no TLS), like the optional
    model servers.
48. **Training exports reference media by original path rather than copying it**, so moving
    or deleting `data/observations/`/`data/episodes/` breaks image links; the export records
    existence/hash metadata. Qwen 3.5 0.8B fine-tuning itself was not run; the Qwen JSONL is a
    practical chat/tools export but multimodal path placeholders must be adapted to the
    trainer's template. LeRobot loader validation remains pending.
49. **Pre-Phase-2 simulation campaign (docs/evidence/harness_test_campaign_2026-12-19.md)**:
    simulated/IK limits are now intersected with the physical adapter's conservative soft
    limits (some previously sim-only orientations are now correctly refused). Motion tools
    and the physical adapter now enforce velocity/acceleration limits even with explicit short
    durations (longer durations are automatic; motions needing >30 s are refused). Physical
    motor signs were verified algebraically/roundtrip against the fake MotorBridge controller
    but not on a real CAN arm; e-stop on hardware still disables torque and the arm may fall
    (no brake). Hardware Cartesian motion remains refused without a collision model. Real
    physical timing/backlash/thermal/fault behaviour and real SAM/SmolVLA/LLM weights remain
    untested.

## 3D asset, room and scene library (development notebook limits)

1. **No exhaustive visual review or dedicated-PC validation.** Previews were
   rendered only for 8 benchmark stills and two asset contact sheets with the
   classic `balanced` preset on software EGL. All 36 scenes, 24 rooms and 35
   objects compile and pass short smoke tests, but none is marked
   physically validated, GPU validated, or ready for dedicated-PC testing.
2. **Estimated dimensions and physics.** All five reference-reconstructed
   tables and reconstructed objects use dimensions/sizes estimated from
   single/limited photographs. Mass, friction and bbox inertia values are
   engineering placeholders (`physical_properties.status = "estimated"`), not
   measurements.
3. **Collision approximations.** Hollow/curved objects use coarse compound
   boxes (e.g. cup/mug walls, spool bore, curved desk cut-out boxes). External
   CC0 Poly Haven models use convex hulls (concavities filled), except the
   chair's automatic compound boxes; the desk lamp/laptop/container hulls are
   not accurate concave colliders.
4. **Rendering limitations.** Classic MuJoCo uses diffuse textures, shadow
   maps, Phong specular and a single planar reflection approximation; no PBR
   normal/roughness maps, IBL/HDRI lighting, global illumination or
   ray-traced reflections. MuJoCo 4.2's Filament renderer exists but the
   generated light rigs are tuned for classic OpenGL and no Filament
   photometric rig was authored. The logo strip, cup label, gift print and
   fiducial marker are approximations (fiducial not calibrated/decodable).
5. **No deformable continuum objects.** The kitchen sponge only uses soft
   contact parameters; no MuJoCo flex/soft-body asset was authored.
6. **Blender MCP** works only when a windowed Blender session (or equivalent
   event loop) runs the add-on socket server; background `blender -b` builds
   use the direct headless scripts instead. External electronic assets are
   CC0 downloads; Poly Haven metadata declares CC0 but no independent legal
   audit was performed.
7. **Robot-ready scenes** (`library/robot_scenes/`) are compile-validated
   only: arm IK/reach, controller behaviour, collision with realistic tables
   and grasp tests require the dedicated PC/harness. AI perception/VLA tests
   (SAM 3.1, SmolVLA, Qwen 3.5 0.8B) on these scenes were not run.

## Expanded task/scene library (2026-12-19)

49. **Expanded task scenes have not been simulated, rendered or visually
    reviewed.** They were generated and validated with schema/placement checks,
    deterministic XML rebuild hashes and MuJoCo compile/load only
    (`validate_task_library.py`; `physics_stepped=false`,
    `rendering_checked=false`, `ai_models_executed=false`). No physics settle,
    contact, IK/reach, grasp or task execution was run on the notebook.
50. **Procedural assets are primitive/primitive-compound approximations.** They
    provide recognizable shapes, ports/connectors, grasp regions and collision
    proxies with estimated mass/friction/inertia, but flat colours (no
    scanned/PBR textures on the new assets), simplified port/hole geometry and
    no visual review. New tables/work surfaces are also primitive boxes.
51. **Flexible/deformable objects and articulated mechanisms are rigid
    approximations.** Cloth/towels/pouches/pillows use compliant thin slabs
    (`soft_contact=true`), cables are multi-primitive rigid assemblies, and
    drawers/cabinets/case panels/hinges/breakers are static or rigid objects;
    there is no continuum cloth, cable bending physics, granular/liquid
    physics, circuit state or true articulated joint. Opening/closing and
    deformable task evaluators must account for this or be extended with real
    articulated/deformable models on the dedicated PC.
52. **Task specifications are not implemented skills or evaluators.** Success
    criteria/verification descriptions and perception prompts are declarative;
    task-specific independent evaluators, robot policies, IK reachability and
    per-task harness integration are future work. No training demonstrations,
    model-interaction/robot-action trajectories, Qwen SFT samples or GRPO
    rollouts were generated (schemas/validators and empty record builders only).
53. **Expanded robot-POV and SAM 3.1 configs are prepared but unexecuted.**
    Every task scene has cameras including `cam_robot_pov` and a
    `perception.json` (`provider: auto`, SAM 3.1-only chain), but no rendered
    frames, SAM 3.1 inference or robot-mounted task-scene evaluation was run
    on the notebook.

## Global visual overhaul limitations (2026-12-19)

54. **Rendering is still MuJoCo's classic OpenGL rasteriser.** The overhaul adds
    geometry, UV-mapped albedo textures, multi-light/shadow rigs and better
    materials, but classic `mjr` still has no ray-traced GI, image-based
    lighting, PBR normal/roughness maps, true area-light soft shadows, SSR or
    tone mapping. `metallic`/`roughness` attributes are parsed for future
    Filament use but classic ignores them.
55. **Visual verification is systematic but not exhaustive physics testing.**
    All 3 app scenes, all 36 library scenes, all 24 room shells and 19
    representative task scenes across all domains were rendered and inspected
    (9 before + 95 after stills). The remaining 908 task scenes share the same
    generators and pass compile/schema/determinism validation but were not
    individually rendered or physics-stepped on the notebook.
56. **Procedural detail geometry is an approximation, not CAD.** Ports,
    connectors, switches, PC hardware, tools and furniture use reference-based
    primitive assemblies; contacts/pins exist as visible geometry and are
    sub-pixel at 320×240 but are not manufacturing-accurate. Physical
    mass/friction/inertia values remain estimates; power plugs use a single
    bounding-box collider for stable rest.
57. **App scene workbench height is unchanged (0.10 m top) to preserve task
    kinematics/poses.** Lower cabinets are visually dressed as low rolling
    tool carts rather than moving the tabletop to normal desk height.
58. **Environment dressing is visual/static.** Wall outlets, conduit, posters,
    clutter and shelving do not implement electrical connectivity or
    articulated doors; large cabinets carry simple static collision boxes,
    most small dressing is visual-only (group 1) by design.
59. **No new large AI inference, model downloads, training data or heavy
    simulation batches were run**; evidence rendering used only the MuJoCo
    classic renderer at 640×480 and lightweight validation per the notebook
    constraints.


## 2026-12-19 ROCm RX 6600M / Ethernet feedback loop / SmolVLA clip limits

60. **Connector retention is friction/wedge-based, not a true latch.** The
    compound server collision uses chamfered funnel rails and a snug 18.4×13.4 mm
    tunnel around the 16×11 mm plug nose with stiff contacts; after release the
    plug settles with ~11° pitch.  An articulated/compliant RJ45 latch is still
    future work.  The cable remains a rigid attachment (collision masses reduced
    to 2 g each) and does not bend realistically.
61. **SmolVLA base is 6-D SO-101, not a B601-RS policy.** The GPU clip shows the
    GPU inference/action path works and moves the arm, but the base checkpoint
    was not trained for this 7-joint robot (mapping holds `wrist_yaw`, uses
    `so100.buffer` action stats from the checkpoint); it did not pick up the red
    cube.  No SmolVLA fine-tuning/dataset export was done (out of phase scope).
    Camera mapping duplicates the first camera for missing camera3; images are
    not calibrated for the base checkpoint's exact training cameras.
62. **LeRobot 0.7.1 + torch 2.9 compatibility patch.** Optional Praxis policy
    import is gracefully disabled in `.venv-ai`; SmolVLA and other
    used paths are unaffected on this machine, but a fresh `.venv-ai` must
    re-apply the patch (or upgrade to a torch build supporting that optional
    policy).
63. **Attempt HUD MP4s are classic-rasteriser 960×480 at 5 fps target.** Capture
    is software-rendering limited (~3–4 fps during GPU inference/tools); missing
    wall-clock frames are duplicated so duration matches real time.  The HUD is
    concise/truncated; full data lives in the JSON bundle.
64. **Localization bias in overhead vs wrist views.** Overhead camera sees port
    bezels from above (Z biased high); wrist front view is used for port X/Z with
    overhead for Y.  Works on this scene/task (verified 1.8 mm lateral, 14.1 mm
    depth) but is not a general multi-view calibration procedure.
65. **ROCm measurements are single-machine, single-model-load observations.**
    GPU timings/memory are measured on the RX 6600M (gfx1030 override), not
    guarantees; physical hardware/CAN was not tested.  SAM 3.1/SmolVLA were not
    run simultaneously (8 GB VRAM), and no full task-library physics/AI sweep
    was performed.  (Superseded 2026-12-19: Live Sim gallery now shows only the
    current simulation generation and composited overlays; old on-disk attempt
    bundles and standalone B&W masks are excluded — see item 70.)

67. **B601-RS training notebook is not Colab-executed here and community
    checkpoints/datasets have mixed frames and licensing.** The notebook
    (`notebooks/train_smolvla_rebot_b601.ipynb`) and its dataset/model survey
    (`docs/training_rebot_b601.md`) were validated against the live Hugging Face Hub
    metadata on 2026-12-19 and all notebook cells pass Python syntax checks, but no
    end-to-end SmolVLA training or rollout was run. Datasets use different joint
    frames/units: `adrfm/pick_place_b601` and a few others use raw/URDF degrees
    (matching this harness), official `rebot_b601_follower` datasets use negated
    public-RS joints, and `bowenszhu/*` uses radians relative to a reference profile.
    The notebook merges only schema-identical datasets; public-frame or radian
    checkpoints must not be sent directly to this harness without conversion.
    Licences/community verification vary (some datasets have no licence metadata).

68. **Zero-shot ready B601-RS checkpoint does not transfer to this simulated
    pick-place task.** `adrfm/pick_place_b601_smolvla_v1` (trained on 50 real
    place-disk-in-box episodes) loaded and ran smoothly on GPU (100 steps, 2
    chunks; final TCP near/above the green bin `[0.450,0.190,0.177]`) but the
    red cube was never grasped or moved.  It is useful as a base checkpoint for
    the `adrfm_harness_raw` training preset, not as a zero-shot solution for
    this scene/task.  Its wording/prompt and starting distribution also differ
    from the simulated cube/bin task.  `scripts/vla_server.py` was hardened to
    handle its saved `cuda:1` device, unserialized per-feature normalizer stats
    and camera-key mismatch (`overhead`/`wrist` -> `front`/`wrist`).

69. **VLA delegation is disabled by default.** After the failed SmolVLA B601
    attempts, the default `VLAConfig.backend` and `configs/default.yaml` are
    `none`; no demonstration/remote/local VLA process starts on boot and remote
    mode does not auto-enable VLA.  The optional VLA code remains in the repo
    for explicit opt-in only; existing configs with a non-`none` backend keep
    their explicit setting.


## 2026-12-19 UI refactor verification limits

70. **Connected Robot (USB) Save Setup was exercised with a fake RealSense driver and a
    failed CAN/hardware connection.** The integrated non-blocking panel persists camera
    names/IDs while the workspace remains visible/live; a physical B601-RS/CAN bus and
    physical RealSense device were still not available for hardware validation. Missing
    driver/device/CAN is reported as warnings rather than blocking the workspace.
71. **Screenshots were captured with Qt's offscreen platform** at 1480×920 (same widget
    layout as the desktop window) and inspected for overlap/clipping/stale frames; they do
    not replace manual testing on a physical display/theme scale factor.


72. **Dual physical USB/CAN robots were verified with fake MotorBridge controllers and a
    fake RealSense driver only.** Two distinct ports (`can0`/`can1`), per-arm tool selectors,
    Emergency Stop-all and per-robot camera mapping are covered by tests/UI screenshots;
    physical arms/CAN adapters, dual-arm gantry/workspace collisions and real dual-camera
    bandwidth were not hardware-tested. The configured UI also remains usable when both arms
    are offline (saved roster preserved, warnings shown).

## Multi-robot, force/damage telemetry and simulation-realism upgrade (2026-12-19, worktree `harness-sim-realism`, branch `feat/sim-realism-tasks`)

73. **Dual simulated arms are one shared MuJoCo world, not two independent engines.** The
    engine namespaces two copies of the same robot model (`left__*`/`right__*`) and checks
    inter-arm contacts/clearance. Mixing different robot models in one dual world is
    rejected (`unsupported_model_mix`). IK/reach and collision behaviour per arm was smoke
    tested on the 25 registered showcase scenes; the 1049 task variations were checked
    analytically (conservative reach envelope, base placement, workspace overlap) and
    compiled, not IK/physics-stepped for every variation on this notebook.
74. **Analytic reachability is an envelope approximation, not full IK sampling.** The
    validator uses a 0.58 m horizontal radius / forward-origin conservative ReBot B601-RS
    envelope, table 0.10 m above base parity, base/pedestal clearance, fixture footprint
    intersection, AABB approach-clearance checks and dual-mount/workspace overlap. It
    cannot prove every grasp orientation is IK-feasible; full per-task IK/collision sweeps
    remain dedicated-PC work.
75. **Procedural task assets remain reference-based primitive assemblies with estimated
    physics.** The 16 new objects (USB charger brick, compact USB hub, NVMe USB-C enclosure
    and M.2 module, 3.5 mm headphone plug, USB audio interface, flat smartphone, four
    stacking cups, flat tactile button, raised button box, PCB, snap-fit enclosure base/lid,
    DIN rail, DIN terminal block, DC barrel panel/plug/cable) add richer geometry, texture
    mappings, predicted calibration offsets and explicit CC0/attribution metadata to
    manifests, but dimensions/mass/friction/inertia and connector mating forces are
    engineering estimates, not CAD/survey data.
76. **Force/torque limits and damage are simplified simulation states.** Per-body limits are
    estimates; overload/slip/damage detection is evaluated from contact forces/actuator
    torques, with damage reducing friction to 25 % and recording fault codes. This is not a
    fracture/plasticity/thread-stripping material model, and physical ReBot force remains a
    motor-torque estimate with no F/T sensor. Snap-fit clips/connector latches are rigid or
    compliant-contact approximations.
77. **Lighting/materials are still rasterisation approximations.** The upgraded rigs use a
    shadow-casting ceiling spot as a soft-overhead stand-in, non-shadow fills/bounce and
    emissive fixture panels; PBR metallic/roughness scalars and albedo textures are emitted
    in materials but classic OpenGL ignores true PBR/IBL/normal/roughness maps and has no
    ray-traced soft shadows or GI. Some dark ESD surfaces remain low-key in small close-ups.
78. **No new web models were downloaded in this change.** Existing cached CC0 Poly Haven
    external models/textures (8 models, provenance in `library/manifests/external_assets.json`)
    were reused where useful; new assets are project-generated CC0 procedural assets whose
    manifests carry source/license/attribution/reference notes. No independent license audit
    of external downloads was performed.
79. **Visual verification scope.** All 25 registered harness simulation scenes (17
    single-robot + 8 dual-robot) were rendered with robots placed, plus 23 close-up
    inspection views/crops (`docs/evidence/sim_realism/`). The 1049 expanded task-scene
    variations were **not** all rendered or physics-stepped on this notebook per AGENTS.md
    §33; their visual quality is represented by the upgraded showcase scenes and shared
    generator/materials. Full rendering must be run on the dedicated PC.
80. **Real dual-USB hardware control remains untested.** Discovery/config parsing,
    distinct ports, per-slot calibration offsets, tightened safety limits, camera bindings
    and independent state/telemetry were verified with the fake MotorBridge controller and
    registry tests; no two physical USB/CAN arms or two physical cameras were available.
    Generic LeRobot dual USB slots were removed/unsupported (rejected when old configs
    contain them). Hardware still has no inter-robot collision model.
81. **No live agent training/evaluation episodes, no AI inference.** As requested in this
    scope, only environment building/storage/static validation/smoke tests/renders were run;
    no SAM 3.1/SmolVLA/LLM inference, training data generation or GRPO rollouts were run.


## 2026-12-19 Robot model parity restoration and integrated setup panel

82. **LeRobot parity verification is config/model/static plus real-MuJoCo/fake-CAN tests,
    not physical hardware validation.** `scripts/validate_robot_parity.py` and
    `tests/test_robot_parity.py` verify the real vendored B601 URDF/MJCF/mesh files,
    URDF↔MJCF kinematic-chain agreement, identical sim/hardware LeRobot RS
    joint names/order/directions/limits/scaling/zero-home poses/default calibration
    fields, and that removed placeholder/generic-LeRobot/mock robots are marked
    unsupported/removed and rejected. The physical arm, CAN bus, calibration offsets and
    tracking remain untested on hardware as before.
83. **Effective B601 soft limits are slightly tighter than the vendor/LeRobot numbers where
    the real URDF/MJCF mechanical envelope is narrower** (e.g. elbow 200° profile vs 3.14 rad
    ≈179.91° URDF/MJCF, wrist_flex 90° vs 1.57 rad ≈89.95°). Both simulation and hardware
    enforce the same intersected limits; the raw LeRobot profile limits are reported
    separately in `lerobot_config`/parity evidence.
84. **Integrated setup panel screenshots are Qt offscreen captures** at 1480×920
    (`main_ui_setup_open.png`, `main_ui_setup_open_usb_two_robots.png`,
    `main_ui_setup_open_scrolled.png`, `main_ui_setup_collapsed.png` plus refreshed tab
    captures). The panel is non-blocking and collapsible; manual click-through on a physical
    display/scale factor was not performed.


## 2026-12-20 Sim-to-real hardening, cable stress suite and recovery toolkit

85. **Anti-cheating audit is static + dynamic over model paths, not a proof of absence of
    every future leak.** `scripts/audit_sim2real.py` scans tools/agent/perception/VLA for
    forbidden ground-truth helpers and audits 18 model-origin tool payloads (0 forbidden
    fields) and image attachments (only camera images/overlays). A future handler could
    accidentally return a new simulator-only key not in `SIM_ONLY_KEYS`; the central
    sanitizer and its regression tests are the guard, and simulator bookkeeping keys should
    be added there when introduced.
86. **LeRobot parity covers only the supported vendored ReBot B601-RS model** (single-arm
    `main` and dual-arm `left`/`right`), verified against the installed LeRobot RS profile
    and `bi_rebot_b601_follower` namespacing in `.venv-ai`; all generic LeRobot platforms
    (SO-101, SO-100, Koch, OpenArm, OMX, HopeJR, YAM, mobile/humanoid entries) remain
    removed/unsupported because real repository model files are absent. LeRobot's RS
    profile has no numeric gear-ratio field, so gear verification is limited to motor model,
    CAN IDs and direction sign. Physical CAN/hardware calibration, timing and motor signs
    remain untested on a real arm.
87. **New cable scenarios are rigid-body approximations with jointed flexible cables, not
    continuum or articulated USB-C/RJ45 material models.** Cables use 12–18 capsule bodies
    on ball joints with stiffness/damping and a static anchor; plug housings are compound
    boxes; the RJ45 latch is a hinged spring tab catching on a static lip. Latch depression
    in the stress probe is applied at the latch hinge (equivalent to a pressing finger);
    the dual-arm scene passes IK/collision validation, but a full dual-arm grasp + depress +
    pull policy was not executed end-to-end. USB wrong-type blocking is geometric for
    USB-A into USB-C (USB-C into a larger USB-A opening is prevented by type/label
    assignment checks, not a physical keying feature).
88. **Cable stress results are simulation measurements (MuJoCo `sim_contact`), not
    hardware validation.** The slip-adaptation loop used the evaluation-only scene manifest
    for grasp pose setup and the production tool path (`move_pose`/`grasp_object`/
    `assess_grip_stability`/`move_relative`) for the recovery behavior; `motor_torque`
    hardware force remains an estimate without an F/T sensor. Force limits/friction values
    (14 N/18 N, friction 0.30 vs 2.0) are engineering estimates.
89. **Latency numbers are mock-provider/base-venv measurements on this notebook** (CPU,
    software EGL rendering ~550 ms per 160×120 RGB/depth capture): prompt 23.5 k chars,
    tool schemas 94 k JSON chars, environment snapshot ~20 ms, mock 3-turn loop 95 ms.
    Real provider/network and GPU model latencies dominate in deployment and were not
    measured here.
90. **VisionPsy2 training pipeline and dataset generation were not run on a Colab T4.**
    Unsloth/model loading of `qvac/VisionPsy2-850M`, vision-LoRA GRPO and real model
    rollouts are written for T4 but not executed on this machine (no T4/CUDA or model
    weights). Only the dependency-free numeric dry-run, a tiny `.venv-ai` torch CPU
    dry-run, unit tests and real MuJoCo env reset/step smoke tests ran.
91. **Phase 2 dataset synthesis uses a deterministic scripted expert with offline
    scene ground truth for target selection/independent verification**, never inside
    model-facing messages/POV context; it is synthetic tool-call SFT/GRPO data, not a
    recorded LLM policy. It uses the explicit `fallback_colour` segmenter (labelled NOT
    SAM 3.1) because SAM 3.1 weights/server are not run on the notebook; no SAM 3.1
    masks, standalone black-and-white masks or raw debug files are exported.
92. **Expanded task-library scenes remain compile-only** (371 task specs / 1049 static
    task-scene variations) per AGENTS rule 33; the Phase 2 generation sweeps all 31
    registered harness simulations (single- and dual-arm, cable/USB/Ethernet plug-unplug,
    latch, NVMe, slip, button, cup, phone, PCB/snap-fit) and records this scope in its
    manifest instead of claiming execution of the 1049 static variations.

93. **Clean shortest-valid-path dataset v2 uses a deterministic observation-driven policy and
    the explicit internal colour/depth perception provider, not SAM 3.1 or an LLM policy.**
    `datasets/grpo_dataset_v2/` holds 31 verified rows — **31 `one_shot`, 0 `recovery`**, zero
    failed attempts — covering all 31 registered scenarios (8 dual-arm cooperative + 23
    single-arm). It contains only `manifest.json`, `sft.jsonl` and 124 linked JPEG media files
    (4 per episode), with zero absolute paths, zero banned simulator/mock/fallback/ground-truth/
    robot-brand terms and clean-layout hygiene (`audit_dataset_v2.py` `ok=true`). Remove-and-
    replay minimization reduced 1691 → 554 tool calls; all 31 shortest paths were replay-refreshed
    twice from clean reset with full seed coverage and matched canonical trace/image signatures
    (deterministic replay all-pass). Ground truth is used solely by the independent post-attempt
    verifier and privileged diagnostics, never in model-facing observations/policies. The
    previous 29-row pre-genuine-policy build is archived under
    `../scraps/dataset_v2_pre_genuine_policies/`; the two old exclusions (`upgrade_net_patch`,
    `cable_slip_oily`) now pass with honest staging/affordances and physical verifiers. Honest
    limits: policies are deterministic observation-driven experts (not an LLM/SAM 3.1 run), all
    are simulation-only and hardware remains untested; in `dual_handoff_nvme` the rigid cable's
    NVMe-side USB-C end is physically mated and verified while the opposite USB-A end is not
    simultaneously mated into the hub (the verifier checks the reoriented NVMe port aims toward
    the hub); expanded 1049 task-library scenes remain compile-only (AGENTS §33); checkpoint
    media are duplicated under `grpo_dataset_v2_diagnostics/checkpoints/media/` as resume
    evidence, not inside the clean dataset.


## 2026-12-22 Robot-agnostic Menagerie integration and RL environments

94. **Menagerie catalog scope is fixed-base manipulator arms; robot-specific
    physical validation is not claimed.** 24 Menagerie arm directories (+ the vendored B601) are cataloged and
    introspected automatically from their MJCF; 9 are vendored offline and
    covered by compatibility tests (B601 + Panda, UR5e, iiwa14, Kinova Gen3,
    SO-101, SO-ARM100, WidowX 250S, Dynamixel 2R, Lite 6); 12 additional
    catalog models were smoke-loaded on demand. Quadrupeds, humanoids, drones
    and standalone dexterous hands are not integrated as RL robots. Google
    Robot is mounted as a fixed-base arm (its tall mobile base makes tabletop
    tasks impractical without a task-specific mount). Multi-actuator grippers
    with unusual separate jaw drives (Google Robot) use a single scalar opening
    command and approximate calibration; standard parallel-jaw grippers are
    calibrated/tested. Dual-arm scenes still require the same robot model on
    both mounts. On-demand Menagerie fetching requires GitHub network access
    (tree API rate limits apply without `GITHUB_TOKEN`) unless assets are
    vendored/pre-cached; no full repository clone is performed. RL rewards use
    evaluation-side ground-truth object poses (never included in default
    observations; opt-in privileged observations are explicitly flagged).
    RL tasks are shaped-reward environments without scripted solutions; the
    Colab notebook's PPO smoke was verified only with a tiny `.venv-ai` CPU
    run, not a full T4 training campaign, and physical hardware execution of
    Menagerie robots is untested.

## Qwen 3.5 0.8B three-stage training pipeline (2026-12-22)

* Full `Qwen/Qwen3.5-0.8B` training on Colab T4/A100 was **not run** while preparing the
  pipeline. Verified locally in `.venv-ai` (torch 2.9.1, transformers 5.27.1): real Qwen3.5
  tokenizer/config/chat template offline, tiny `Qwen3_5ForConditionalGeneration`
  forward/backward, LoRA target injection, saved-tiny-model loader round trip, SFT +
  checkpoint resume, GRPO + reference KL + Stage-1 replay through the real MuJoCo tool
  environment, Stage-3 PPO on `RobotAgnosticRLEnv(reach)`, and baseline-evaluation pipeline
  smoke. Full-scale quality, T4 timings and peak VRAM remain unmeasured; memory estimates
  for QLoRA/full fine-tuning in `docs/training/three_stage_pipeline_research.md` are labelled
  estimates.
* Synthetic physical-reasoning rows are generated from robot specs/analytic geometry, not
  measured sensor data; they are auxiliary supervision and evaluation material, not a
  replacement for interactive simulation RL.
* Stage 2 rollouts use compact text observations (no image attachments) to bound context;
  vision-capable SFT/vision LoRA targets are still trained. Stage 3 uses a lightweight
  discrete actor/critic head over Qwen3.5 hidden states with a tokenized action codec, not a
  full continuous VLA; camera observations are summarized as shape/statistics for the head.
* Menagerie robots in Stage 3 are used only when their sparse-fetch assets are available;
  unavailable models are reported/skipped, never substituted. Full multi-robot Menagerie
  RL training campaigns were not run.
* The Zion Agent source repository (`https://github.com/gabrielbosse1/zion-agent`) and the
  training-artifacts repository (`https://github.com/gabrielbosse1/zion-agent-qwen35-training`)
  are both public; the Colab notebook clones them without a GitHub token and only `HF_TOKEN`
  is required for Hugging Face access/upload. An optional `GITHUB_TOKEN` is needed only to
  push run artifacts. Neither public repo contains credentials.
* HF upload, public-repo artifact push and full public-source Colab checkout were not
  executed; missing tokens/dependencies raise explicit errors rather than falling back.
* Prompt variations preserve task semantics by construction and semantic-contract hash
  checks; pt-BR variants are curated paraphrases + fixed Portuguese templates, not a
  certified translation benchmark. RL reward shaping is bounded/verifier-gated with
  reward-hacking and KL/regression gates, not a formal safety proof.

## PC real-model smoke verification (2026-12-22)

The full notebook smoke configuration (baseline eval + SFT + GRPO + RL + eval/regression
gates + export) was executed locally with real `Qwen/Qwen3.5-0.8B` weights on the PC's
8 GB AMD Radeon GPU (ROCm 6.4, torch 2.9.1+rocm, transformers 5.27.1): it completed in
218.4 s with 4-case baseline/SFT/GRPO evaluations and RL evaluation on `rebot_b601_rs`
(7-dim) + `franka_emika_panda` (8-dim), all regression gates `ok`. Hub kernelization is
disabled by default (`use_kernels=False`) because it requires triton on ROCm; the reference
PyTorch FLA path is slower. Full production-length training (120 SFT steps / 30 GRPO steps /
256 RL steps) was not run on the PC; T4/A100 timings and peak VRAM for production remain
unmeasured. Full T4 training and HF upload were not executed.

See `docs/requirements_and_edge_cases.md` for the complete requirements matrix and tested edge-case behavior (no camera, missing/disabled camera, no depth/RGB-only, missing intrinsics/extrinsics, no RealSense, perception unavailable, new robot models/no-gripper robots, and Stage 2/3 training degradation).
