# Known limitations

If something is listed here, do not claim that it works.

## Training

- **Production-parity test gaps still open:** with a real built dataset in `runtime/datasets`, three
  test functions (five cases) still fail on `main` and need a larger redesign of prompt/tool-schema
  generation, not small
  patches: `test_a_rollout_reads_what_training_taught` (tool schema mismatch between the rollout
  environment and the reconstructed sample) and the dataset-dependent RTPO checks
  `test_rtpo_runtime_rejections_use_sft_vocabulary_if_dataset_present`,
  `test_rtpo_success_completion_uses_chosen_language_and_task_specific_state`. These are pre-existing
  on `main` and are not caused by the dataset rebuild.
- **Long CI (`ci.yml`) also has pre-existing production-parity failures on `main`:** with the full
  production prompt and tool registry, `test_prompt_and_tools_fit_the_grpo_budget` measures 26,207
  tokens against a 12,288-token budget, `test_rows_from_changed_scenes` expects the old compact
  `Objective:` message instead of the production environment snapshot, and
  `tests/test_training_stages.py` / `tests/test_training_robustness.py` still expect the older GRPO
  two-value yield shape and stage-stop wording. All reproduction jobs for the committed
  `trajectories/*.json` pass with SAM 3.1.
- **Remaining training blockers (not solved by the latest small fixes):** raw SFT rows are not
  regenerated/rebalanced across outcomes (the wording/outcome mix is unchanged), RTPO preferences
  are a derived artifact and still heuristically generated rather than model-scored (some
  wrong-tool negatives remain unverified by a model and retain a residual XML/plan length side
  cue; inherited raw SFT tool plans/finals sometimes use a different language than row metadata,
  reported separately by the validator), the notebook's Stage-3 `tool_rl` path exists with a
  tiny-model test but no real GPU run yet and its policy still consumes text/result
  transcripts without camera pixels, and task scenes/targets are still shared workcell layouts
  rather than robot-agnostic per-arm scenes. The optional state-only action-head `rl` stage
  remains as a separate path. Reward/verifier physics checks are tightened (pick/sort/connector
  require a prior lift, tighter placement tolerances/height bands, and transport reward is gated
  on lift) but still do not check full bin-wall containment, release, or connector
  orientation/depth; the real-app agent loop still shows uncompacted tool results instead of the
  compact model-facing format used in SFT.

- **Only the SFT stage has a real run so far; RTPO and RL are still untrained.** On Colab T4,
  SFT completed 120 steps in 4485 s (37.4 s/step, no left-out samples, no OOM skips); held-out
  eval accuracy rose 3.12% -> 15.62% -> 18.75% at steps 40/80/120. That is stable but still a
  low accuracy after half an epoch, so no strong tool-use capability is claimed yet. RTPO has
  only tiny-model tests and its T4 timing is estimated; RL has only a tiny-model test and its
  T4 timing is unknown. The notebook budgets are now sized for two sessions per stage (SFT 220,
  RTPO 120, RL 49152 steps) using the measured SFT rate where possible.
- **Hinged tasks use a horizontal lid hinge** (not a vertical cabinet door yet); opening and
  closing are verified by angle and release. Fragile objects lower the configured force limit
  rather than deform; cloth/soft bodies and meaningful pouring remain unsupported.
- **New simulation coverage is real-SAM verified where rows exist, but uneven.** The organized
  dataset has 749 verified, replay-identical protocol-compliant rows covering all 81 scenarios. Real SAM 3.1 runs on `zion-pc` produced verified rows for
  `open_retrieve_close`, `push_to_wall`, `push_long`, `part_open_stiff`, `close_two_drawers`,
  `close_two_partial`, `insert_two_close`, `press_two_buttons`, `open_lid`, `close_lid`,
  `stack_four`, `place_upright`, `slot_bin`, `fragile_object`, `sort_by_shape_four`,
  `push_to_block`, `place_on_platform`, `place_on_shelf`, `stack_three`, `pick_bigger`,
  `open_retrieve_close_stiff`, `push_angled` and the negative/clarification families. Every one of
  the 81 training scenarios has at least 5 rows; the set is 350 truthful-failure rows and 399
  positive/recovery rows. Failed attempts stay in `runtime/targeted/logs/` and are not counted as
  training data.
- **Base Qwen3.5-0.8B is a weak baseline on practice tasks.** In eight fair practice attempts (4 negative/clarification, 4 positive; 320 max new tokens, 6 turns, no truncation) it
  solved 0 and made 0 false-success claims; failure attribution was `model_decision` for all 8.
  An earlier 3-attempt batch at 128 tokens also solved 0 and was truncated. These are baseline
  measurements only; no SFT/RTPO/RL training was run and no improvement is claimed.
- **Only one real model has been trained, and only its imitation stage.** A LoRA adapter of
  Qwen3.5-0.8B trained with SFT solved 24 of 30 changed scenes that no example shows, 1 of 10 on
  five Meta-World tasks with an extra second camera, and 0 of 1 RoboCasa task. Whether later
  imitation runs improve those scores is not measured. GRPO and the general `rl` stage
  have run only with a tiny random model in CI, not with the real model.
- The notebook's Stage 3 is `tool_rl`: PPO on tool calls through the production
  `ToolTaskEnvironment`/`ToolRegistry` with SAM 3.1, replay and per-turn verifier rewards. It has
  static and tiny-model test coverage only; no real GPU run exists yet. Its policy
  currently consumes the compact tool/result transcript and **does not receive camera pixels**,
  so visual tool use in RL remains a gap. The optional general `rl` stage still trains separate action
  heads on state-only Menagerie tasks; its 49 practice combinations exceed `num_envs=16` and it
  records `unused_train_envs`; its success checks use tighter tolerances plus a lift requirement
  but are not full physics/container verifiers.
- The notebook has been run on Colab T4 with real private HF dataset and checkpoint repositories
  through SFT only; RTPO and RL notebooks have not run on a GPU yet.
- Checkpoints have been uploaded to and downloaded from the real Hugging Face Hub, but RTPO and
  RL checkpoints have only been tested against stand-ins.
- Most Cartesian targets of secondary objects (a bin, a socket) are chosen by the expert from
  the depth image, which the model receives only as an image. The rebuild reports this as
  `grounding`.
- When the application runs a trained model through the agent loop, tool results are not yet
  shortened the way training shortens them.
- The reward for faster successes was tested on made-up runs. Its weights are estimates, and whether it makes a
  trained model faster was not measured.
- GPU runs are not bit for bit repeatable.
- Recovery from full GPU memory, a full disk and an unreachable Hub was tested by simulating the error, not on a GPU.
- The sizes of the variation between episodes are estimates. Scripted runs solved 8 of 12 varied scenes and all of the
  unchanged ones. Whether the real model learns better with the variation was not measured.
- With `data.include_images`, every picture attached to a visible message is kept, however many
  a trajectory has. Long image-rich trajectories use correspondingly more memory on small GPUs.
  Image captions in samples are generic (`"image"`); the loadable relative image path remains in
  image metadata as an opaque loading reference and is never rendered into model messages.
- `data.variants_per_task` / `data.languages` only regenerate wordings for tasks present in the
  `PromptVariationStore` (`TASKS_V2`); targeted scenario rows are emitted as recorded (their
  `metadata.language` is preserved).

## Perception

- SAM 3.1 goes by the shape in the picture. In the pick-and-place scene seen from above it scored "yellow cylinder" 0.21, under
  the limit of 0.35, and "yellow circle" 0.93. `localize_object` says so; whether a model then picks the better words is untested.
- SAM 3.1 needs about 4 GB of memory and one to two minutes per phrase on a laptop CPU. Use a GPU
  or `scripts/sam_server.py`.
- It does not know many technical parts by name. Phrases are measured per task, some match
  only from certain cameras, and some are generic ("rectangular device").
- `facebook/sam3.1` is gated, so the public copy `unsloth/sam3.1` is used. There is no video tracking.

## Simulation

- Cables and latches are rigid approximations. Object masses and friction are estimates.
- Contact-heavy tasks can end differently on another CPU or graphics driver.
- Rendering is rasterised, without physically based light.
- The roadmap sorting and narrow-clearance tasks use a single ReBot workbench layout each.
  Room swaps and physical robot validation are untested. Their verifiers measure the final state;
  they do not certify that no flank contact occurred earlier. The placement pad and drawer pull
  have Blender exports but no robot task replay.
- The [targeted tasks](targeted_tasks.md) use simple solid shapes. Masses, friction and drawer resistance are estimates,
  drawers run on one joint without play, and nothing was compared with a real object. Flat things under about 25 mm
  are left out, because `grip_by_sight` often closed above them or lost them.
- Rows of `vary` say that a replay succeeded, but `vary` never repeats a run. Rows of `target` and `takeover` are repeated.
- A straight-down grasp is out of reach in most of the workspace because the wrist is limited to
  about 90 degrees.
- These tasks have an expert that does not solve them yet, so they have no trajectory:
  `rj45_latch_unplug` (the second gripper hits the server housing), `upgrade_mech_valve` (the
  valve tips over when set down), `dual_audio_headphone` (the right arm cannot reach its hover position).
- Most of the task library (`library/task_scenes`) is checked only for structure and loading. Only
  the tasks in `trajectories/` are solved and verified.
- The force skills (`plug_in`, `press_part` and the others) were tried on a cube, a square peg and the USB
  plugs. Doors, valves, screws and clips are untested.
- `plug_in` seated a 10 mm square peg (0.5 mm of play on each side, up to 3 mm off) in 74 of 100 simulated
  tries; one straight `move_linear` did in 30. In 7 of the 26 failures it said `inserted` although the peg had slid
  up between the fingers, so a look afterwards is needed.
- The USB ports of the simulation do not hold a plug, so `pull_test` finds it loose there.
- The contact bench (`bench_*` tasks) practises the other force skills on five simple fixtures: a button, a knob,
  a drawer, a sliding cover and a plug. Each is a body on one joint with a guessed friction, and friction is all that
  holds it. There is no click, spring, thread or lock, and the plug cannot tilt in its socket.
- The rearranged benches (`bench_*_2` and up) change the order, the distances and the amount to turn, pull or slide.
  They never rotate a fixture, because no tool reports the direction of a part. Layouts 6 and 7 are for evaluation only.
- The first trained model saw force-skill examples in its SFT data, but how well it performs the force
  skills on their own tasks has not been measured.

## Hardware

- **The force skills do not run on a real arm.** No hardware driver reports the force on the hand, so they refuse with
  `force_unavailable`. On such arms `servo_contact_move` uses the change of the grip force, which is a weak sign of
  contact.
- **The physical ReBot arm, two real arms, CAN and RealSense cameras are untested.** The adapters
  were tested against doubles.
- Inverse kinematics from the published URDFs was checked by solving poses in software, never on a real
  SO-101, OpenArm, YAM, Metal, OMX or Koch. See [robot_models.md](robot_models.md).
- **No LeRobot arm has been connected.** The bridge was tested against a stand-in for LeRobot, and the
  real package only for robot types, joint names and refusing an uncalibrated arm. Calibration, motion
  and emergency stop with real motors are untested. So is the zero-pose calibration of the reBot.
- LeRobot cameras were tested with files, not with a webcam or a network camera.
- Both ways to read a RealSense were tested with the software device of Intel's library. Its pipeline, which finds
  and starts a camera on the cable, was replaced by a stand-in.
- Depth comes only from RealSense cameras and from LeRobot camera plugins that offer `use_depth`. An Orbbec, ZED or
  OAK-D without such a plugin gives its colour picture at most.
- The built-in reader for webcams was tested with a stand-in device, and the one for network cameras with an
  HTTP stream on the same computer. No real webcam, capture card or RTSP camera was used.
- LeRobot robots without arm joints (Unitree G1, Asimov, Earth Rover) are not supported, and LeKiwi's
  wheels do not move. LeKiwi over the network has no way to switch its motors off from here: cut its power. Two-arm types are set up as two robots.
- Arms that are not in one simulation are not checked for collisions with each other.
- A real camera gives positions only after a person set its place. Setting it, for a fixed camera and for one on
  the arm, was tested with calculated points, never with a real camera and arm.
- The place of a camera on the arm follows the arm. A network camera that sends its pictures late can show where the
  arm was before it stopped, so let the arm rest before a picture counts. Set the place again after the tool offset
  or the model of the robot changed.
- Without depth, one picture does not show how tall an object is. Positions are estimates for upright objects on
  a level surface, checked in one simulated scene with perfect masks. Lens distortion is not corrected.
- Tools were tried in simulation with depth on, off and full of holes, and with cameras moved, badly measured or
  of unknown place. Holes were random or everywhere, not those that a real camera shows on shiny parts.
- No robot reports slip. `assess_grip_stability` notices a drop of force or jaw width; slow creep shows only to a
  camera.
- `check_collision` in simulation knows every fixed obstacle exactly. On a real robot there is no such model.
- Force in simulation comes from contact sensors on both fingers. The real B601 only estimates it from motor torque.
- `grip_by_sight` was tested in one simulated scene with three objects. With perfect masks all 54 grips held: a fixed
  camera, a wrist camera or both, with and without depth, each time in a new place or mounted anew (5 objects lay
  on top of another one). With the real SAM 3.1 eleven grips were tried and held. No real camera or arm was used, and no real
  vision model has watched a grip through it.
  With the arm on a pedestal and perfect masks, a cup was held with all cameras, and a flat phone with the wrist
  camera, but the phone slipped with the fixed cameras alone. Each was tried once or twice.
  SAM 3.1 doubts some names from above. The tool then looks for the same colour among more general things, so
  two objects of one colour side by side can be mixed up. This needs a name of two words or more.
  With a fixed camera without depth the hand came down up to 13 mm to one side of the object, so one finger
  touched first and dragged the arm a little.
  It cannot use a fixed camera that does not see the fingers, unless that camera measures depth and its place is
  set. A fixed depth camera whose place is not set is used for its colour only. Without depth, the height of the table
  must be known. Nothing else may move in the picture, and lens distortion is not corrected.
- With a wrist camera alone, `grip_by_sight` asks SAM 3.1 about 9 to 15 times for the first object and about 5 times
  for later ones. That is slow on a computer without a fast graphics card.
- Emergency stop removes torque and the arm falls. There is no controlled folding.
- **Emergency stop was never tried on a real motor.** Stopping several arms at once, a motor that does not
  answer, a lost connection and a stop during connecting were tested with stand-ins. Software cannot stop a
  robot whose cable or driver failed: keep the power switch within reach.
- Robots that report no position were tested with a stand-in. Their position is the last command, so a
  blocked or slipping joint goes unnoticed by everything except a camera.

## Application

- Learned policies were run with tiny ACT and diffusion models and with doubles. No trained policy has moved a
  physical robot through this application, and the other policy types were not loaded.
- Where there is no depth, two pictures measure an object only if they show the same part of it. A tap handle seen from
  nearly the same side by both was 7 cm off while the answer said 2.5 cm; seen from above and from the front it was
  1 cm off. `perception.pair_cameras` also uses earlier pictures, which are wrong for an object that moved since.
- `press_part`, `pull_part`, `turn_part`, `insert_part` and `plug_in` work by position on the arms of the benchmarks. They
  do not search, and `search_hole`, `pull_test` and `slide_contact` stay refused there. No real arm works this way.
- LeRobot benchmarks were run for a few steps with an untrained policy: PushT, ALOHA, Meta-World, LIBERO and
  RoboCerebra in LeRobot's environment, and Meta-World, LIBERO-plus and VLABench on a simulation server, all on
  a processor. Of the simulations on the Hub only `lerobot/so101-tabletop-mujoco` was run. RoboMME,
  RoboTwin, RoboLab, RoboWild and Isaac Lab Arena were not run. In LeRobot's simulations the language model can
  act only in Meta-World and RoboCasa, where the normal tools move the arm, and no model has been scored that way
  yet. Neither arm has joint commands or force, and Meta-World's hand cannot turn, so many tools are refused there.
- In RoboCasa, calls written by hand solved two tasks: the lever of a toaster and a pizza cutter put into the sink.
  How well SAM 3.1 finds things in these kitchens was not measured. The driven base is not used, so most of
  RoboCasa's tasks are left out. The tests use a stand-in for RoboCasa, because it needs its own environment,
  and those for Meta-World are skipped where LeRobot is not installed. Both were run by hand.
- Replay was tested with doubles, not on a physical robot.
- The Datasets and Benchmarks screens were tested with stand-ins for LeRobot. How smoothly large videos play on a
  slow computer was not measured.
- The Robots, Cameras and Policies screens were tested with stand-in robots, cameras and models. Guided
  calibration and moving by hand have not been used with a real arm.
- opencode was tested as the language model service with version 2.6.7 and a stand-in model behind it. How well
  real models follow the written tool format, and so control a robot through it, was not measured.
- Voice control and commercial language model providers were tested with doubles only.
- Exports in LeRobot format were not loaded with LeRobot.
- The Python sandbox limits accidents. It is not a security boundary against hostile code.
- The local HTTP servers have optional token authentication and no user accounts. Keep them on
  `127.0.0.1`.
- Windows scripts are untested.
- Recorded episodes and events are never deleted automatically.
