# Training SmolVLA for the Seeed reBot Arm B601-RS

This note records the Hugging Face datasets and checkpoints found for the
**reBot Arm B601-RS** (RobStride RS06/RS00, 6 arm joints + 1 gripper = 7-D
state/action) and documents the Colab training notebook:

**Notebook:** `notebooks/train_smolvla_rebot_b601.ipynb`  
**Based on:** Hugging Face's recommended
[Train SmolVLA with LeRobot](https://github.com/huggingface/notebooks/blob/main/lerobot/training-smolvla.ipynb)
Colab notebook, with the dataset setup replaced by the B601-RS presets below.

> Status: the notebook, dataset metadata and checkpoint configs were checked
> against the live Hugging Face Hub API on 2026-12-19 and all code cells pass
> Python syntax checks. The notebook has **not** been run end-to-end on Colab
> in this environment; run it in a GPU Colab session/local CUDA/ROCm session
> before trusting a trained checkpoint on hardware.

## 1. Recommended datasets on the Hugging Face Hub

### Multi-dataset preset (default in the notebook): RoboCrafty B601-RS sort suite
All four datasets below have identical `robot_type=rebot_b601_follower`,
`fps=30`, 7-D state/action with the same joint names, and three cameras
(`front_wide`, `gripper`, `high_oblique`, 360×640 video), so LeRobot can merge
them into one multi-task dataset. Licence: Apache-2.0.

| Dataset | Episodes | Frames | Tasks |
|---|---:|---:|---:|
| [`RoboCrafty/rebot_sort_bottle`](https://huggingface.co/datasets/RoboCrafty/rebot_sort_bottle) | 48 | 40,929 | 1 |
| [`RoboCrafty/rebot_sort_keys2`](https://huggingface.co/datasets/RoboCrafty/rebot_sort_keys2) | 22 | 10,049 | 1 |
| [`RoboCrafty/rebot_sort_keys3`](https://huggingface.co/datasets/RoboCrafty/rebot_sort_keys3) | 36 | 18,563 | 1 |
| [`RoboCrafty/rebot_sort_towel2`](https://huggingface.co/datasets/RoboCrafty/rebot_sort_towel2) | 32 | 13,797 | 1 |
| **Merged total** | **138** | **83,338** | **4** |

Related ready-merged datasets from the same author:
- [`RoboCrafty/rebot_sort_merged_V2`](https://huggingface.co/datasets/RoboCrafty/rebot_sort_merged_V2) — 137 episodes / 86,218 frames / 2 tasks
- [`RoboCrafty/rebot_sort_merged_V3`](https://huggingface.co/datasets/RoboCrafty/rebot_sort_merged_V3) — 173 episodes / 104,781 frames / 3 tasks

The notebook validates that all selected datasets share `robot_type`, `fps`
and feature schema, then merges them with the official
`lerobot-edit-dataset --operation.type merge` tool. LeRobot 0.7.1 does not
accept a list for `--dataset.repo_id` directly (`MultiLeRobotDataset` raises
`NotImplementedError`), so merging first is the supported route.

### Harness-compatible raw/URDF-frame preset: `adrfm/pick_place_b601`
[`adrfm/pick_place_b601`](https://huggingface.co/datasets/adrfm/pick_place_b601):
50 episodes, 15,905 frames, 30 fps, 2 cameras (`front`, `wrist`), 640×480,
7-D state/action in **raw/URDF B601 joint degrees** (shoulder_lift/elbow positive,
gripper 0..270 raw degrees) — the frame used by this repository's simulation and
`RebotB601RSAdapter`. Licence Apache-2.0. This is the default dataset for the
`adrfm_harness_raw` preset, which can be fine-tuned from the ready checkpoint
`adrfm/pick_place_b601_smolvla_v1` (2 cameras, 7-D state/action).

Other raw-frame datasets found (not identical schema to `adrfm/pick_place_b601`,
so use as standalone/after conversion):
- [`Wangzhaowu/rebot_b601_rs_single_arm_block_stacking`](https://huggingface.co/datasets/Wangzhaowu/rebot_b601_rs_single_arm_block_stacking)
  — 60 episodes, 35,185 frames, 25 fps, 20 block-stacking tasks, cameras `main`/`wrist`,
  Apache-2.0, raw positive degrees.
- [`miracle-techlink/rebot_shakehands`](https://huggingface.co/datasets/miracle-techlink/rebot_shakehands)
  — 100 episodes, 73,801 frames, 30 fps, cameras `front`/`wrist`, raw positive degrees;
  no explicit licence metadata (check before use).
- [`thehanazhang/b601_rs_manipulate_package_v3_150`](https://huggingface.co/datasets/thehanazhang/b601_rs_manipulate_package_v3_150)
  — 150 episodes, 39,559 frames, 30 fps, 1 wrist camera, raw positive degrees, Apache-2.0.
- [`thehanazhang/b601-button-press-pi05`](https://huggingface.co/datasets/thehanazhang/b601-button-press-pi05)
  — 88 episodes, 4,502 frames, 15 fps, wrist+side cameras, raw positive degrees.
- [`adrfm/b601rs_bin_pick_place_filtered`](https://huggingface.co/datasets/adrfm/b601rs_bin_pick_place_filtered)
  — 20 episodes, 17,775 frames, 30 fps, side+wrist cameras; mixed elbow sign convention
  (`elbow_flex` negative) vs the simulator canonical frame — inspect before use.

### Public-RS-frame datasets (official LeRobot `rebot_b601_follower` profile)
The new LeRobot B601 driver uses `joint_directions = -1` for all joints
(`motor_family=rs`); datasets recorded through it therefore have negative
`shoulder_lift`, `elbow_flex`, `wrist_yaw`, `wrist_roll`, `gripper`
(limits e.g. shoulder_lift `[-170, 0]`, elbow `[-200, 0]`, gripper `[-270, 0]`).
This is the **opposite sign** of this repository's canonical raw/URDF frame.
A public-frame checkpoint needs sign conversion if sent directly to this
repository's simulator/harness; it can be used directly with LeRobot's
`rebot_b601_follower --motor_family=rs` hardware driver.

Notable public-RS-frame B601-RS datasets (all 7-D, 30 fps unless noted):
- [`eugene123tw/rebot-b601rs-honeycomb-two-blocks`](https://huggingface.co/datasets/eugene123tw/rebot-b601rs-honeycomb-two-blocks)
  (150 eps, 79,975 frames, 1 task) and
  [`...-v2`](https://huggingface.co/datasets/eugene123tw/rebot-b601rs-honeycomb-two-blocks-v2)
  (100 eps, 92,626 frames, 2 tasks): **exactly identical schema**, mergeable pair,
  cameras `overview`/`wrist`, Apache-2.0.
- [`bowenszhu/rebot-b601-t1-pick-place`](https://huggingface.co/datasets/bowenszhu/rebot-b601-t1-pick-place)
  (50 eps, 43,607 frames, 1 task) + [`bowenszhu/rebot-b601-t2-language-squares`](https://huggingface.co/datasets/bowenszhu/rebot-b601-t2-language-squares)
  (60 eps, 47,352 frames, 4 tasks): identical schema, B601-RS, cameras `scene`/`wrist`,
  CC-BY-4.0. **Caution:** README states state/action are in **radians** relative to
  joint-reference profile 08, not raw degrees; the authors report SmolVLA 13/15 on
  Task 1 and 12/20 on Task 2 in their own evaluation.
- [`RoboCrafty/rebot_sort_*`](https://huggingface.co/RoboCrafty): the multi-task group
  used by the notebook (see above), cameras `front_wide`/`gripper`/`high_oblique`.
- [`binhpham/rebot-hanoi-tower-100`](https://huggingface.co/datasets/binhpham/rebot-hanoi-tower-100)
  (200 eps, 170,575 frames, 2 tasks, cameras `arm_camera`/`overhead_camera`; related
  50/200/400-episode variants share schema) — public frame, Apache-2.0.
- [`MakinoKF/rebot_pick_bolt_on_scale_dataset_20261127_130824`](https://huggingface.co/datasets/MakinoKF/rebot_pick_bolt_on_scale_dataset_20261127_130824)
  and related bolt/nut datasets (cameras `left`/`top` or `right`/`top`), public frame.
- [`nikodembartnik/rebot_mini_towel_folding_merged`](https://huggingface.co/datasets/nikodembartnik/rebot_mini_towel_folding_merged)
  (200 eps, 246,494 frames, cameras `top`/`wrist`) — large towel-folding set, public frame.
- [`chenproject35/pick-and-place-b601-60ep-yaw0-v2`](https://huggingface.co/datasets/chenproject35/pick-and-place-b601-60ep-yaw0-v2)
  and HIL/DAgger variants (cameras `cam_front`/`cam_wrist`, 30 eps to 119 eps),
  public frame, Apache-2.0.
- [`Harshmuriki/rebot_pick_place_wrist_v2`](https://huggingface.co/datasets/Harshmuriki/rebot_pick_place_wrist_v2)
  / `v3` (DM follower, 15 fps, cameras `overhead_image`/`wrist_image`) — DM variant, not RS.
- [`3a279/b601-rs-blended-train`](https://huggingface.co/datasets/3a279/b601-rs-blended-train)
  + `-val` (180+20 eps, 15 fps, 1 camera `eye_front`) — synthetic/blended data in radians
  (`joint1..joint6` + `joint7_sim_slide`); schema differs from real B601 data.

## 2. Ready models found

| Model | Task / family | Inputs | Notes |
|---|---|---|---|
| [`adrfm/pick_place_b601_smolvla_v1`](https://huggingface.co/adrfm/pick_place_b601_smolvla_v1) | SmolVLA, B601-RS pick-place | 7-D state, 7-D action; cameras `front`/`wrist` (480×640) | Trained on `adrfm/pick_place_b601`, 20k steps, batch 8; Apache-2.0. Raw/URDF frame matching this repo's simulator. Best first checkpoint to test in this harness. |
| [`RoboCrafty/smolvla_rebot_merged_V2`](https://huggingface.co/RoboCrafty/smolvla_rebot_merged_V2) | SmolVLA, B601 multi-task sort | 3 cameras `camera1..3` (renamed from `front_wide`/`gripper`/`high_oblique`), 7-D action | Trained on `RoboCrafty/rebot_sort_merged_V2` (137 eps, 2 tasks), 20k steps batch 128, Apache-2.0. Public RS frame. Saved `config.json` retains base `observation.state` shape 6 while the processor stats are 7-D — verify processor compatibility before deploying. |
| [`niru-5/smolvla_rebot_sort_v1_2026-11-15_02-15-27`](https://huggingface.co/niru-5/smolvla_rebot_sort_v1_2026-11-15_02-15-27) | SmolVLA, B601 sort | 3 cameras `camera1..3`, 7-D action | Trained on `RoboCrafty/rebot_sort_v1`, 10k steps; public RS frame; same config caveat as above. |
| [`fbsh96/rebot_smolvla_flipbread_44eps_20260425_20000steps`](https://huggingface.co/fbsh96/rebot_smolvla_flipbread_44eps_20260425_20000steps) | SmolVLA, B601-DM flip-bread | 7-D state/action; cameras `wrist`/`front` | 44 episodes; DM variant, 20k steps; Apache-2.0. |
| [`namin72/smolvla-rebot-b601-green-eraser-brown-gray-100k`](https://huggingface.co/namin72/smolvla-rebot-b601-green-eraser-brown-gray-100k) | SmolVLA, B601 pick-erase | 7-D action, 3 camera slots | 100k steps; check exact state/camera config (saved config shows 6-D base state field). |
| [`Dust-Robotics/act-tealight_wicking_rebotb601-v2`](https://huggingface.co/Dust-Robotics/act-tealight_wicking_rebotb601-v2) | ACT (not SmolVLA) | 7-D state/action; `wrist`/`scene` | 30k steps, Apache-2.0; ACT policy. |
| [`yizhouzhao-nv/pi05_rebot_b601_rs_sugar`](https://huggingface.co/yizhouzhao-nv/pi05_rebot_b601_rs_sugar) | π0.5 (not SmolVLA) | 7-D state/action; RGB-D `scene`/`wrist` | Trained on `prateeks-iu/rebot_b601_rs_sugar`, 10k steps; larger model, not the SmolVLA stack used here. |

Also seen: bimanual B601 `kabilanKB/smolvla_rebot_bimanual_stationery` (14-D
state/action, Isaac Lab simulation), and ACT checkpoints such as
`adrfm/pick_place_b601_act_v1` and `Lakesenberg/act_rebot_mian_model`.

## 3. How to run the notebook

1. Open `notebooks/train_smolvla_rebot_b601.ipynb` in Google Colab with a GPU runtime
   (or a local Jupyter with CUDA/ROCm). Choose `PRESET` in cell 1:
   - `"robocrafty_multitask"` (default): merges **4 datasets**, fine-tunes
     `lerobot/smolvla_base` with 3 cameras renamed to `camera1..3`, batch 64, 20k steps.
   - `"adrfm_harness_raw"`: trains on `adrfm/pick_place_b601` in this repo's raw/URDF
     frame starting from the ready `adrfm/pick_place_b601_smolvla_v1` checkpoint,
     batch 8, 20k steps.
2. Run the install cell, log in to Hugging Face (optional W&B), and run the dataset
   validation/merge cell. The default preset downloads the four datasets and creates
   a local merged dataset under `/content/rebot_b601_training/datasets/...`.
3. Run the training cell. The final model is pushed to
   `https://huggingface.co/<your-username>/<model_name>`.
4. To continue training a checkpoint, set `BASE_MODEL` to your model id and run the
   training cell again with a new `model_name`/output directory.

## 4. Compatibility notes and limitations

- **Multiple datasets:** `lerobot-train` in LeRobot 0.7.1 rejects a list for
  `--dataset.repo_id`; the notebook merges compatible datasets first. All selected
  datasets must have identical `robot_type`, `fps` and feature schema; mixing camera
  keys or 25/30/60 fps datasets is not supported by `merge`.
- **Frame/units mismatch is the main data risk:** public RS-frame datasets (negative
  joints) vs raw/URDF positive-degree datasets vs radians datasets (`bowenszhu`,
  `3a279`) are not interchangeable. Training and deployment must use the same frame;
  the notebook's frame warning is repeated at the top of this document.
- **Ready models are community contributions** and have not been validated by us on
  physical hardware or in this repository's simulation yet (except that their configs
  and data metadata were inspected from the Hub). Check the saved preprocessor camera
  keys/state dimension before deploying.
- **Training compute:** 20k SmolVLA training steps is ~5 h on an A100 at batch 64
  per the official notebook; the community RoboCrafty recipe used batch 128. Use a
  smaller batch size on a smaller GPU and expect longer training.
- **Resource safety in this repo:** do not load SAM 3.1 and SmolVLA simultaneously on
  an 8 GB VRAM machine, and do not run training on the development notebook GPU.


## 5. Verified ready-checkpoint test in this repository (2026-12-19)

We downloaded `adrfm/pick_place_b601_smolvla_v1` into
`models/pick_place_b601_smolvla_v1` (1.2 GB), loaded it through
`scripts/vla_server.py` on the RX 6600M ROCm GPU (`device=cuda`,
load 32.4 s, state_dim=7, action_dim=7, cameras `observation.images.front` +
`observation.images.wrist`, 5.96 s first `/predict`, ~0.49 s warm 50x7 chunk),
and ran the same 100-step, 2-chunk pick-place task as the earlier SmolVLA clip
(`Pick up the red cube and place it in the green bin`, pick_place scene, HUD mode
SmolVLA, 100% robot-POV tool execution, independent post-attempt verification).

**Outcome: `partial_success` (task not achieved).** The policy executed 100
steps / 2 chunks, moved the arm smoothly to the green bin area (final joints
`[-26.3, 95.4, 77.1, -25.8, -8.3, -4.9, 55.2]` deg, final TCP
`[0.450, 0.190, 0.177]` m, gripper 20.4% open, max joint change 95.4 deg, TCP
travel 24.5 cm), and the wrist camera ended looking down into the green bin.
However the red cube was never grasped and remained at its initial position
`[0.27, -0.22, 0.1225]` m. This is consistent with the model being trained on a
different real B601-RS scene/task (50 episodes of place-disk-in-box); it shows
the B601 checkpoint produces plausible, smooth B601 joint-space motion (not
contorted SO-101 replay), but zero-shot transfer to this simulated cube/bin
scene/task does not solve the task.

Artifacts: `data/testing/attempts/smolvla_control_clip/attempt_06/attempt.mp4`
(38.0 s, 190 frames, 960x480) and copy
`docs/evidence/smolvla_trained_b601_attempt_06.mp4`; observer still
`docs/evidence/smolvla_trained_b601_attempt_06_observer.png`.

Server compatibility changes made while testing the checkpoint:
- load checkpoint config first and override saved `device` (this checkpoint
  recorded `cuda:1`) before `SmolVLAPolicy.from_pretrained`;
- parse both legacy prefixed stats (`so100.buffer.action.mean`) and newer
  per-feature stats (`observation.state.mean`) from the checkpoint preprocessor
  file, preferring the preprocessor file to avoid mixed pre/post shapes;
- positional camera fallback: exact camera-name matches are kept and unmatched
  supplied cameras fill remaining expected slots (maps `overhead` -> `front`
  while keeping `wrist` -> `wrist`).
