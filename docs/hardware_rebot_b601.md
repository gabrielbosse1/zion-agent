# ReBot Arm B601-RS — Hardware Investigation and Integration

Summary of verified upstream facts, how the harness maps them, and what remains untested.

## 1. Sources inspected

* Seeed `reBot-DevArm` repository (`Rebot_Arm_description/RS/` — URDF, MJCF, measured masses,
  meshes, camera frames; CERN-OHL-W-2.0) — vendored under `src/zion_agent/sim/assets/rebot_rs/`
  (see `README_ZION_AGENT.md` there for the single modification).
* Hugging Face LeRobot `main`: `src/lerobot/robots/rebot_b601_follower/`
  (`rebot_b601_follower.py`, `motor_family.py`, `config_rebot_b601_follower.py`).
* MotorBridge Python SDK (`motorbridge` 0.6.1, installed and inspected in the base venv):
  `Controller(channel=...)`, `add_robstride_motor`, `Motor.ensure_mode/send_mit/disable/...`,
  `Mode.MIT` etc.
* Seeed wiki pages for B601-RS (specifications, MIT control, LeRobot guide) and the
  independent CMU EDS page for the zero/ready poses and safety notes.

## 2. Verified robot facts

| Item | Value |
|---|---|
| DOF | 6 revolute joints + 1 gripper |
| Motors | RobStride RS06 ×3 (J1–J3), RobStride RS00 ×4 (J4–J6 + gripper) |
| Bus | CAN 1 Mbps, Motor IDs 1–7, feedback/host ID `0xFD`; Linux SocketCAN (`can0`), 120 Ω termination |
| Supply | DC 48 V (rated 2.5 kg payload, ~6.55–6.7 kg arm) |
| Reach | 754 mm with gripper (587.5 mm without); gripper ~166 mm long |
| Repeatability | ±0.1 mm |
| Joint ranges (vendor/URDF frame) | J1 ±150–160°, J2 0–220°, J3 0–220°, J4 ±90°, J5 ±90°, J6 ±180°, gripper (open) 0–340°/270° depending on source |
| Ready pose (vendor frame) | `[0, 45, 60, -15, 0, 0]` deg → TCP ≈ 344 mm forward, 441 mm up (matches our FK: 0.344, 0, 0.441 m) |
| Zero/home pose | folded, all zeros, gripper closed |
| Control modes | MIT impedance, POS_VEL (and CSP/PP on RobStride); LeRobot uses MIT with kp/kd below |
| Safety | **The arm falls when motors are disabled or power is lost; there is no brake.** Emergency handling on the vendor side is "smooth return to zero then disable" or immediate disable (arm drops). Keep clear of the workspace below the arm. |

LeRobot RS profile (from `motor_family.py`): `joint_directions = -1` for every joint (public
frame = −raw motor/URDF frame); MIT gains kp = {50, 150, 150, 50, 50, 50, 12}, kd =
{3, 10, 10, 5, 4, 4, 0.05}; RS soft limits in the public frame: pan ±145°, lift −170..0°,
elbow −200..0°, wrist_flex −90..80°, wrist_yaw ±90°, wrist_roll ±90°, gripper −270..0°.

## 3. Adapter mapping (`robots/rebot_b601.py`)

The harness canonical frame is the raw/URDF frame (same as the simulation), so:

```
motor position [rad] = radians(-canonical_deg)        canonical_deg = -degrees(motor pos [rad])
```

* Canonical soft limits = LeRobot public limits negated and re-ordered, then
  intersected with the real vendored URDF/MJCF mechanical envelope. Both the
  simulation and this adapter use the exact same effective dict from
  `robots/rebot_b601_config.py` (sim==real parity): pan ±145, lift 0..170,
  elbow 0..179.91, wrist_flex −80..89.95, wrist_yaw ±89.95, wrist_roll ±90,
  gripper 0..270 (raw deg, 0 = closed, 270 = open).
* Single config source: `robots/rebot_b601_config.py` mirrors LeRobot
  `rebot_b601_follower` (`motor_family="rs"`) fields exactly — joint order,
  `joint_directions=-1`, public/raw limits, MIT kp/kd, CAN IDs/models, control
  modes, torque limits, zero/home poses and default `MotorCalibration` fields
  (`id/drive_mode/homing_offset/range_min/range_max`). `get_info()` exposes the
  same `lerobot_config` and `calibration` records as the simulation adapter;
  `scripts/validate_robot_parity.py` and `tests/test_robot_parity.py` verify
  them. Other arms run through LeRobot: see [lerobot.md](lerobot.md).
* The first connection needs a zero-pose calibration: `python scripts/calibrate_robot.py <arm>`.
* `gripper_open_percent` 0..100 ↔ raw 0..270°.
* `connect()`: `Controller(port)` → `disable_all()` → for every joint
  `add_robstride_motor(id, 0xFD, "rs-06"|"rs-00")` + `ensure_mode(Mode.MIT)` →
  `enable_all()` → first feedback read must succeed or the connection fails cleanly.
* `command_joints()`: clip to limits, read start state, stream MIT position commands
  (`send_mit(motor_pos_rad, 0, kp, kd, 0)`) at `command_rate_hz` along a cosine blend over
  `duration_s` (auto duration from `max_velocity_deg_s`), hold at the goal until arm joints are
  within `position_tolerance_deg` or the timeout expires. Each tick polls feedback
  (`request_feedback` + `poll_feedback_once`). Stops on `stop_motion`, `emergency_stop`,
  timeout or feedback error (a feedback error latches the emergency stop).
* `set_gripper(percent)` sends the raw gripper target with the LeRobot MIT gains. The
  force-limited impedance gripper mode of LeRobot is intentionally not reproduced (kept simple;
  hardware validation pending).
* Thermal and fault protection: ≥ `fault_temperature_c` (95 °C MOS) or any non-zero motor
  fault code → latch e-stop and disable torque; ≥ 70 °C logs a warning.
* `emergency_stop()`: latch, `disable_all()` — **the arm falls** (documented in the tool
  description, UI banner and events). When `disable_all()` fails three times each motor is disabled alone;
  motors that stay on raise `estop_incomplete`. `release_emergency_stop()` re-enables torque and holds the
  pose the arm is in now.
* **End-effector (IK) control** — `robots/b601_kinematics.py` parses the body/joint chain
  (`base_link → … → link6 → gripper_end`, TCP = `gripper_end` frame, identical to the
  simulation's `tcp` site) directly from the vendored MJCF with NumPy only (no MuJoCo, no
  meshes; a few MiB). It provides forward kinematics, a numerical geometric Jacobian,
  damped-least-squares IK (`solve_ik` with the same multi-start seeds as the simulation, but
  clipped to the adapter's conservative soft limits), and straight-line path planning.
  Verified against MuJoCo FK/IK in `tests/test_kinematics.py` (FK agreement < 0.5 mm at random
  postures when compared at identical joint angles).
  * `get_state()` now reports a real `tcp_pose` computed from the measured joint angles.
  * `supports_cartesian = True`; `get_info()["cartesian_features"] = [solve_ik,
    move_cartesian, move_linear_cartesian]`.
  * `move_cartesian(pos, quat, …)`: solves IK from the present joints, rejects targets with
    > 1.5 cm residual (`ik_unreachable`, no motor commands), otherwise streams the joint
    target with the normal ramp.
  * `move_linear_cartesian(pos, quat, …)`: plans all IK waypoints along the straight line /
    slerped orientation first; if any waypoint fails nothing moves; otherwise each waypoint is
    streamed with `command_joints` (short per-segment ramps), honouring stop/e-stop/timeouts.
  * All end-effector tools (`solve_ik`, `move_to_pose`, `move_linear`, `move_relative`) and
    the grasp-angle convention (pitch 0=up, 90=horizontal, 135=45° below horizontal,
    180=down; yaw; roll) have the same schemas on the physical arm as in simulation. Moves of the tool
    point are refused there by default (`collision_model_unavailable`), because the arm has no collision
    model: see `safety.require_collision_model_for_cartesian`.
* `health_check()`: feedback latency, max MOS temperature, fault codes, e-stop state.
* `disconnect()`: best-effort hold then (per config) disable torque, clear errors, close.

**Status:** implemented; unit-tested against a fake controller that mirrors the MotorBridge
0.6.1 API (`tests/test_rebot_adapter.py`: motor IDs/models/gains, sign conversion, clipping,
reach logic, e-stop, over-temperature, motor fault, stop/cancel, health, disconnect, FK TCP
pose, `solve_ik` without motor commands, Cartesian move, linear Cartesian move, unreachable
targets). **Not tested on a physical arm or CAN adapter** — real tracking errors, joint zero
offsets and backlash are not represented by the fake motors.

Bring-up checklist for real hardware: bring up `can0` at 1 Mbps with termination, verify zero
pose and direction of every joint with small moves and the arm supported, check temperature
readings, verify the 70 % workspace guidance, test e-stop with the arm over a padded surface.

## 4. Cameras: Intel RealSense over USB 2.0 and 3.0

Investigation summary (RealSense D4xx family; the harness does not assume any fixed mode):

* RealSense depth cameras require USB 3.x for their full mode set. On a USB 2.0 link the
  device only *advertises* reduced modes (typically depth 640×480 or 480×270 at 15–30 fps,
  depth 848×480 at 6 fps, colour 640×480 at 30 fps or 424×240 at 15 fps). Requesting a
  1920×1080@30 stream over USB 2.0 fails.
* `RealSenseCameraSource.connect()` therefore asks the device for its
  `get_stream_profiles()` and `select_stream_profile()` picks the closest **advertised**
  profile (prefers resolution ≤ requested, then closest, then fps ≤ requested, then closest,
  then RGB8 over BGR8). Negotiated streams, USB type descriptor and a bandwidth note are
  reported in camera metadata and shown in `get_camera_list`.
* Depth is aligned to the colour picture, because the two lenses do not see the same part of the scene.
* A camera that was unplugged is opened again by the next capture.
* Depth is converted to `float32` metres immediately (`Z16 × depth_scale`); colour is copied
  to owned RGB `uint8`; frames go into a bounded `FrameBuffer` (default 2, oldest dropped,
  drop counter exposed). Intrinsics come from the active profile.
* Discovery (`discover_realsense`) enumerates devices without a pipeline; failures return an
  empty list plus a reason and never raise. `CameraManager.discover_realsense(add=True)` is
  triggered from the Settings screen.
* **Status:** exercised with a fake `pyrealsense2` module (USB 2.0 profile negotiation,
  discovery, RGB-D capture, depth scaling, buffer drop accounting, missing device) and with the software
  device of the real library (alignment, depth unit, reconnecting); **not
  tested with a physical camera.** Prefer USB 3.0 ports/cables. Webcams and network cameras have their
  own reader; see [ui.md](ui.md#cameras).
