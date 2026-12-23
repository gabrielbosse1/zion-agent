# LeRobot robots and cameras

Any arm that LeRobot can drive can be used here, alone or together with others. LeRobot needs package
versions that this application cannot use, so it runs in its own environment and process.

## Set up

```bash
uv venv --python 3.12 .venv-lerobot
uv pip install --no-config --python .venv-lerobot "lerobot[feetech]==0.7.1"
```

Choose the extra for your motors: `feetech` (SO-100, SO-101), `dynamixel` (Koch, OMX), `damiao`
(OpenArm) or `yam`. Metal is not in the 0.7.1 package yet and needs LeRobot from its repository. For another location, set `lerobot.python`. The process starts with the first LeRobot robot
and stops five minutes after the last one, so it takes no memory when unused.

Add each arm on the **Robots** screen, or in the configuration:

```yaml
hardware:
  usb_robots:
    - {arm_id: left, kind: lerobot/so101_follower, port: /dev/ttyACM0, device_id: usb-1a86_..._A}
    - {arm_id: right, kind: lerobot/so101_follower, port: /dev/ttyACM1, device_id: usb-1a86_..._B}
```

`device_id` is the name under `/dev/serial/by-id`. With it, an arm is found again when the port numbers
change. `options` holds LeRobot's own settings for that robot, such as `side: left` for an OpenArm.

## Calibration

Every physical robot must be calibrated before its first connection. Until then connecting returns
`calibration_required` and no motor gets torque. When several robots are connected together, all are
checked before any is powered.

The **Robots** screen leads through it. In a terminal:

```bash
python scripts/calibrate_robot.py --list
python scripts/calibrate_robot.py left
```

**Hold the arm. Calibration turns its motors off and it falls.** A new calibration replaces the saved one
only when it is complete. The previous file is kept as `<arm>.json.previous`.

- LeRobot arms use LeRobot's own procedure. If the motors hold another calibration than the saved one,
  connecting returns `calibration_mismatch`: check which arm is plugged in, then calibrate it or write the
  saved values back with `--restore`.
- Metal has no procedure in LeRobot. The first run only records that.
- The reBot B601 driven directly over CAN is read in its zero pose, and the angles become its offsets.

Calibration is not a tool, so a language model cannot start it.

## Cameras

Webcams, capture cards, RTSP and HTTP cameras and RealSense do not need LeRobot: see [ui.md](ui.md#cameras).
LeRobot adds its network cameras (`zmq`), `intelrealsense`, installed plugins and its own reader for webcams
(`opencv`). Add one on the **Cameras** screen, or in the configuration:

```yaml
source_setup:
  usb_cameras:
    - {name: bench, camera_id: bench, type: zmq, robot_id: left, options: {server_address: 192.0.2.10}}
```

- A camera opens on its first capture and closes 30 seconds after the last (`cameras.idle_close_s`), so
  many can be configured without filling the USB bus.
- Pictures are scaled down inside the LeRobot process. They are never enlarged or stretched.
- Set `width`, `height` and `fps` only to modes the device offers: LeRobot refuses others.
- `intelrealsense` reads depth when `depth` is on, lined up with its colour picture, and reports its lens. Turned
  pictures need their `width` and `height` as they look after turning.
- The other cameras report no lens. Set [the place of the camera](ui.md#the-place-of-a-camera) to get positions.

## Robots on the network

`lekiwi_client` reaches a LeKiwi that runs LeRobot's host. It has an address instead of a port:

```yaml
hardware:
  usb_robots:
    - {arm_id: cart, kind: lerobot/lekiwi_client, port: "", options: {remote_ip: 192.0.2.20}}
```

The cameras of a LeKiwi are not opened with the robot. Add them as cameras.

## Motion and limits

- Speed is limited by `hardware.lerobot_max_velocity_deg_s` and the robot's own `safety` values. A
  command can ask for less, never for more.
- A joint range is the narrowest of LeRobot's, the model's and `limits_deg`.
- Cartesian motion needs a model: see [robot_models.md](robot_models.md). `urdf_path` and `urdf_tip` select
  your own file. A model that no source documents needs `model_confirmed: true`, after you compared it.
- Emergency stop reaches every robot at the same time, whichever one was selected. It refuses further
  targets and removes torque. **The arm falls.** When a robot does not confirm that its motors are off, the
  stop fails with `estop_incomplete` and names it: cut its power.
- Releasing reconnects. A model can release only a stop that it made itself, never one by a person or a
  motor fault.

## Robots that report no position

Some motors take commands and answer nothing. The application compares what the LeRobot driver sends with
what it reads, joint by joint, so nothing has to be configured except where the arm starts:

1. Enter the start pose under **Robots, Advanced** (`start_pose_deg`), such as `shoulder_pan 0, elbow_flex 90`.
2. Put the arm in that pose, then connect. Do this every time: the first command moves it from there.

All tools work. `get_robot_capabilities` says `position_feedback: none` (or `partial`) and lists
`unmeasured_joints`, motion results carry `arrival_measured: false`, `grasp_object` closes to the expected
width, and `verify_grasp` confirms only what a camera or a force sensor shows. After an emergency stop the
arm may lie anywhere, so releasing is refused until a person puts it back and connects it again.

## How it works

`lerobot_bridge/client.py` starts `lerobot_bridge/worker/zion_worker.py` with LeRobot's Python. They talk
over a local connection with a random key, in JSON and raw arrays, so neither can run code in the other.
`robots/lerobot_adapter.py` sends small steps, so a stop takes effect within one step.

LeRobot's `connect()` enables torque even when calibration was skipped. The worker therefore checks the
calibration first, and ends the calibration before `connect()` can go on to enable torque.
