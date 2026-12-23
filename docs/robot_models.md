# Robot models and inverse kinematics

Every arm uses the same solver, `robots/kinematics.py`. It needs only the chain of joints between the
base and the tool, read from a URDF by `robots/urdf.py`. The simulation keeps its own MuJoCo solver.

## Where the models come from

`robots/urdf_catalog.py` lists each LeRobot robot type with a pinned file and its SHA-256. The file is
downloaded once and cached. Meshes are not needed.

| Robot type | Source | Joints match LeRobot |
|---|---|---|
| `so100_follower`, `so101_follower` | `lerobot/robot-urdfs` | Documented by LeRobot |
| `openarm_follower` (left, right) | `lerobot/robot-urdfs` | Same names, directions and limits |
| `yam_follower` | `lerobot/robot-urdfs` | Same names, directions and limits |
| `metal_follower` | `lerobot/robot-urdfs` | To confirm: the model has no gripper frame |
| `omx_follower` | ROBOTIS `open_manipulator` | To confirm |
| `koch_follower` | ManiSkill | To confirm |
| reBot B601 | in this repository | Verified against the MJCF |

The two-arm versions (`bi_*`) use the same models, once per side. HopeJR publishes no arm model.

"To confirm" means that the geometry is right but no source says how its zeros and signs relate to a
LeRobot calibration. `ArmModel.confirmed` is false for these. An adapter must not allow Cartesian motion
on the real arm until a person has compared the model with it.

## Arms with five joints

A SO-101 cannot choose the direction it leans in: turning its base to reach a point fixes it. For arms
with fewer than six joints the solver meets position, approach pitch and roll, and reports the yaw it
ended up with as `yaw_offset_deg`.

## Adding a robot

Add an `ArmModel`: the pinned source, the tip link, one `JointMap` per joint (name, sign, zero) and the
rotation that puts the approach axis on +X and the jaws on Y. Then run

```bash
ZION_TEST_DOWNLOADS=1 python -m pytest -q tests/test_urdf_kinematics.py
```
