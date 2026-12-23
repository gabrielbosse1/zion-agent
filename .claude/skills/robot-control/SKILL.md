---
name: robot-control
description: Kinematics, motion, grasping and contact for the robot arms in this repository. Use when changing IK, control tools, grippers, robot adapters or safety limits, or when a motion is refused or misses its target.
---

# Robot control

Code: `sim/kinematics.py` (MuJoCo IK), `robots/b601_kinematics.py` (the same chain in NumPy for
hardware), `tools/control.py`, `tools/manipulation.py`, `tools/recovery.py`.

## Rules

- Solve first, move after. If any waypoint fails, nothing moves and the error is `ik_unreachable`.
- An answer that reaches the position but not the orientation is a failure.
- Degrees at the tool boundary, radians inside MuJoCo. Convert start and goal at the same place.
- Use `mathutil.approach_quat` for orientation. Pitch 180 (straight down) is mostly out of reach;
  offer 135 and 150.
- Clamp speed and acceleration to `config.safety`, and lengthen a move that is too fast.
- Simulation limits come from the hardware profile. `scripts/validate_robot_parity.py` checks it.
- Call `mj_kinematics` and `mj_comPos` before reading a pose after a step, or it is one step old.
- Wrist damping must stay small (about `2*sqrt(kp*I)`), or the arm oscillates.

## Contact

Approach to a hover point, move the last centimetres with `servo_contact_move` or `move_linear`,
and stop at a force. Leave margin: controllers overshoot, so target at most 80 percent of the
limit. Once there is contact, use the force skills in `robots/contact_skills.py` (`plug_in`, `press_part`,
`turn_part`, ...) instead of many small moves. The squeeze on a held object is not contact: read
`get_hand_force`, not the grip force. `grasp_object` never confirms a grasp; `verify_grasp` lifts, looks and measures.
Report where a force came from (`force_source`).

## When a move is refused

1. Read the error code and details. They name the joint, body or distance.
2. `solve_ik` at the target with other pitch and yaw values.
3. Check whether the target is right: measure it again with `localize_object`.
4. Add a waypoint above obstacles. Do not disable the collision check.

## Test

`tests/test_kinematics.py`, `test_contact_skills.py`, `test_end_effector.py`, `test_safety_gates.py`, `test_robot_parity.py`.
Changing control code makes trajectories "needs replay", so expect every simulation job to run.
