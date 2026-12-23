# Learned policies

A learned policy looks at the cameras and joints and moves the robot by itself. Every LeRobot policy type
can be used: ACT, diffusion, SmolVLA, pi0, GR00T and the others that your LeRobot offers. The language model
starts one with `wam_act`, and a person does it on the **Policies** screen, which also searches the Hub and edits the list below.

While policies are off, the language model does not know that they exist: the tools are missing from its list,
its prompt and its scripts.

## Set up

Install LeRobot as described in [lerobot.md](lerobot.md), with the extra of your policy, such as
`lerobot[smolvla]` or `lerobot[diffusion]`. Then list the policies:

```yaml
vla:
  backend: lerobot
  policy: pick
  policies:
    - name: pick
      path: your-name/act_pick_cube      # on the Hub, or a folder
      revision: 0123abc                  # the commit to use; empty takes the newest
      description: Picks up a small cube in front of the left arm.
      arm: left
    - name: fold
      path: outputs/fold_towel
      description: Folds a towel with both arms.
      cameras: {top: overhead}
```

The language model chooses by `description`, so say what the policy does and where. One policy is loaded at
a time. It loads on first use, which can include a download.

## Joints, cameras and units

- **Joints** are matched by the names in the policy's training data. Two-arm names such as
  `left_elbow_flex.pos` go to the arm called `left`. If names are missing or different, list them in
  `joints`, in the policy's order: `[left.shoulder_pan, -left.elbow_flex]`. A minus reverses a joint.
- **Cameras** are matched by `cameras`, then by name, then in order. The execution's warnings say when a
  camera was only taken in order.
- **Units** must be those of the training data: `robot` (degrees), `gripper_percent` (degrees, gripper 0 to
  100) or `normalized` (LeRobot's -100 to 100). The wrong unit moves the robot to wrong places.

A policy whose actions are not joints, such as end-effector positions, is refused.

## Who gives the raw movements

- The language model never writes motor commands. It calls tools, and `solve_ik`, `move_to_joints`,
  `move_to_pose`, `set_gripper` and the skills turn a call into joint targets for the arm.
- A learned policy gives joint positions many times per second. They go to the arm with `stream_joints`.
- Both ways end at the same robot adapter: the simulation, the reBot's own or a LeRobot arm.
  `tests/test_raw_movement.py` sends the same commands to all three, with stand-ins for the real motors.
- On a physical arm, tools that move to a position in space are refused until a person switches off
  `safety.require_collision_model_for_cartesian`, because the arm does not know what it could hit.
  Joint moves work without it.

## Safety

- Every action goes through the robot's joint and speed limits. A step that is too fast is shortened. The
  simulation allows 60°/s, and a real arm what its settings say.
- `stop_motion`, `stop_wam` and the emergency stop end the execution.
- Finished means that the steps are used up. It never means that the task was done.
- Start with a low `max_steps` and a person watching.

## Memory

The policy has its own process, apart from the robots, so running out of memory cannot cut a robot's
connection. A policy that probably does not fit is refused. Run it on another computer instead:

```bash
ZION_AGENT_VLA_TOKEN=... scripts/vla_server.sh --host 0.0.0.0
```

Here, set `vla.backend: remote`, `vla.remote_url`, and the same token in the environment. The connection is
not encrypted, so use an SSH tunnel outside a trusted network.

`vla.chunk_size` limits how many actions run before the policy looks again. `vla.control_fps` changes the
speed; at 0 it is the rate of the training data.
