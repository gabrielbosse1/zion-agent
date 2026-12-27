# Simulation Roadmap & Skill Direction (25 Simulations)

This document outlines 25 simulation ideas to close the capability gaps observed in `Qwen3.5-0.8B` (`agent-varied2` evaluation), focusing on tool-call precision, multi-step recovery, and reusable/interchangeable rooms.

## 1. Where the Model Stands

### Skills we are good at
- **Tool-call syntax & schema**: `100%` valid tool calls (`69/69` in filmed eval).
- **Single-target reaching & pressing**: `reach_cube` (`2/2`), `bench_stop_button` (`2/2`), `table_button_press` (`1/2`). Calling `localize_object` followed by a single `move_to_pose` works reliably.

### Skills we need to train (where Qwen did worse)
- **Multi-step grasp & place (`pick_place` 0/1, `sorting` 0/1)**:
  - *Tool-call gap*: Sequencing `set_gripper(100)` → pre-grasp `move_to_pose` (+Z offset) → descend `move_to_pose` → `set_gripper(0)` → lift `move_to_pose` → transit → `set_gripper(100)`.
  - *Failure mode*: Hitting the 16-turn limit without completing the cycle, or closing the gripper before reaching the object.
- **Constrained / articulated manipulation (`bench_drawer` 0/2)**:
  - *Tool-call gap*: Aligning `approach_pitch_deg` / `approach_yaw_deg` with a handle, grasping, and commanding linear pull/push `move_to_pose` steps along the drawer axis.
- **Error recovery & re-localization**:
  - *Tool-call gap*: Re-calling `localize_object` after a missed grasp or bumped object instead of repeating stale coordinates.

---

## 2. Reusable & Interchangeable Rooms
The 25 proposals target four reusable room layouts. Room swaps are a design goal, not an implemented capability. Keep spawn regions and fixture mounts relative to the work surface. A swap must preserve robot and camera reach, visibility, and the physical goal; changing scenery alone does not count as a new skill.
- **`tabletop_room`**: Open flat table, overhead + wrist cameras.
- **`workbench_room`**: Industrial bench with backstop, side rails, and mounting holes.
- **`shelf_room`**: Multi-tier shelving unit for vertical reach and depth variation.
- **`kitchen_room`**: Countertop with sink/cabinet/drawer fixtures.

---

## First asset batch

| Part | Use next | Design |
| --- | --- | --- |
| Compact sorting bin | Two-bin sorting, then tray clearing | Beveled molded plastic with an open cavity. Five box colliders keep the floor and walls physical without filling the opening. |
| Square placement pad | Released placement and color sorting | Molded rubber with flush trim; keep the flat top clear for support. |
| Jaw-clearance spacer | Precision picking and card-edge pickup | Two chamfered aluminum tiers leave space under the part for the fingers. |
| Drawer pull | Drawer opening and placement | Green bridge pull with an open finger gap, mounted to a moving carriage. |

The authoring sources and serial exporter are in `scripts/assets/blender/`.
Export from one empty Blender session through the [Blender MCP setup](asset_library/blender_setup.md).
Keep editable `.blend` files and previews under `runtime/roadmap_blender/`. The two-bin
MuJoCo pilot and the registered `bin_sort_two_step` task use the exported bin mesh for appearance,
with separate contact geometry. `narrow_clearance_pick` uses the exported spacer on the same
workbench layout.
Reuse the existing colored blocks, wooden cylinder and small shipping carton before
building duplicates. See [known limitations](limitations.md) for what still needs replay.

Build the two-bin task before the longer room variants. Require both designated items in their
assigned bins in the same final state, fully below the rims and supported by their own floors,
not by the robot. Reject hover, wrong-bin placement, rim contact without floor support, and
one-item completion. Next build drawer opening alone, then open-and-place; the drawer must
stay open with the item resting on the moving floor. For recovery, use physical occlusion or
contact rather than teleporting the object. Keep camera grounding and robot motion in the
expert; the independent verifier alone reads simulation state.

## 3. Simulation Catalog (25 Tasks)

### A. Precision Pre-Grasp & Gripper Timing
1. **`pregrasp_align_pick`**
   - *Description*: Pick a small block next to a distractor without knocking the distractor.
   - *Goal & tool-call precision*: Pre-grasp `move_to_pose` (+Z offset), `approach_pitch_deg: 180`, `set_gripper(100)` before descend, `set_gripper(0)` at target.
   - *Objects*: Target cube, 1–2 distractor blocks. *Room*: `tabletop_room` / `workbench_room`.
2. **`narrow_clearance_pick`**
   - *Description*: Grasp a cylinder sitting between two tall walls/blocks with tight lateral clearance.
   - *Goal & tool-call precision*: Exact `approach_yaw_deg` so gripper fingers align with the gap, avoiding `ik_unreachable` or collisions.
   - *Objects*: Target cylinder, 2 boundary blocks. *Room*: `workbench_room` / `tabletop_room`.
3. **`tall_cylinder_side_grasp`**
   - *Description*: Grasp a tall bottle/cylinder from the side rather than top-down.
   - *Goal & tool-call precision*: Horizontal `approach_pitch_deg: 90` and `approach_yaw_deg` alignment + `set_gripper(0)` around the mid-section.
   - *Objects*: Tall cylinder/bottle. *Room*: `tabletop_room` / `kitchen_room`.
4. **`flat_card_edge_pick`**
   - *Description*: Pick a flat tile/card resting on a raised lip.
   - *Goal & tool-call precision*: Sub-centimeter Z-height in `move_to_pose` and `set_gripper(0)` without pushing the tile off the lip.
   - *Objects*: Flat tile, raised edge/coaster. *Room*: `tabletop_room`.
5. **`fragile_cup_grasp`**
   - *Description*: Grasp a light cup and place it on a coaster without tipping it.
   - *Goal & tool-call precision*: Centered `localize_object` target, smooth lift `move_to_pose`, and `set_gripper(100)` only after reaching coaster height.
   - *Objects*: Light cup, coaster. *Room*: `kitchen_room` / `tabletop_room`.

### B. Multi-Step Pick, Place & Sorting
6. **`bin_sort_two_step`**
   - *Description*: Sort a red cube and a blue cylinder into two matching bins.
   - *Goal & tool-call precision*: Distinct `localize_object` phrases, safe transit `move_to_pose` between bins, staying under turn limits.
   - *Objects*: Red cube, blue cylinder, 2 bins. *Room*: `tabletop_room` / `workbench_room`.
7. **`three_object_color_sort`**
   - *Description*: Sort 3 differently colored cubes into 3 zones.
   - *Goal & tool-call precision*: Long-horizon planning, consistent `set_gripper` open/close cycles without skipping steps.
   - *Objects*: 3 colored cubes, 3 target mats. *Room*: `tabletop_room`.
8. **`stack_two_cubes`**
   - *Description*: Pick cube A and stack it squarely on top of cube B.
   - *Goal & tool-call precision*: Computing place Z-height above cube B, `set_gripper(100)` release without knocking the stack.
   - *Objects*: 2 cubes. *Room*: `tabletop_room` / `workbench_room`.
9. **`pyramid_three_blocks`**
   - *Description*: Place two base blocks side-by-side and a third block centered on top.
   - *Goal & tool-call precision*: Multi-step spatial placement and `localize_object` on newly placed base blocks.
   - *Objects*: 3 blocks. *Room*: `tabletop_room`.
10. **`tray_clear_to_bin`**
    - *Description*: Clear 3–4 small items off a serving tray into a collection bin.
    - *Goal & tool-call precision*: Repeated `localize_object` → pick → place loops, handling varying object sizes.
    - *Objects*: Serving tray, 3–4 small props, collection bin. *Room*: `kitchen_room` / `tabletop_room`.

### C. Articulated & Constrained Manipulation
11. **`drawer_open_and_place`**
    - *Description*: Pull open a drawer, pick a cube, and place it inside the drawer.
    - *Goal & tool-call precision*: Handle `localize_object`, aligned grasp, linear pull `move_to_pose` along drawer axis, then pick-and-place.
    - *Objects*: Drawer unit, small cube. *Room*: `workbench_room` / `kitchen_room`.
12. **`drawer_close_after_pick`**
    - *Description*: Pick an item from an open drawer, place it on the table, then push the drawer closed.
    - *Goal & tool-call precision*: Chaining pick-and-place with a linear push `move_to_pose` (closed gripper or palm push).
    - *Objects*: Open drawer unit, small cube. *Room*: `workbench_room` / `kitchen_room`.
13. **`cabinet_door_swing`**
    - *Description*: Grasp a cabinet handle and swing the door open past 60 degrees.
    - *Goal & tool-call precision*: Arc-shaped `move_to_pose` waypoints following the hinge radius instead of a straight-line pull.
    - *Objects*: Hinged cabinet unit. *Room*: `kitchen_room` / `shelf_room`.
14. **`lever_pull_to_stop`**
    - *Description*: Pull a hinged lever from upright to its down-stop position.
    - *Goal & tool-call precision*: `approach_pitch_deg` alignment on the lever knob and controlled downward `move_to_pose`.
    - *Objects*: Lever assembly. *Room*: `workbench_room`.
15. **`rotary_dial_turn`**
    - *Description*: Grasp a rotary knob and rotate it 90 degrees using `wrist_roll`.
    - *Goal & tool-call precision*: Top-down grasp + `move_joints` on `wrist_roll` without losing grip.
    - *Objects*: Rotary dial fixture. *Room*: `workbench_room`.

### D. Fine Alignment, Insertion & Tool Use
16. **`peg_insert_tolerance`**
    - *Description*: Pick a peg and insert it vertically into a slotted base block.
    - *Goal & tool-call precision*: Vertical `approach_pitch_deg: 180`, fine XY alignment, `set_gripper(100)` only after insertion depth.
    - *Objects*: Peg, slotted base block. *Room*: `workbench_room` / `tabletop_room`.
17. **`ring_on_peg`**
    - *Description*: Pick a torus/ring and drop it over a vertical post.
    - *Goal & tool-call precision*: Offset grasp on the ring rim so the ring center aligns with the post during `move_to_pose`.
    - *Objects*: Ring/torus, vertical post. *Room*: `tabletop_room`.
18. **`usb_plug_align`**
    - *Description*: Pick a rectangular connector and align it into a matching socket.
    - *Goal & tool-call precision*: `approach_yaw_deg` / `wrist_roll` orientation matching + straight-in `move_to_pose`.
    - *Objects*: Rectangular plug, socket block. *Room*: `workbench_room`.
19. **`key_in_lock_turn`**
    - *Description*: Insert a flat key into a slot and rotate `wrist_roll` 90 degrees.
    - *Goal & tool-call precision*: Combining linear insertion `move_to_pose` with `move_joints` (`wrist_roll`).
    - *Objects*: Key prop, slotted lock cylinder. *Room*: `workbench_room` / `kitchen_room`.
20. **`cap_on_bottle`**
    - *Description*: Pick a bottle cap and place it centered on top of an upright bottle.
    - *Goal & tool-call precision*: High-precision `localize_object` on bottle neck + gentle `set_gripper(100)` release.
    - *Objects*: Bottle, bottle cap. *Room*: `kitchen_room` / `tabletop_room`.

### E. Error Recovery, Occlusion & Dynamic Re-localization
21. **`recovery_knocked_target`**
    - *Description*: Target cube is nudged/perturbed after the first approach, forcing a miss.
    - *Goal & tool-call precision*: Re-calling `localize_object` after a failed grasp instead of reusing stale coordinates.
    - *Objects*: Target cube, light occluder. *Room*: Any.
22. **`occluded_target_unblock`**
    - *Description*: A large box blocks the target cube; the arm must move the box aside first, then pick the cube.
    - *Goal & tool-call precision*: Two-stage planning: clear obstacle → re-call `localize_object` → pick target.
    - *Objects*: Large blocker box, target cube. *Room*: `tabletop_room` / `shelf_room`.
23. **`shelf_reach_and_extract`**
    - *Description*: Reach into a middle shelf, grasp an item, and pull it out horizontally before lifting.
    - *Goal & tool-call precision*: Horizontal `approach_pitch_deg: 90` + horizontal retract `move_to_pose` (avoiding shelf ceiling collision).
    - *Objects*: Target box/can. *Room*: `shelf_room`.
24. **`multi_step_switch_sequence`**
    - *Description*: Press 3 buttons in a specific order (e.g., red → green → blue).
    - *Goal & tool-call precision*: Sequential `localize_object` + `move_to_pose` without skipping or repeating a button.
    - *Objects*: 3 colored buttons. *Room*: `workbench_room` / `tabletop_room`.
25. **`cluttered_search_and_pick`**
    - *Description*: Find and pick one specific target among 5–6 random distractor objects.
    - *Goal & tool-call precision*: Accurate `localize_object` phrase grounding and collision-free pre-grasp `move_to_pose`.
    - *Objects*: 1 target object, 5–6 distractors. *Room*: Any.
