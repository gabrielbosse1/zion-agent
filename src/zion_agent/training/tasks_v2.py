"""Clean task specifications for the v2 shortest-valid-path dataset.

Each entry describes an *observable* objective plus a visual/geometric selection
hint (colour / relative size / shape / side).  No target coordinates, object
poses, body identifiers or simulator values are used by the model-facing policy;
``target_body`` is read ONLY by the independent post-attempt verifier.

``selector`` fields (all observable attributes measured from the returned
camera image + metric depth grid):

* ``color``: colour family description from the task (red/green/blue/yellow/
  white/grey/dark/orange/cyan/brown) or ``None`` for any.
* ``color_min``: minimum colour-match score.
* ``max_extent`` / ``min_extent``: horizontal extent (metres) bounds.
* ``min_cells`` / ``max_cells``: foreground cell count bounds.
* ``rank``: disambiguation among matching components (``largest``/``smallest``
  / ``elongated``/``compact``/``leftmost``/``rightmost``/``highest``).
* ``cameras``: deterministic camera preference order tried per attempt.
* ``target_prompt``: phrase that SAM 3.1 finds on the target. Phrases are measured with
  ``scripts/trajectories.py phrases``, not guessed: the obvious name often finds nothing.
* ``ends_at_start``: the correct final state equals the start (press and release), so undoing it
  cannot be used as a negative test.
* ``phrase_cameras``: the cameras on which that phrase works, when not all of them do.
* ``variant_of``: the task whose policy, verifier and wording this one uses in another layout.
* ``starts_in_place``: the target sits in another part, such as a plug in its port, so the start
  position cannot be varied without solving or breaking the task.
* ``hands_off``: the target must not be touched, so touching it is not progress.
* ``held_out``: only for evaluation. No trajectory of this task may be recorded or trained on.
* ``pitch_candidates`` / ``yaw_candidates``: deterministic orientation strategy
  candidates; each attempt uses one candidate and checks it with IK/collision.
"""

from __future__ import annotations

from ..sim.bench_layouts import HELD_OUT_LAYOUTS, LAYOUTS

TASKS_V2: dict[str, dict] = {
    "pick_place": {
        "objective": (
            "Inspect the robot and workspace from the available cameras, locate the red cube, "
            "plan a collision-free grasp with a measured orientation, close with bounded force "
            "feedback, lift the cube slightly, and verify the lift from fresh images and telemetry."
        ),
        "action": "grasp_lift",
        "arm": "main",
        "target_body": "red_cube",
        "target_prompt": "red cube",
        "cameras": ["overhead", "wrist"],
        "phrase_cameras": ["overhead"],
        "selector": {"color": "red", "color_min": 0.25, "max_extent": 0.15, "min_cells": 2},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [0, 90, -90],
        "force_n": 1.5,
        "scene_seed": 1001,
    },
    "sorting": {
        "objective": (
            "Inspect the robot and workspace, locate the red cube among the sorting objects, "
            "grasp it with bounded force feedback, lift it slightly, and verify the lift from "
            "fresh camera images and force telemetry."
        ),
        "action": "grasp_lift",
        "arm": "main",
        "target_body": "red_cube",
        "target_prompt": "red cube",
        "cameras": ["overhead", "wrist"],
        "phrase_cameras": ["overhead"],
        "selector": {"color": "red", "color_min": 0.25, "max_extent": 0.15, "min_cells": 2},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [0, 90, -90],
        "force_n": 1.5,
        "scene_seed": 1002,
    },
    "bin_sort_two_step": {
        "objective": "Put the red cube in the red bin and the blue cylinder in the blue bin. Release both objects.",
        "action": "grasp_lift",
        "arm": "main",
        "target_body": "scene_object_03",
        "verification_bodies": ["scene_object_03", "scene_object_04"],
        "target_prompt": "red cube",
        "cameras": ["overhead", "wrist"],
        "selector": {"color": "red", "color_min": 0.25, "max_extent": 0.08, "min_cells": 2},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [0, 90, -90],
        "force_n": 1.5,
        "scene_seed": 1041,
    },
    "narrow_clearance_pick": {
        "objective": "Pick up the orange cylinder between the two blocks and hold it completely above them.",
        "action": "grasp_lift",
        "arm": "main",
        "target_body": "scene_object_04",
        "target_prompt": "orange cylinder",
        "cameras": ["overhead", "wrist"],
        "selector": {"color": "orange", "color_min": 0.25, "max_extent": 0.08, "min_cells": 2},
        "pitch_candidates": [160],
        "yaw_candidates": [0],
        "force_n": 2.0,
        "clearance_approach_pitch_deg": 160.0,
        "start_center_tolerance_m": 0.008,
        "start_support_tolerance_m": 0.003,
        "min_flank_clearance_m": 0.003,
        "min_pad_load_n": 0.08,
        "max_approach_gap_m": 0.048,
        "max_hold_speed_m_s": 0.025,
        "max_hold_spin_rad_s": 0.35,
        "scene_seed": 1042,
    },
    "connector": {
        "objective": (
            "Inspect the workspace from the robot cameras, locate the blue Ethernet plug housing "
            "(not the cable loop), align with its measured axis, grasp within force limits, lift "
            "it slightly, and verify the lift from fresh images and telemetry."
        ),
        "action": "grasp_lift",
        "arm": "main",
        "target_body": "ethernet_plug",
        "target_prompt": "blue connector",
        "cameras": ["overhead", "wrist"],
        "selector": {"color": "blue", "color_min": 0.12, "max_extent": 0.15, "min_cells": 2, "rank": "largest"},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [0, 90, -90],
        "force_n": 1.5,
        "scene_seed": 1003,
    },
    "upgrade_pc_cpu": {
        "objective": (
            "Inspect the bench, locate the small bright square processor on the motherboard, "
            "plan a clear grasp with bounded force, lift it slightly, and verify the lift from "
            "fresh images and telemetry."
        ),
        "action": "grasp_lift",
        "arm": "main",
        "target_body": "scene_object_01",
        "target_prompt": "square metal chip",
        "phrase_cameras": ["cam_overhead", "cam_corner_close"],
        "cameras": ["cam_overhead", "cam_corner_close", "cam_robot_pov"],
        "selector": {"color": "grey", "color_min": 0.22, "max_extent": 0.12, "min_cells": 2, "rank": "compact"},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [90, 0, -90, 180],
        "force_n": 1.2,
        "scene_seed": 1004,
    },
    "upgrade_eu_plug": {
        "objective": (
            "Inspect the bench, locate the white EU power plug housing, plan a clear grasp "
            "with bounded force, lift it slightly, and verify the lift from fresh images and telemetry."
        ),
        "action": "grasp_lift",
        "arm": "main",
        "target_body": "scene_object_01",
        "target_prompt": "white object",
        "cameras": ["cam_corner_close", "cam_robot_pov", "cam_overhead"],
        "selector": {"color": "white", "color_min": 0.30, "max_extent": 0.22, "min_cells": 3, "rank": "largest"},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [90, 0, -90, 180],
        "force_n": 1.2,
        "scene_seed": 1005,
    },
    "upgrade_net_patch": {
        "objective": (
            "Inspect the network bench, locate the dark rectangular network switch, plan a "
            "collision-free hover approach with explicit clearance and safety checks, and verify "
            "the safe hover pose from fresh images and telemetry."
        ),
        "action": "safe_approach",
        "arm": "main",
        "target_body": "scene_object_04",
        "target_prompt": "black box",
        "cameras": ["cam_robot_pov", "cam_overhead", "cam_oblique"],
        "phrase_cameras": ["cam_oblique"],
        "selector": {"color": "dark", "color_min": 0.25, "max_extent": 0.40, "min_cells": 8, "rank": "largest"},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [90, 0, -90, 180],
        "clearance_m": 0.09,
        "scene_seed": 1006,
    },
    "upgrade_mech_valve": {
        "objective": (
            "Inspect the mechanical bench, locate the ball valve with lever handle, plan a "
            "collision-free hover approach with clearance and safety checks, and verify the safe "
            "hover pose from fresh images and telemetry."
        ),
        "action": "safe_approach",
        "arm": "main",
        "target_body": "scene_object_01",
        "target_prompt": "gold cylinder",
        "phrase_cameras": ["cam_overhead", "cam_corner_close"],
        "cameras": ["cam_robot_pov", "cam_corner_close", "cam_overhead"],
        "selector": {"color": "dark", "color_min": 0.15, "max_extent": 0.18, "min_cells": 5, "rank": "compact"},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [90, 45, 0, -90, 180],
        "clearance_m": 0.09,
        "scene_seed": 1007,
    },
    "upgrade_hh_pour": {
        "ends_at_start": True,
        "objective": (
            "Inspect the kitchen worktop, locate the tall blue bottle, plan a guarded contact "
            "press on its upper surface with bounded force, and verify contact from fresh images "
            "and force telemetry."
        ),
        "action": "contact_press",
        "arm": "main",
        "target_body": "scene_object_01",
        "target_prompt": "blue bottle",
        "cameras": ["cam_robot_pov", "cam_corner_close", "cam_oblique"],
        "selector": {"color": "blue", "color_min": 0.15, "max_extent": 0.18, "min_cells": 5, "rank": "highest"},
        "pitch_candidates": [120, 135, 150],
        "yaw_candidates": [45, 0, 90, -90],
        "force_n": 2.0,
        "max_press_distance_m": 0.07,
        "scene_seed": 1008,
    },
    "pcb_snap_case": {
        "objective": (
            "Inspect the electronics bench, locate the white snap-fit enclosure lid, plan a "
            "guarded contact press on its upper surface within force limits, and verify contact "
            "from fresh images and force telemetry."
        ),
        "action": "contact_press",
        "arm": "main",
        "target_body": "scene_object_02",
        "target_prompt": "white box",
        "cameras": ["cam_overhead", "cam_corner_close", "cam_robot_pov"],
        "selector": {"color": "white", "color_min": 0.40, "max_extent": 0.20, "min_cells": 5, "rank": "largest"},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [90, 45, 0, -90],
        "force_n": 2.0,
        "max_press_distance_m": 0.095,
        "scene_seed": 1009,
    },
    "usb_charger_insert": {
        "objective": (
            "Inspect the bench, locate the dark USB cable, plan a guarded contact press on its "
            "visible upper housing with bounded force, and verify contact from fresh images and telemetry."
        ),
        "action": "contact_press",
        "arm": "main",
        "target_body": "scene_object_01",
        "target_prompt": "cable",
        "phrase_cameras": ["cam_corner_close"],
        "cameras": ["wrist", "cam_overhead", "cam_corner_close"],
        "selector": {
            "color": "dark",
            "color_min": 0.20,
            "max_extent": 0.15,
            "min_cells": 2,
            "max_cells": 100,
            "rank": "largest",
        },
        "pitch_candidates": [150, 135, 120],
        "yaw_candidates": [90, 0, -90],
        "force_n": 2.0,
        "max_press_distance_m": 0.075,
        "scene_seed": 1010,
    },
    "outlet_plug": {
        "objective": (
            "Inspect the bench, locate the dark US power plug, plan a guarded contact press with "
            "bounded force, and verify contact from fresh images and force telemetry."
        ),
        "action": "contact_press",
        "arm": "main",
        "target_body": "scene_object_01",
        "target_prompt": "black plug",
        "cameras": ["cam_robot_pov", "cam_overhead", "cam_oblique"],
        "phrase_cameras": ["cam_robot_pov", "cam_overhead"],
        "selector": {"color": "dark", "color_min": 0.35, "max_extent": 0.20, "min_cells": 3, "rank": "largest"},
        "pitch_candidates": [150, 135, 120],
        "yaw_candidates": [90, 0, -90],
        "force_n": 2.0,
        "max_press_distance_m": 0.07,
        "scene_seed": 1011,
    },
    "audio_35mm_insert": {
        "objective": (
            "Inspect the bench, locate the slim headphone plug, plan a collision-free hover "
            "approach with clearance and safety checks, and verify the safe hover pose from "
            "fresh images and telemetry."
        ),
        "action": "safe_approach",
        "arm": "main",
        "target_body": "scene_object_01",
        "target_prompt": "black connector",
        "phrase_cameras": ["wrist"],
        "cameras": ["wrist", "cam_robot_pov", "cam_corner_close", "cam_overhead"],
        "selector": {
            "color": "dark",
            "color_min": 0.20,
            "max_extent": 0.10,
            "min_cells": 2,
            "max_cells": 100,
            "rank": "largest",
        },
        "pitch_candidates": [135, 120, 105, 150, 162],
        "yaw_candidates": [90, 180, 0, -90, 45],
        "clearance_m": 0.08,
        "scene_seed": 1012,
    },
    "nvme_awkward_insert": {
        "objective": (
            "Inspect the bench, locate the grey NVMe enclosure, plan a guarded contact press "
            "on its upper surface with bounded force, and verify contact from fresh images and telemetry."
        ),
        "action": "contact_press",
        "arm": "main",
        "target_body": "scene_object_01",
        "target_prompt": "grey box",
        "cameras": ["cam_overhead", "cam_robot_pov", "cam_corner_close"],
        "phrase_cameras": ["cam_overhead"],
        "selector": {"color": "grey", "color_min": 0.25, "max_extent": 0.16, "min_cells": 2, "rank": "largest"},
        "pitch_candidates": [150, 135, 120],
        "yaw_candidates": [90, 0, -90],
        "force_n": 2.0,
        "max_press_distance_m": 0.07,
        "scene_seed": 1013,
    },
    "flat_phone_grasp": {
        "objective": (
            "Inspect the bench, locate the flat dark smartphone lying on the table, plan a gentle "
            "edge grasp aligned with its measured long axis within the fragility limit, lift it "
            "clear of the table, hold it stably, and verify the lift and held pose from fresh "
            "images and force telemetry."
        ),
        "action": "grasp_lift",
        "arm": "main",
        "target_body": "scene_object_01",
        "target_prompt": "flat smartphone",
        "cameras": ["cam_overhead", "cam_robot_pov", "cam_oblique"],
        "selector": {"color": "dark", "color_min": 0.30, "max_extent": 0.20, "min_cells": 8, "rank": "largest"},
        "pitch_candidates": [120, 135, 150],
        "yaw_candidates": [0, 90, -90],
        "orient_grasp_pca": True,
        "force_n": 2.5,
        "lift_dz": 0.032,
        "min_lift_m": 0.02,
        "scene_seed": 1014,
    },
    "cup_stack": {
        "objective": (
            "Inspect the bench, locate the blue cup, plan a gentle guarded contact press on its "
            "rim/top with bounded force, and verify contact from fresh images and force telemetry."
        ),
        "action": "contact_press",
        "arm": "main",
        "target_body": "scene_object_01",
        "target_prompt": "blue cup",
        "cameras": ["cam_corner_close", "cam_overhead", "cam_robot_pov"],
        "phrase_cameras": ["cam_robot_pov", "cam_corner_close"],
        "selector": {"color": "blue", "color_min": 0.18, "max_extent": 0.14, "min_cells": 4, "rank": "largest"},
        "pitch_candidates": [135, 120, 150],
        "yaw_candidates": [45, 90, 0, -90],
        "force_n": 2.0,
        "max_press_distance_m": 0.07,
        "scene_seed": 1015,
    },
    "table_button_press": {
        "ends_at_start": True,
        "objective": (
            "Inspect the bench, locate the raised button with the green cap, approach clear of the "
            "guarded collar, press the cap through its full plunger travel within force limits, "
            "withdraw so the cap releases, and verify the press and release from fresh images and "
            "force telemetry."
        ),
        "action": "contact_press",
        "arm": "main",
        "target_body": "fixture_01_button_cap",
        "target_prompt": "green button",
        "cameras": ["cam_overhead", "cam_robot_pov", "cam_oblique"],
        "phrase_cameras": ["cam_overhead", "cam_oblique"],
        "selector": {"color": "green", "color_min": 0.05, "max_extent": 0.09, "min_cells": 3, "rank": "largest"},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [180, 90, 0, -90],
        "force_n": 2.5,
        "max_press_distance_m": 0.082,
        "fixture_cap": "fixture_01_button_cap",
        "min_cap_travel_m": 0.0045,
        "scene_seed": 1016,
    },
    "din_terminal_screw": {
        "objective": (
            "Inspect the bench, locate the green DIN terminal block, plan a guarded contact press "
            "on the terminal top with bounded force, and verify contact from fresh images and telemetry."
        ),
        "action": "contact_press",
        "arm": "main",
        "target_body": "scene_object_01",
        "target_prompt": "green terminal block",
        "cameras": ["cam_overhead", "cam_robot_pov", "cam_corner_close"],
        "selector": {"color": "green", "color_min": 0.08, "max_extent": 0.10, "min_cells": 2, "rank": "largest"},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [45, 90, 0, -90],
        "force_n": 2.0,
        "max_press_distance_m": 0.095,
        "scene_seed": 1017,
    },
    "dual_hub_usb": {
        "objective": (
            "Inspect both arms and the workspace, then with the left arm locate the compact grey "
            "USB hub, plan a guarded contact press on it with bounded force, and verify contact "
            "from fresh images and telemetry."
        ),
        "action": "contact_press",
        "arm": "left",
        "target_body": "scene_object_01",
        "target_prompt": "rectangular device",
        "cameras": ["cam_overhead", "cam_robot_pov_left", "cam_oblique"],
        "selector": {"color": "grey", "color_min": 0.22, "max_extent": 0.14, "min_cells": 3, "rank": "largest"},
        "pitch_candidates": [150, 135, 120],
        "yaw_candidates": [90, 0, -90],
        "force_n": 2.0,
        "max_press_distance_m": 0.095,
        "scene_seed": 1018,
    },
    "dual_hub_flash": {
        "objective": (
            "Inspect both arms and the workspace, then with the left arm locate the compact grey "
            "USB hub, plan a guarded contact press on it with bounded force, and verify contact "
            "from fresh images and telemetry."
        ),
        "action": "contact_press",
        "arm": "left",
        "target_body": "scene_object_01",
        "target_prompt": "rectangular device",
        "cameras": ["cam_oblique", "cam_overhead", "cam_corner_close"],
        "phrase_cameras": ["cam_overhead", "cam_corner_close"],
        "selector": {"color": "grey", "color_min": 0.22, "max_extent": 0.14, "min_cells": 3, "rank": "largest"},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [90, 0, -90],
        "force_n": 2.0,
        "max_press_distance_m": 0.095,
        "scene_seed": 1019,
    },
    "dual_strip_plug": {
        "objective": (
            "Inspect both arms and the workspace, then with the left arm locate the elongated "
            "dark power strip, plan a guarded contact press on it with bounded force, and verify "
            "contact from fresh images and telemetry."
        ),
        "action": "contact_press",
        "arm": "left",
        "target_body": "scene_object_01",
        "target_prompt": "dark power strip",
        "cameras": ["cam_overhead", "cam_corner_close", "cam_oblique"],
        "selector": {"color": "dark", "color_min": 0.25, "max_extent": 0.40, "min_cells": 8, "rank": "elongated"},
        "pitch_candidates": [135, 120, 150],
        "yaw_candidates": [45, 90, 0, -90],
        "force_n": 2.0,
        "max_press_distance_m": 0.095,
        "scene_seed": 1020,
    },
    "dual_chassis_nvme": {
        "objective": (
            "Inspect both arms and the workspace, then with the left arm locate the small white "
            "circuit board on the left, plan a guarded contact press with bounded force, and verify "
            "contact from fresh images and telemetry."
        ),
        "action": "contact_press",
        "arm": "left",
        "target_body": "scene_object_01",
        "target_prompt": "circuit board",
        "phrase_cameras": ["cam_overhead", "cam_robot_pov_left"],
        "cameras": ["cam_overhead", "cam_robot_pov_left", "cam_oblique"],
        "selector": {"color": "white", "color_min": 0.25, "max_extent": 0.12, "min_cells": 1, "rank": "leftmost"},
        "pitch_candidates": [162, 150, 135],
        "yaw_candidates": [90, 0, -90],
        "force_n": 2.0,
        "max_press_distance_m": 0.095,
        "scene_seed": 1021,
    },
    "dual_pcb_snap_lid": {
        "objective": (
            "Inspect both arms and the workspace, then with the left arm locate the small white "
            "board on the left, plan a guarded contact press with bounded force, and verify contact "
            "from fresh images and telemetry."
        ),
        "action": "contact_press",
        "arm": "left",
        "target_body": "scene_object_01",
        "target_prompt": "circuit board",
        "cameras": ["cam_corner_close", "cam_overhead", "cam_oblique"],
        "phrase_cameras": ["cam_overhead"],
        "selector": {"color": "white", "color_min": 0.25, "max_extent": 0.12, "min_cells": 1, "rank": "leftmost"},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [90, 0, -90],
        "force_n": 2.0,
        "max_press_distance_m": 0.095,
        "scene_seed": 1022,
    },
    "dual_audio_headphone": {
        "objective": (
            "Inspect both arms and the workspace, then with the left arm locate the compact grey "
            "audio interface, plan a collision-free hover approach with clearance and safety checks, "
            "and verify the safe hover pose from fresh images and telemetry."
        ),
        "action": "safe_approach",
        "arm": "left",
        "target_body": "scene_object_01",
        "target_prompt": "grey box",
        "phrase_cameras": ["cam_overhead", "cam_robot_pov_left"],
        "cameras": ["cam_overhead", "cam_robot_pov_left", "cam_oblique"],
        "selector": {"color": "grey", "color_min": 0.22, "max_extent": 0.14, "min_cells": 2, "rank": "largest"},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [45, 90, 0, -90, 180],
        "clearance_m": 0.08,
        "scene_seed": 1023,
    },
    "dual_handoff_nvme": {
        "objective": (
            "Inspect both arms and the workspace, then with the left arm locate the grey NVMe "
            "enclosure, plan a collision-free hover approach with clearance and safety checks, and "
            "verify the safe hover pose from fresh images and telemetry."
        ),
        "action": "safe_approach",
        "arm": "left",
        "target_body": "scene_object_01",
        "target_prompt": "ssd",
        "phrase_cameras": ["cam_oblique"],
        "cameras": ["cam_overhead", "cam_corner_close", "cam_oblique"],
        "selector": {"color": "grey", "color_min": 0.22, "max_extent": 0.20, "min_cells": 2, "rank": "leftmost"},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [180, 90, 0, -90],
        "clearance_m": 0.09,
        "scene_seed": 1024,
    },
    "dual_handoff_phone": {
        "objective": (
            "Inspect both arms and the workspace, then with the left arm locate the flat dark "
            "smartphone, plan a guarded contact press within the fragility limit, and verify contact "
            "from fresh images and telemetry."
        ),
        "action": "contact_press",
        "arm": "left",
        "target_body": "scene_object_01",
        "target_prompt": "flat dark smartphone",
        "cameras": ["cam_overhead", "cam_corner_close", "cam_oblique"],
        "phrase_cameras": ["cam_corner_close"],
        "selector": {"color": "dark", "color_min": 0.30, "max_extent": 0.22, "min_cells": 3, "rank": "largest"},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [90, 0, -90],
        "force_n": 2.0,
        "max_press_distance_m": 0.095,
        "scene_seed": 1025,
    },
    "cable_routing_a": {
        "objective": (
            "Inspect the patch panel and cable workspace, locate the blue Ethernet plug on its "
            "cable, plan a collision-free hover approach with clearance and safety checks, and "
            "verify the safe hover pose from fresh images and telemetry."
        ),
        "action": "safe_approach",
        "arm": "main",
        "target_body": "ethernet_plug_blue",
        "target_prompt": "blue connector",
        "cameras": ["overhead", "wrist"],
        "selector": {
            "color": "blue",
            "color_min": 0.15,
            "max_extent": 0.20,
            "min_cells": 3,
            "rank": "largest",
            "max_height_above_plane_m": 0.06,
        },
        "pitch_candidates": [150, 162, 135],
        "yaw_candidates": [0, 90, -90],
        "clearance_m": 0.08,
        "scene_seed": 1026,
    },
    "cable_routing_b": {
        "objective": (
            "Inspect the patch panel and cable workspace, locate the blue Ethernet plug on its "
            "coiled cable, plan a clearance-aware grasp with bounded force, lift it slightly, and "
            "verify the lift from fresh images and telemetry."
        ),
        "action": "grasp_lift",
        "arm": "main",
        "target_body": "ethernet_plug_blue",
        "target_prompt": "blue connector",
        "phrase_cameras": ["overhead"],
        "cameras": ["overhead", "wrist"],
        "selector": {
            "color": "blue",
            "color_min": 0.12,
            "max_extent": 0.18,
            "min_cells": 2,
            "rank": "largest",
            "max_height_above_plane_m": 0.06,
        },
        "pitch_candidates": [150, 162, 135],
        "yaw_candidates": [0, 90, -90],
        "force_n": 1.2,
        "scene_seed": 1027,
    },
    "usb_port_matrix_a": {
        "objective": (
            "Inspect the port panel and cable workspace, locate the blue USB-A plug, plan a "
            "collision-free hover approach with clearance and safety checks, and verify the safe "
            "hover pose from fresh images and telemetry."
        ),
        "action": "safe_approach",
        "arm": "main",
        "target_body": "usb_plug_usb_a_blue",
        "target_prompt": "blue plug",
        "cameras": ["overhead", "wrist"],
        "selector": {
            "color": "blue",
            "color_min": 0.16,
            "max_extent": 0.18,
            "min_cells": 8,
            "rank": "largest",
            "max_height_above_plane_m": 0.06,
        },
        "pitch_candidates": [150, 162, 135],
        "yaw_candidates": [0, 90, -90],
        "clearance_m": 0.08,
        "scene_seed": 1028,
    },
    "usb_port_matrix_b": {
        "objective": (
            "Inspect the port panel and cable workspace, locate the yellow USB-A plug, plan a "
            "collision-free hover approach with clearance and safety checks, and verify the safe "
            "hover pose from fresh images and telemetry."
        ),
        "action": "safe_approach",
        "arm": "main",
        "target_body": "usb_plug_usb_a_yellow",
        "target_prompt": "yellow plug",
        "cameras": ["overhead", "wrist"],
        "selector": {
            "color": "yellow",
            "color_min": 0.15,
            "max_extent": 0.18,
            "min_cells": 2,
            "rank": "largest",
            "max_height_above_plane_m": 0.06,
        },
        "pitch_candidates": [162, 150, 135],
        "yaw_candidates": [-45, 0, 90, -90],
        "clearance_m": 0.08,
        "scene_seed": 1029,
    },
    "rj45_latch_unplug": {
        "objective": (
            "Inspect both arms and the latch workspace, then with the right arm locate the blue "
            "RJ45 plug, plan a collision-free hover approach with clearance and safety checks, and "
            "verify the safe hover pose from fresh images and telemetry."
        ),
        "action": "safe_approach",
        "arm": "right",
        "target_body": "rj45_latch_plug",
        "target_prompt": "cable connector",
        "phrase_cameras": ["right_wrist", "left_wrist"],
        "cameras": ["overhead", "right_wrist", "left_wrist"],
        "selector": {"color": "blue", "color_min": 0.15, "max_extent": 0.20, "min_cells": 3, "rank": "largest"},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [90, 0, -90, 180],
        "clearance_m": 0.09,
        "starts_in_place": True,
        "scene_seed": 1030,
    },
    "cable_slip_oily": {
        "objective": (
            "Inspect the cable workspace, locate the blue Ethernet plug on the smooth cable, "
            "plan a guarded contact press on its visible upper housing with bounded force, and "
            "verify contact from fresh images and force telemetry."
        ),
        "action": "contact_press",
        "arm": "main",
        "target_body": "oily_plug",
        "target_prompt": "yellow plug",
        "cameras": ["wrist", "overhead"],
        "selector": {
            "color": "dark",
            "color_min": 0.40,
            "max_extent": 0.16,
            "min_cells": 5,
            "max_cells": 1000,
            "rank": "largest",
        },
        "pitch_candidates": [150, 135, 120, 162],
        "yaw_candidates": [0, 90, -90, 45],
        "force_n": 2.0,
        "max_press_distance_m": 0.07,
        "scene_seed": 1031,
    },
    "reach_cube": {
        "objective": "",
        "action": "safe_approach",
        "arm": "main",
        "target_body": "red_cube",
        "target_prompt": "red cube",
        "cameras": ["overhead"],
        "selector": {"color": "red", "color_min": 0.25, "max_extent": 0.15, "min_cells": 2},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [0],
        "hands_off": True,
        "scene_seed": 1037,
    },
    # The contact bench: one scene, five fixtures, one force skill each.
    "bench_stop_button": {
        "objective": "",
        "action": "contact_press",
        "arm": "main",
        "target_body": "stop_button",
        "target_prompt": "red button",
        "cameras": ["overhead"],
        "selector": {"color": "red", "min_cells": 2},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [0],
        "min_travel_m": 0.007,
        "scene_seed": 1032,
    },
    "bench_knob": {
        "objective": "",
        "action": "contact_press",
        "arm": "main",
        "target_body": "knob",
        "target_prompt": "purple bar",
        "cameras": ["overhead"],
        "selector": {"color": "purple", "min_cells": 2},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [0],
        "turn_deg": 40.0,
        "min_turn_deg": 33.0,
        "scene_seed": 1033,
    },
    "bench_drawer": {
        "objective": "",
        "action": "contact_press",
        "arm": "main",
        "target_body": "drawer",
        "target_prompt": "green handle",
        "cameras": ["overhead"],
        "selector": {"color": "green", "min_cells": 2},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [0],
        "open_m": 0.05,
        "min_open_m": 0.042,
        "scene_seed": 1034,
    },
    "bench_cover": {
        "objective": "",
        "action": "contact_press",
        "arm": "main",
        "target_body": "cover",
        "target_prompt": "blue cover",
        "cameras": ["overhead"],
        "selector": {"color": "blue", "min_cells": 2},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [0],
        "slide_m": 0.035,
        "min_slide_m": 0.025,
        "scene_seed": 1035,
    },
    "bench_plug": {
        "objective": "",
        "action": "contact_press",
        "arm": "main",
        "target_body": "plug",
        "target_prompt": "small orange block",
        "cameras": ["overhead"],
        "selector": {"color": "orange", "min_cells": 2},
        "pitch_candidates": [135, 150, 120],
        "yaw_candidates": [0],
        "seat_m": 0.012,
        "max_gap_m": 0.0025,
        "scene_seed": 1036,
    },
}


# Short natural human-style prompt for each task.
PROMPTS: dict[str, str] = {
    "pick_place": "pick up the red cube and put it in the green bin",
    "sorting": "sort the red cube, blue block, and yellow cylinder into their matching colored zones",
    "bin_sort_two_step": "put the red cube in the red bin and the blue cylinder in the blue bin",
    "narrow_clearance_pick": "lift the orange cylinder out of the gap and hold it above both blocks",
    "connector": "plug the blue ethernet cable into the port on the server",
    "upgrade_pc_cpu": "put the small silver CPU into the socket on the motherboard",
    "upgrade_eu_plug": "plug the white EU power plug into the outlet on the power strip",
    "upgrade_net_patch": "plug the network cable into the port on the dark network switch",
    "upgrade_mech_valve": "put the ball valve with the lever handle upright on the mounting jig",
    "upgrade_hh_pour": "pick up the blue bottle, pour it into the mug, and set it back upright",
    "pcb_snap_case": "snap the white enclosure lid onto its case",
    "usb_charger_insert": "plug the USB-C cable into the charger",
    "outlet_plug": "plug the dark US power plug into the outlet",
    "audio_35mm_insert": "plug the headphone cable into the audio interface jack",
    "nvme_awkward_insert": "plug the USB-C cable into the grey NVMe enclosure",
    "flat_phone_grasp": "pick up the flat dark phone from the table and hold it upright",
    "cup_stack": "stack the blue, red, and yellow cups into one nested stack",
    "table_button_press": "press the green table button all the way down and let it pop back up",
    "din_terminal_screw": "use the precision screwdriver to tighten the screw on the green DIN terminal block",
    "dual_hub_usb": "hold the grey USB hub with the left arm and plug the USB-C cable into it with the right arm",
    "dual_hub_flash": "hold the grey USB hub with the left arm and plug the USB flash drive into it with the right arm",
    "dual_strip_plug": "hold the dark power strip with the left arm and plug the US power plug into its outlet with the right arm",
    "dual_chassis_nvme": "hold the small white circuit board with the left arm and plug the USB-C cable into the NVMe enclosure with the right arm",
    "dual_pcb_snap_lid": "hold the small white circuit board with the left arm and snap the white lid onto the base with the right arm",
    "dual_audio_headphone": "hold the grey audio interface with the left arm and plug the headphone cable into its jack with the right arm",
    "dual_handoff_nvme": "hand the grey NVMe enclosure from the left arm to the right arm, place it label-up with the port facing the hub, then plug the USB-C cable into the enclosure",
    "dual_handoff_phone": "hand the flat dark phone from the left arm to the right arm, place it screen-up on the mat",
    "cable_routing_a": "plug the blue, yellow, and green ethernet cables into the matching colored ports on the patch panel",
    "cable_routing_b": "plug the blue, yellow, and green ethernet cables into the matching colored ports on the patch panel",
    "usb_port_matrix_a": "plug the blue USB-A cable into the blue port and the green USB-C cable into the green port",
    "usb_port_matrix_b": "plug the yellow USB-A cable into the yellow port and the green USB-C cable into the green port",
    "rj45_latch_unplug": "press the latch down and unplug the blue ethernet cable from the port",
    "cable_slip_oily": "grab the yellow ethernet plug on the slippery cable and hold it up without dropping it",
    "reach_cube": "hold the gripper about 6 cm above the red cube without touching it",
    "bench_stop_button": "press the red stop button until it stays down",
    "bench_knob": "turn the purple knob about 40 degrees counterclockwise",
    "bench_drawer": "pull the drawer with the green handle open by about 5 cm",
    "bench_cover": "press on the blue cover and slide it about 3 cm to the left",
    "bench_plug": "push the loose orange plug all the way in and tug it to check that it holds",
}

for _task_id, _prompt in PROMPTS.items():
    TASKS_V2[_task_id]["objective"] = _prompt


# Alternative English prompt paraphrases and Brazilian Portuguese prompt variants.
PROMPT_VARIATIONS: dict[str, list[str]] = {
    "narrow_clearance_pick": [
        "lift the orange cylinder from the narrow gap and hold it above the blocks",
        "pick the orange cylinder up from between the blocks and keep holding it clear",
        "hold the orange cylinder completely above both blocks",
    ],
    "bin_sort_two_step": [
        "sort the red cube and blue cylinder into their matching bins",
        "put the cube in the red bin and the cylinder in the blue bin, then let go",
        "leave both pieces resting in the bins of the same color",
    ],
    "pick_place": [
        "grab the red cube and drop it in the green bin",
        "put the red cube inside the green bin",
        "take the red cube and place it in the green bin",
    ],
    "sorting": [
        "put the red cube, blue block, and yellow cylinder in their matching colored zones",
        "separate the red cube, blue block, and yellow cylinder into the matching colored areas",
        "move the red cube, blue block, and yellow cylinder to their matching colored zones",
    ],
    "connector": [
        "connect the blue ethernet cable to the server port",
        "plug the blue ethernet cable into the server",
        "insert the blue ethernet plug into the port on the server",
    ],
    "upgrade_pc_cpu": [
        "place the small silver CPU in the motherboard socket",
        "install the silver CPU into the socket on the motherboard",
        "pick up the small silver CPU and seat it in the motherboard socket",
    ],
    "upgrade_eu_plug": [
        "plug the white European power plug into the power strip outlet",
        "connect the white EU plug to the outlet on the power strip",
        "insert the white EU power plug into the power strip socket",
    ],
    "upgrade_net_patch": [
        "connect the network cable to the port on the dark switch",
        "insert the network cable into the dark network switch port",
        "plug the ethernet cable into the port on the dark network switch",
    ],
    "upgrade_mech_valve": [
        "place the ball valve upright on the mounting jig",
        "set the lever handle ball valve upright on its fixture",
        "put the ball valve upright onto the jig",
    ],
    "upgrade_hh_pour": [
        "grab the blue bottle, pour it into the mug, then put it back upright",
        "pick up the blue bottle and pour it into the mug before setting it back down upright",
        "take the blue bottle, pour into the mug, and place it upright again",
    ],
    "pcb_snap_case": [
        "snap the white lid onto the enclosure case",
        "press the white lid onto the case until it snaps shut",
        "put the white snap-fit lid onto the enclosure base",
    ],
    "usb_charger_insert": [
        "connect the USB-C cable to the charger",
        "insert the USB-C cable into the port on the charger",
        "plug the USB-C connector into the charger socket",
    ],
    "outlet_plug": [
        "plug the dark US plug into the wall outlet",
        "connect the dark US power plug to the outlet",
        "insert the dark US plug into the outlet",
    ],
    "audio_35mm_insert": [
        "connect the headphone cable to the audio interface jack",
        "insert the headphone plug into the jack on the audio interface",
        "plug the 3.5mm headphone plug into the audio interface",
    ],
    "nvme_awkward_insert": [
        "connect the USB-C cable to the grey NVMe enclosure",
        "insert the USB-C cable into the port on the grey NVMe drive enclosure",
        "plug the USB-C connector into the grey NVMe case",
    ],
    "flat_phone_grasp": [
        "grab the flat dark phone off the table and keep it upright",
        "pick up the flat black phone and hold it up vertically",
        "lift the flat dark smartphone from the table and hold it up",
    ],
    "cup_stack": [
        "nest the blue, red, and yellow cups together into one stack",
        "stack the three colored cups inside each other",
        "put the blue, red, and yellow cups together in one stack",
    ],
    "table_button_press": [
        "push the green button down fully and release it so it comes back up",
        "press the green button all the way down and then let go",
        "push the raised green button in and let it pop back out",
    ],
    "din_terminal_screw": [
        "tighten the screw on the green DIN terminal block with the precision screwdriver",
        "use the small screwdriver to engage and tighten the terminal screw",
        "screw in the contact on the green DIN terminal block using the precision screwdriver",
    ],
    "dual_hub_usb": [
        "hold the grey USB hub steady with the left arm while the right arm plugs in the USB-C cable",
        "use the left arm to hold the grey USB hub and the right arm to connect the USB-C cable",
        "stabilize the grey USB hub with the left arm and insert the USB-C cable with the right arm",
    ],
    "dual_hub_flash": [
        "hold the grey USB hub steady with the left arm while the right arm inserts the flash drive",
        "use the left arm to hold the grey USB hub and the right arm to plug in the USB flash drive",
        "stabilize the grey USB hub with the left arm and insert the USB flash drive with the right arm",
    ],
    "dual_strip_plug": [
        "hold the dark power strip steady with the left arm while the right arm plugs the US plug into it",
        "use the left arm to hold the black power strip and the right arm to insert the US power plug",
        "stabilize the dark power strip with the left arm and plug the US plug into the outlet with the right arm",
    ],
    "dual_chassis_nvme": [
        "hold the small white circuit board steady with the left arm while the right arm plugs the USB-C cable into the NVMe enclosure",
        "use the left arm to hold the small white board and the right arm to connect the USB-C cable to the NVMe enclosure",
        "stabilize the small white circuit board with the left arm and insert the USB-C plug into the NVMe drive with the right arm",
    ],
    "dual_pcb_snap_lid": [
        "hold the small white circuit board steady with the left arm while the right arm snaps the white lid onto the base",
        "use the left arm to hold the small white board and the right arm to press the lid onto the case",
        "stabilize the small white circuit board with the left arm and snap the white lid onto the enclosure base with the right arm",
    ],
    "dual_audio_headphone": [
        "hold the grey audio interface steady with the left arm while the right arm plugs in the headphone cable",
        "use the left arm to hold the grey audio interface and the right arm to insert the headphone plug",
        "stabilize the grey audio interface with the left arm and connect the headphone cable to its jack with the right arm",
    ],
    "dual_handoff_nvme": [
        "pass the grey NVMe enclosure from the left arm to the right arm, set it down label-up with the port toward the hub, then connect the USB-C cable",
        "left arm hands the grey NVMe enclosure to the right arm, which puts it label-up facing the hub and plugs in the USB-C cable",
        "hand off the grey NVMe drive from left to right, place it label-up with the port aimed at the hub, and insert the USB-C cable",
    ],
    "dual_handoff_phone": [
        "pass the flat dark phone from the left arm to the right arm and set it down screen-up on the mat",
        "left arm hands the flat dark phone to the right arm, which places it screen-up on the mat",
        "hand off the flat dark smartphone from left to right and put it on the mat facing up",
    ],
    "cable_routing_a": [
        "connect the blue, yellow, and green ethernet cables to the matching colored patch panel ports",
        "insert the blue, yellow, and green ethernet plugs into the ports with the matching colors",
        "plug each ethernet cable, blue, yellow, and green, into the same-colored port on the patch panel",
    ],
    "cable_routing_b": [
        "plug the blue, yellow, and green ethernet cables into their matching colored ports on the patch panel",
        "connect each blue, yellow, and green ethernet cable to the port with the same color",
        "insert the blue, yellow, and green ethernet connectors into the matching colored patch panel ports",
    ],
    "usb_port_matrix_a": [
        "connect the blue USB-A cable to the blue port and the green USB-C cable to the green port",
        "plug the green USB-C cable into the green port and the blue USB-A cable into the blue port",
        "insert the blue USB-A plug into the blue port and the green USB-C plug into the green port",
    ],
    "usb_port_matrix_b": [
        "connect the yellow USB-A cable to the yellow port and the green USB-C cable to the green port",
        "plug the green USB-C cable into the green port and the yellow USB-A cable into the yellow port",
        "insert the yellow USB-A plug into the yellow port and the green USB-C plug into the green port",
    ],
    "rj45_latch_unplug": [
        "push the latch down and pull the blue ethernet plug out of the port",
        "unplug the blue ethernet cable by pressing the latch down",
        "press the clip on the blue ethernet plug and remove it from the port",
    ],
    "cable_slip_oily": [
        "pick up the yellow ethernet plug from the slippery cable and hold it up without dropping it",
        "grasp the yellow ethernet plug on the smooth cable and keep a firm hold as you lift it",
        "hold up the yellow ethernet plug on the slick cable without letting it slip",
    ],
    "reach_cube": [
        "move the gripper to 6 cm above the red cube and leave the cube alone",
        "bring the tool tip over the red cube, roughly 6 cm up, and stop there",
        "hover about 6 cm over the red cube",
    ],
    "bench_stop_button": [
        "push the red stop button all the way down",
        "hit the red stop button so that it stays pressed",
        "press down the red button on the bench until it locks",
    ],
    "bench_knob": [
        "rotate the purple knob counterclockwise by about 40 degrees",
        "twist the purple knob to the left, roughly 40 degrees",
        "give the purple knob a turn of about 40 degrees counterclockwise",
    ],
    "bench_drawer": [
        "open the drawer with the green handle about 5 cm",
        "grab the green handle and pull the drawer out 5 cm",
        "pull the small drawer open by its green handle, about 5 cm",
    ],
    "bench_cover": [
        "slide the blue cover 3 cm to the left while pressing on it",
        "push down lightly on the blue lid and slide it left by 3 cm",
        "open the box by sliding its blue cover about 3 cm left",
    ],
    "bench_plug": [
        "seat the orange plug fully and pull on it lightly to make sure it holds",
        "press the loose orange plug home, then tug it to test it",
        "push the orange plug right in and check with a light pull that it stays",
    ],
}

PROMPT_VARIATIONS_PT_BR: dict[str, list[str]] = {
    "narrow_clearance_pick": [
        "levanta o cilindro laranja da abertura e segura acima dos blocos",
        "pega o cilindro laranja entre os blocos e mantém ele no alto",
        "segura o cilindro laranja completamente acima dos dois blocos",
    ],
    "bin_sort_two_step": [
        "coloca o cubo vermelho na caixa vermelha e o cilindro azul na caixa azul",
        "separa o cubo e o cilindro nas caixas da mesma cor e solta os dois",
        "deixa cada peça apoiada dentro da caixa da cor correspondente",
    ],
    "pick_place": [
        "pega o cubo vermelho e coloca na caixa verde",
        "coloca o cubo vermelho dentro da caixa verde",
        "pega o cubo vermelho e põe dentro da caixa verde",
    ],
    "sorting": [
        "coloca o cubo vermelho, o bloco azul e o cilindro amarelo nas zonas da mesma cor",
        "separa o cubo vermelho, o bloco azul e o cilindro amarelo nas áreas coloridas correspondentes",
        "leva o cubo vermelho, o bloco azul e o cilindro amarelo para as zonas da cor certa",
    ],
    "connector": [
        "liga o cabo de rede azul na porta do servidor",
        "conecta o cabo ethernet azul na porta do servidor",
        "plugue o cabo de rede azul na porta do servidor",
    ],
    "upgrade_pc_cpu": [
        "coloca o processador prateado pequeno no soquete da placa-mãe",
        "instala o CPU prateado no soquete da placa-mãe",
        "pega o processador prateado pequeno e encaixa no soquete da placa-mãe",
    ],
    "upgrade_eu_plug": [
        "liga o plugue branco europeu na tomada do filtro de linha",
        "conecta o plugue branco EU na tomada do filtro de linha",
        "conecta o plugue branco europeu na tomada do filtro de linha",
    ],
    "upgrade_net_patch": [
        "liga o cabo de rede na porta do switch escuro",
        "conecta o cabo de rede na porta do switch de rede escuro",
        "plugue o cabo ethernet na porta do switch escuro",
    ],
    "upgrade_mech_valve": [
        "coloca a válvula esfera com alavanca em pé no suporte de montagem",
        "posiciona a válvula esfera na vertical no gabarito de montagem",
        "coloca a válvula com alavanca em pé no suporte",
    ],
    "upgrade_hh_pour": [
        "pega a garrafa azul, despeja na caneca e coloca ela de pé de novo",
        "pega a garrafa azul, serve na caneca e volta ela na posição vertical",
        "pega a garrafa azul, despeja o conteúdo na caneca e deixa ela em pé outra vez",
    ],
    "pcb_snap_case": [
        "encaixa a tampa branca na caixa do gabinete",
        "fecha a caixa encaixando a tampa branca com pressão",
        "coloca a tampa branca de encaixe na base do gabinete",
    ],
    "usb_charger_insert": [
        "conecta o cabo USB-C no carregador",
        "liga o cabo USB-C na porta do carregador",
        "plugue o conector USB-C na entrada do carregador",
    ],
    "outlet_plug": [
        "liga o plugue americano escuro na tomada",
        "conecta o plugue US escuro na tomada da parede",
        "coloca o plugue escuro americano na tomada",
    ],
    "audio_35mm_insert": [
        "conecta o cabo do fone na entrada da interface de áudio",
        "liga o plugue do fone de ouvido na interface de áudio",
        "coloca o conector P2 do fone na entrada da interface de áudio",
    ],
    "nvme_awkward_insert": [
        "conecta o cabo USB-C na caixa cinza do NVMe",
        "liga o cabo USB-C na porta do gabinete NVMe cinza",
        "plugue o conector USB-C no case NVMe cinza",
    ],
    "flat_phone_grasp": [
        "pega o celular escuro e fino da mesa e segura ele em pé",
        "pega o celular preto deitado na mesa e mantém ele na vertical",
        "levanta o celular escuro e chato da mesa e segura firme em pé",
    ],
    "cup_stack": [
        "empilha os copos azul, vermelho e amarelo um dentro do outro",
        "encaixa os copos azul, vermelho e amarelo numa pilha só",
        "junta os três copos coloridos empilhados",
    ],
    "table_button_press": [
        "aperta o botão verde da mesa até o fundo e solta para ele voltar",
        "pressiona o botão verde até o fim e deixa ele subir de novo",
        "aperta o botão verde e solta para ele voltar à posição",
    ],
    "din_terminal_screw": [
        "usa a chave de precisão para apertar o parafuso do bloco de terminais DIN verde",
        "aperta o parafuso do bloco DIN verde com a chave de fenda de precisão",
        "usa a chave pequena para encaixar e apertar o parafuso do borne verde",
    ],
    "dual_hub_usb": [
        "segura o hub USB cinza com o braço esquerdo e conecta o cabo USB-C com o braço direito",
        "segura o hub USB cinza firme com a esquerda e pluga o cabo USB-C com a direita",
        "mantém o hub USB cinza parado com o braço esquerdo enquanto o direito liga o cabo USB-C",
    ],
    "dual_hub_flash": [
        "segura o hub USB cinza com o braço esquerdo e conecta o pendrive com o braço direito",
        "segura o hub USB cinza firme com a esquerda e pluga o pen drive com a direita",
        "mantém o hub USB cinza parado com o braço esquerdo enquanto o direito insere o pendrive",
    ],
    "dual_strip_plug": [
        "segura o filtro de linha escuro com o braço esquerdo e conecta o plugue americano na tomada com o braço direito",
        "segura o filtro de linha preto firme com a esquerda e pluga o plugue US com a direita",
        "mantém o filtro de linha escuro parado com o braço esquerdo enquanto o direito insere o plugue americano na tomada",
    ],
    "dual_chassis_nvme": [
        "segura a pequena placa branca com o braço esquerdo e conecta o cabo USB-C no gabinete NVMe com o braço direito",
        "segura a plaquinha branca firme com a esquerda e pluga o cabo USB-C no NVMe com a direita",
        "mantém a pequena placa de circuito branca parada com o braço esquerdo enquanto o direito liga o cabo USB-C no NVMe",
    ],
    "dual_pcb_snap_lid": [
        "segura a pequena placa branca com o braço esquerdo e encaixa a tampa branca na base com o braço direito",
        "segura a plaquinha branca firme com a esquerda e pressiona a tampa branca na base com a direita",
        "mantém a pequena placa branca parada com o braço esquerdo enquanto o direito fecha a tampa branca na base",
    ],
    "dual_audio_headphone": [
        "segura a interface de áudio cinza com o braço esquerdo e conecta o cabo do fone na entrada com o braço direito",
        "segura a interface de áudio cinza firme com a esquerda e pluga o fone com a direita",
        "mantém a interface de áudio cinza parada com o braço esquerdo enquanto o direito liga o cabo do fone na entrada",
    ],
    "dual_handoff_nvme": [
        "passa o gabinete NVMe cinza do braço esquerdo para o direito, coloca ele com o rótulo para cima e a porta virada para o hub, e depois pluga o cabo USB-C no gabinete",
        "entrega o NVMe cinza da esquerda para a direita, apoia ele com a etiqueta para cima e a porta voltada para o hub, e conecta o cabo USB-C",
        "passa o drive NVMe cinza de um braço para o outro, deixa ele com o rótulo para cima e a porta apontada para o hub, e encaixa o cabo USB-C",
    ],
    "dual_handoff_phone": [
        "passa o celular escuro e fino do braço esquerdo para o direito e coloca ele com a tela para cima na esteira",
        "entrega o celular escuro da esquerda para a direita e apoia ele com a tela voltada para cima no tapete",
        "passa o smartphone escuro de um braço para o outro e deixa ele na esteira com a tela para cima",
    ],
    "cable_routing_a": [
        "conecta os cabos de rede azul, amarelo e verde nas portas correspondentes da mesma cor no patch panel",
        "liga os cabos ethernet azul, amarelo e verde nas portas coloridas equivalentes do painel",
        "pluga os cabos de rede azul, amarelo e verde nas portas da mesma cor do patch panel",
    ],
    "cable_routing_b": [
        "conecta os cabos de rede azul, amarelo e verde nas portas de mesma cor no painel",
        "liga cada cabo ethernet azul, amarelo e verde na porta da cor correspondente",
        "pluga os conectores azul, amarelo e verde nas portas coloridas iguais do patch panel",
    ],
    "usb_port_matrix_a": [
        "conecta o cabo USB-A azul na porta azul e o cabo USB-C verde na porta verde",
        "pluga o cabo USB-A azul na porta azul e o cabo USB-C verde na porta verde",
        "liga o cabo azul USB-A na entrada azul e o verde USB-C na entrada verde",
    ],
    "usb_port_matrix_b": [
        "conecta o cabo USB-A amarelo na porta amarela e o cabo USB-C verde na porta verde",
        "pluga o cabo USB-A amarelo na porta amarela e o cabo USB-C verde na porta verde",
        "liga o cabo amarelo USB-A na entrada amarela e o verde USB-C na entrada verde",
    ],
    "rj45_latch_unplug": [
        "aperta a trava para baixo e tira o cabo de rede azul da porta",
        "desconecta o cabo de rede azul da porta apertando a trava",
        "aperta o clipe do plugue azul e puxa ele para fora da porta",
    ],
    "cable_slip_oily": [
        "pega o plugue de rede amarelo no cabo escorregadio e segura ele no alto sem deixar cair",
        "segura o plugue amarelo do cabo liso e levanta ele sem escorregar",
        "agarra o plugue de rede amarelo no cabo escorregadio e mantém ele levantado sem deixar cair",
    ],
    "reach_cube": [
        "deixa a garra uns 6 cm acima do cubo vermelho sem encostar nele",
        "leva a garra para cima do cubo vermelho, a uns 6 cm, e para ali",
        "fica com a garra parada 6 cm acima do cubo vermelho",
    ],
    "bench_stop_button": [
        "aperta o botão vermelho de parada até ele ficar abaixado",
        "empurra o botão vermelho até o fundo",
        "pressiona o botão vermelho da bancada até ele travar",
    ],
    "bench_knob": [
        "gira o botão roxo uns 40 graus no sentido anti-horário",
        "roda o botão roxo para a esquerda, cerca de 40 graus",
        "vira a chave roxa uns 40 graus no sentido anti-horário",
    ],
    "bench_drawer": [
        "puxa a gaveta da alça verde e abre uns 5 cm",
        "segura a alça verde e abre a gaveta cerca de 5 cm",
        "abre a gavetinha pela alça verde, mais ou menos 5 cm",
    ],
    "bench_cover": [
        "pressiona a tampa azul e desliza ela uns 3 cm para a esquerda",
        "desliza a tampa azul 3 cm para a esquerda apertando de leve",
        "abre a caixa deslizando a tampa azul cerca de 3 cm para a esquerda",
    ],
    "bench_plug": [
        "empurra o plugue laranja solto até o fim e puxa de leve para ver se segurou",
        "encaixa o plugue laranja até o fundo e testa com um puxão leve",
        "termina de encaixar o plugue laranja e confere se ele ficou firme",
    ],
}

for _task_id in PROMPTS:
    TASKS_V2[_task_id]["prompt_variations"] = list(PROMPT_VARIATIONS[_task_id])
    TASKS_V2[_task_id]["prompt_variations_pt_br"] = list(PROMPT_VARIATIONS_PT_BR[_task_id])

# What a rearranged bench task asks for. The number is also in its wording, so it has to be read there.
_BENCH_AMOUNTS: dict[str, tuple[int, ...]] = {
    "bench_knob": (30, 45, 25, 35, 45, 30),
    "bench_drawer": (3, 4, 6, 5, 6, 4),
    "bench_cover": (2, 4, 3, 2, 4, 3),
}


def _bench_task(task_id: str, layout: int) -> dict:
    """Return a bench task in another layout, with its own amount to turn, pull or slide."""
    task = {**TASKS_V2[task_id], "variant_of": task_id, "scene_seed": TASKS_V2[task_id]["scene_seed"] + 100 * layout}
    if layout in HELD_OUT_LAYOUTS:
        task["held_out"] = True
    old = new = ""
    if task_id in _BENCH_AMOUNTS:
        amount = _BENCH_AMOUNTS[task_id][layout - LAYOUTS[0]]
        if task_id == "bench_knob":
            old, new = "40", str(amount)
            task |= {"turn_deg": float(amount), "min_turn_deg": amount - 7.0}
        elif task_id == "bench_drawer":
            old, new = "5 cm", f"{amount} cm"
            task |= {"open_m": amount / 100, "min_open_m": round(amount / 100 - 0.008, 4)}
        else:
            old, new = "3 cm", f"{amount} cm"
            task |= {"slide_m": amount / 100, "min_slide_m": round(amount / 100 - 0.01, 4)}
    for key in ("prompt_variations", "prompt_variations_pt_br"):
        task[key] = [text.replace(old, new) if old else text for text in task[key]]
    task["objective"] = task["objective"].replace(old, new) if old else task["objective"]
    return task


TASKS_V2.update(
    {f"{t}_{n}": _bench_task(t, n) for t in [t for t in PROMPTS if t.startswith("bench_")] for n in LAYOUTS}
)
