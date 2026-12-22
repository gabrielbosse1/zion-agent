# Skill Coverage Matrix

_Generated from `library/manifests/tasks.json`; do not edit by hand._

- Tasks: **371**
- Task scenes: **1049**
- Missing taxonomy skills: **none**

## Tasks per top-level skill

| Skill | Group | Tasks | Example tasks |
|---|---|---:|---|
| `object_identification` — Object identification | perception | 112 | `elec_activate_emergency_stop`, `elec_check_rocker_switch_continuity`, `elec_connect_extension_cord_to_quad_outlet`, `elec_connect_iec_c13_plug_to_pdu` |
| `localization` — Object localization | perception | 100 | `elec_diagnose_open_red_wire`, `elec_find_dead_outlet_on_strip`, `elec_inspect_terminal_block_for_missing_wire`, `elec_install_double_breaker_beside_single` |
| `segmentation_depth` — Segmentation and depth interpretation | perception | 6 | `mech_key_insert_keyed_shaft`, `mech_pick_thin_screw_from_tray`, `mech_pipe_tee_branch_assembly`, `pc_align_cpu_orientation_notch` |
| `grasping` — Grasping | manipulation | 157 | `audio_insert_35mm_headphone_plug`, `din_rail_mount_terminal_block`, `dual_bimanual_handoff_nvme_orientation`, `dual_bimanual_handoff_phone_reorient` |
| `tool_manipulation` — Tool manipulation | manipulation | 90 | `din_terminal_tighten_screw_with_precision_driver`, `elec_check_rocker_switch_continuity`, `elec_check_toggle_switch_continuity`, `elec_continuity_test_breaker` |
| `cable_routing` — Cable routing and management | domain | 63 | `elec_connect_extension_cord_to_quad_outlet`, `elec_feed_pdu_from_wall_outlet`, `elec_power_1u_server_from_pdu`, `elec_power_2u_server_from_vertical_pdu` |
| `connector_insertion` — Connector insertion | domain | 87 | `audio_insert_35mm_headphone_plug`, `audio_seat_35mm_plug_detent`, `barrel_plug_seat_into_dc_panel`, `dual_bimanual_handoff_nvme_orientation` |
| `electrical_manipulation` — Electrical hardware manipulation | domain | 32 | `barrel_plug_seat_into_dc_panel`, `din_rail_mount_terminal_block`, `din_terminal_tighten_screw_with_precision_driver`, `dual_hold_power_strip_insert_bulk_adapter` |
| `computer_hardware_manipulation` — Computer hardware manipulation | domain | 23 | `dual_hold_chassis_insert_nvme`, `dual_hold_pc_case_mount_nvme_module`, `dual_hold_pcb_press_snapfit_lid`, `net_connect_server2u_sfp_to_switch_via_fiber` |
| `precision_positioning` — Precision positioning | manipulation | 212 | `audio_insert_35mm_headphone_plug`, `audio_seat_35mm_plug_detent`, `barrel_plug_seat_into_dc_panel`, `din_rail_mount_terminal_block` |
| `mechanical_assembly` — Mechanical assembly | domain | 72 | `din_rail_mount_terminal_block`, `elec_bridge_terminal_block_contacts`, `elec_install_double_breaker_beside_single`, `elec_install_single_breaker` |
| `deformable_manipulation` — Deformable/flexible object manipulation | manipulation | 32 | `elec_route_black_wire_around_corner`, `elec_secure_coiled_extension_with_tie`, `elec_sort_wire_spools_by_colour`, `elec_tuck_extension_cord_in_channel` |
| `collision_avoidance` — Collision avoidance | planning | 70 | `dual_bimanual_handoff_nvme_orientation`, `dual_bimanual_handoff_phone_reorient`, `dual_hold_audio_interface_insert_headphone`, `dual_hold_chassis_insert_nvme` |
| `multi_step_planning` — Multi-step planning | planning | 81 | `dual_bimanual_handoff_nvme_orientation`, `dual_bimanual_handoff_phone_reorient`, `dual_stabilize_hub_insert_usb_cable`, `dual_stabilize_power_strip_insert_plug` |
| `failure_recovery` — Recovery after failed actions | robustness | 40 | `audio_seat_35mm_plug_detent`, `din_terminal_tighten_screw_with_precision_driver`, `elec_correct_swapped_terminal_polarity`, `elec_diagnose_open_red_wire` |
| `reobservation_verification` — Re-observation and verification | robustness | 170 | `audio_insert_35mm_headphone_plug`, `audio_seat_35mm_plug_detent`, `dual_bimanual_handoff_phone_reorient`, `elec_activate_emergency_stop` |
| `opening_closing` — Opening and closing | manipulation | 44 | `dual_hold_pcb_press_snapfit_lid`, `elec_activate_emergency_stop`, `elec_check_rocker_switch_continuity`, `elec_check_toggle_switch_continuity` |
| `pouring_scooping` — Scooping, pouring and transferring | manipulation | 5 | `hh_001_scoop_blocks_to_bin`, `hh_002_pour_pitcher_to_glasses`, `hh_003_bottle_pour_into_mug`, `hh_004_kettle_pour_cup` |
| `sorting_organizing` — Sorting and organising | manipulation | 39 | `elec_diagnose_open_red_wire`, `elec_sort_breakers_by_type`, `elec_sort_plugs_by_standard`, `elec_sort_power_cables_by_connector` |
| `narrow_space_manipulation` — Manipulation in narrow spaces | manipulation | 32 | `elec_connect_iec_c19_plug_to_vertical_pdu`, `elec_insert_plug_in_narrow_recess`, `elec_power_2u_server_from_vertical_pdu`, `elec_route_cable_clear_of_rack_door` |
| `occlusion_handling` — Handling occlusion and partial views | perception | 31 | `elec_insert_plug_in_narrow_recess`, `elec_terminate_wire_in_cramped_block`, `elec_untangle_power_cords_and_tie`, `hh_021_fruit_ball_basket_mix` |
| `inspection_diagnosis` — Inspection and fault diagnosis | domain | 79 | `elec_activate_emergency_stop`, `elec_bridge_terminal_block_contacts`, `elec_check_rocker_switch_continuity`, `elec_check_toggle_switch_continuity` |

## Tasks per domain

| Domain | Tasks |
|---|---:|
| `computer_hardware` | 76 |
| `deformable` | 7 |
| `electrical` | 75 |
| `electronics` | 13 |
| `general` | 11 |
| `household` | 27 |
| `lab` | 6 |
| `mechanical` | 65 |
| `networking` | 67 |
| `packaging` | 11 |
| `sorting` | 13 |

## Tasks per environment template

| Template | Tasks |
|---|---:|
| `breaker_panel_bench` | 11 |
| `cable_routing` | 9 |
| `computer_case_bench` | 50 |
| `drawer_cabinet` | 6 |
| `electrical_bench` | 31 |
| `electronics_bench` | 46 |
| `household_table` | 24 |
| `kitchen_counter` | 10 |
| `lab_bench` | 19 |
| `mechanical_assembly` | 30 |
| `narrow_passage` | 12 |
| `network_bench` | 11 |
| `packing_station` | 11 |
| `rack_workspace` | 38 |
| `shelf_storage` | 4 |
| `sorting_station` | 25 |
| `workshop_bench` | 34 |

## Tasks per difficulty

| Difficulty | Tasks |
|---|---:|
| 2 | 64 |
| 3 | 162 |
| 4 | 124 |
| 5 | 21 |

## Sub-skill / extended ids

| Skill | Group | Tasks |
|---|---|---:|
