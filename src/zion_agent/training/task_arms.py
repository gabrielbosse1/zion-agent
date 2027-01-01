"""Which robot arms each recorded task exposes, as the simulator builds them.

The model-facing ``robot`` argument lists these arms, so training rows, RL and evaluation must offer
the same list for the same scene. Checked against the simulator by ``tests/test_task_arms.py``.
"""

from __future__ import annotations

# Single-arm tasks expose ``main``. Dual-arm tasks expose ``left`` and ``right``; ``left`` is primary.
TASK_ARMS: dict[str, tuple[str, ...]] = {
    "audio_35mm_insert": ("main",),
    "bench_cover": ("main",),
    "bench_cover_2": ("main",),
    "bench_cover_3": ("main",),
    "bench_cover_4": ("main",),
    "bench_cover_5": ("main",),
    "bench_drawer": ("main",),
    "bench_drawer_2": ("main",),
    "bench_drawer_3": ("main",),
    "bench_drawer_4": ("main",),
    "bench_drawer_5": ("main",),
    "bench_knob": ("main",),
    "bench_knob_2": ("main",),
    "bench_knob_3": ("main",),
    "bench_knob_4": ("main",),
    "bench_knob_5": ("main",),
    "bench_plug": ("main",),
    "bench_plug_2": ("main",),
    "bench_plug_3": ("main",),
    "bench_plug_4": ("main",),
    "bench_plug_5": ("main",),
    "bench_stop_button": ("main",),
    "bench_stop_button_2": ("main",),
    "bench_stop_button_3": ("main",),
    "bench_stop_button_4": ("main",),
    "bench_stop_button_5": ("main",),
    "bin_sort_two_step": ("main",),
    "cable_routing_a": ("main",),
    "cable_routing_b": ("main",),
    "cable_slip_oily": ("main",),
    "connector": ("main",),
    "cup_stack": ("main",),
    "din_terminal_screw": ("main",),
    "dual_chassis_nvme": ("left", "right"),
    "dual_handoff_nvme": ("left", "right"),
    "dual_handoff_phone": ("left", "right"),
    "dual_hub_flash": ("left", "right"),
    "dual_hub_usb": ("left", "right"),
    "dual_pcb_snap_lid": ("left", "right"),
    "dual_strip_plug": ("left", "right"),
    "flat_phone_grasp": ("main",),
    "narrow_clearance_pick": ("main",),
    "nvme_awkward_insert": ("main",),
    "outlet_plug": ("main",),
    "pcb_snap_case": ("main",),
    "pick_place": ("main",),
    "sorting": ("main",),
    "table_button_press": ("main",),
    "upgrade_eu_plug": ("main",),
    "upgrade_hh_pour": ("main",),
    "upgrade_net_patch": ("main",),
    "upgrade_pc_cpu": ("main",),
    "usb_charger_insert": ("main",),
    "usb_port_matrix_a": ("main",),
    "usb_port_matrix_b": ("main",),
}

DEFAULT_ARMS: tuple[str, ...] = ("main",)


def arms_for_task(task_id: str | None) -> tuple[str, ...]:
    """Arms of a recorded task; unknown or non-scene rows use the single-arm default."""
    return TASK_ARMS.get(str(task_id or ""), DEFAULT_ARMS)
