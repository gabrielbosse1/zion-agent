"""Simulation scene registry.

Scenes are MuJoCo MJCF files stored in ``sim/assets``.  Each scene includes
the vendored upstream ReBot Arm B601-RS model
(``sim/assets/rebot_rs/mjcf/rs_arm.xml``, CERN-OHL-W-2.0, from
Seeed-Projects/reBot-DevArm) and adds a table, objects and cameras.

Scenes only define physics/appearance.  No scene object coordinates or labels
are exposed through tools: the harness observes the world exclusively through
rendered RGB-D cameras and the perception pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from .bench_layouts import LAYOUTS
from .workcell import ROOMS, SHOWCASE, Cell

ASSETS_DIR = Path(__file__).resolve().parent / "assets"


@dataclass(frozen=True)
class SceneSpec:
    """Static description of a simulation scene.

    Attributes:
        name: Scene identifier used in robot ids (``sim://rebot_b601_rs/<name>``).
        label: Human readable label for the unified robot/scene selector.
        xml_file: MJCF file name inside :data:`ASSETS_DIR`.
        description: What the scene contains and which benchmark it supports.
        layout: Number of a rearranged contact bench, or 0 for the scene as its file has it.
        cell: What stands in a room for one episode, or None for the scene as its file has it.
    """

    name: str
    label: str
    xml_file: str
    description: str
    max_robots: int = 1
    robot_mounts: tuple[dict[str, object], ...] = ()
    dual: bool = False
    default_robot_count: int = 1
    library_scene_id: str = ""
    reference_task_id: str = ""
    layout: int = 0
    cell: Cell | None = None

    @property
    def xml_path(self) -> Path:
        if self.library_scene_id:
            root = Path(__file__).resolve().parents[3]
            return root / "library" / "task_scenes" / self.library_scene_id / "scene.xml"
        return ASSETS_DIR / self.xml_file

    def _library_mounts(self) -> list[dict[str, object]]:
        if not self.library_scene_id:
            return []
        root = Path(__file__).resolve().parents[3]
        p = root / "library" / "task_scenes" / self.library_scene_id / "params.json"
        try:
            import json

            d = json.loads(p.read_text(encoding="utf-8"))
            out = []
            for m in d.get("robots") or []:
                arm = str(m.get("arm_id") or m.get("name") or "main")
                # Task scenes mount the robot in world coordinates with base elevation included.
                out.append(
                    {
                        "name": arm,
                        "pos": [float(v) for v in m.get("pos", [0, 0, 0])],
                        "yaw_deg": float(m.get("yaw_deg", 0.0)),
                    }
                )
            return out
        except Exception:
            return []

    def mounts(self, robot_model: str | None = None) -> list[dict[str, object]]:
        """Return normalized robot mount records for this scene (1 or 2 arms)."""
        raw = self._library_mounts()
        if not raw:
            raw = (
                list(self.robot_mounts)
                if self.robot_mounts
                else [{"name": "main", "pos": [0.0, 0.0, 0.0], "yaw_deg": 0.0}]
            )
        out = []
        for m in raw:
            rec = dict(m)
            rec.setdefault("name", "main")
            if robot_model and not rec.get("model"):
                rec["model"] = robot_model
            out.append(rec)
        return out


SCENES: dict[str, SceneSpec] = {
    "sorting": SceneSpec(
        name="sorting",
        label="Object Sorting",
        xml_file="scene_sorting.xml",
        description="Three coloured objects and matching coloured target zones on the table.",
    ),
    "pick_place": SceneSpec(
        name="pick_place",
        label="Pick & Place",
        xml_file="scene_pick_place.xml",
        description="Three loose objects on the table and an open-top green bin.",
    ),
    "bin_sort_two_step": SceneSpec(
        name="bin_sort_two_step",
        label="Two-bin Sorting",
        xml_file="scene_bin_sort_two_step.xml",
        description="A red cube and a blue cylinder with matching open bins on the workbench.",
    ),
    "narrow_clearance_pick": SceneSpec(
        name="narrow_clearance_pick",
        label="Narrow Clearance Pick",
        xml_file="scene_narrow_clearance_pick.xml",
        description="An orange cylinder on a spacer between two fixture blocks.",
    ),
    "reach_cube": SceneSpec(
        name="reach_cube",
        label="Reach the Cube",
        xml_file="scene_pick_place.xml",
        description="The pick and place table. The gripper only has to stop above the red cube.",
    ),
    "connector": SceneSpec(
        name="connector",
        label="Connector Manipulation",
        xml_file="scene_connector.xml",
        description="A server front panel with four ports and an Ethernet-style plug with cable.",
    ),
}

DEFAULT_SCENE = "pick_place"

# One bench with five fixtures. Each task moves one of them and must leave the others alone.
SCENES.update(
    {
        name: SceneSpec(name=name, label=label, xml_file="scene_contact_bench.xml", description=description)
        for name, label, description in (
            ("bench_stop_button", "Press the stop button", "A red button that stays down once it is pressed."),
            ("bench_knob", "Turn the knob", "A purple knob that turns a quarter of a circle."),
            ("bench_drawer", "Open the drawer", "A small drawer with a green handle and some friction."),
            ("bench_cover", "Slide the cover open", "A flat blue cover that moves only when it is pressed and slid."),
            (
                "bench_plug",
                "Seat and check the plug",
                "An orange plug that sits loose in a socket with tight contacts.",
            ),
        )
    }
)
SCENES.update(
    {
        f"{name}_{n}": replace(SCENES[name], name=f"{name}_{n}", label=f"{SCENES[name].label} (layout {n})", layout=n)
        for name in [s for s in SCENES if s.startswith("bench_")]
        for n in LAYOUTS
    }
)


# Rooms of the targeted tasks. The training code furnishes them anew for every episode (sim/workcell.py).
SCENES.update(
    {
        f"room_{room}": SceneSpec(
            name=f"room_{room}",
            label=f"{room.capitalize()} workcell",
            xml_file=f"scene_room_{room}.xml",
            description=f"A {room} with loose objects, an open bin and a drawer on the task table.",
            cell=SHOWCASE,
        )
        for room in ROOMS
    }
)


def cell_scene(room: str, name: str, cell: Cell) -> str:
    """Register a room with its own furnishing under ``name`` and return that name."""
    SCENES[name] = replace(SCENES[f"room_{room}"], name=name, label=name, cell=cell)
    return name


def _library_scene(name: str, label: str, scene_id: str, description: str, *, dual: bool = False) -> SceneSpec:
    return SceneSpec(
        name=name,
        label=label,
        xml_file="",
        description=description,
        max_robots=2 if dual else 1,
        dual=dual,
        default_robot_count=2 if dual else 1,
        library_scene_id=scene_id,
        reference_task_id=scene_id.split("__")[0],
    )


# Upgraded existing task families and new single/dual-robot showcase scenes.
# They reference generated library task scenes; the engine inserts the vendored
# robot model(s) at the scene's stored pedestal mounts.
SCENES.update(
    {
        # --- upgraded existing task families ---
        "upgrade_pc_cpu": _library_scene(
            "upgrade_pc_cpu",
            "PC CPU orientation notch (upgraded)",
            "pc_align_cpu_orientation_notch__v01",
            "Upgraded electronics bench: CPU notch orientation over motherboard with robot envelope validation.",
        ),
        "upgrade_eu_plug": _library_scene(
            "upgrade_eu_plug",
            "EU plug into power strip (upgraded)",
            "elec_insert_eu_plug_into_strip__v01",
            "Upgraded electrical bench: EU plug insertion into six-outlet strip.",
        ),
        "upgrade_net_patch": _library_scene(
            "upgrade_net_patch",
            "Ethernet behind patch panel (upgraded)",
            "net_insert_ethernet_behind_patch_panel_crowded__v01",
            "Upgraded networking bench: crowded patch-panel Ethernet insertion.",
        ),
        "upgrade_mech_valve": _library_scene(
            "upgrade_mech_valve",
            "Inline ball valve install (upgraded)",
            "mech_ball_valve_inline_install__v01",
            "Upgraded mechanical bench: inline ball valve installation.",
        ),
        "upgrade_hh_pour": _library_scene(
            "upgrade_hh_pour",
            "Bottle pour into mug (upgraded)",
            "hh_003_bottle_pour_into_mug__v01",
            "Upgraded kitchen counter: bottle pour into ceramic mug.",
        ),
        # --- new single-robot showcase scenes ---
        "pcb_snap_case": _library_scene(
            "pcb_snap_case",
            "PCB enclosure snap-fit lid",
            "pcb_close_snapfit_case_lid__v01",
            "PCB seated into enclosure with perimeter snap-fit lid; controlled press force telemetry.",
        ),
        "usb_charger_insert": _library_scene(
            "usb_charger_insert",
            "USB cable into charger brick",
            "usb_plug_cable_into_charger_brick__v03",
            "USB-C cable plug insertion into charger brick receptacle.",
        ),
        "outlet_plug": _library_scene(
            "outlet_plug",
            "US plug into wall outlet",
            "power_insert_us_plug_wall_outlet__v01",
            "US plug aligned and inserted into duplex wall outlet fixture.",
        ),
        "audio_35mm_insert": _library_scene(
            "audio_35mm_insert",
            "3.5mm headphone plug insertion",
            "audio_insert_35mm_headphone_plug__v01",
            "3.5mm TRS headphone plug insertion into USB audio interface jack.",
        ),
        "nvme_awkward_insert": _library_scene(
            "nvme_awkward_insert",
            "NVMe enclosure awkward-rotation cable connection",
            "nvme_connect_via_cable_to_hub_awkward_rotation__v01",
            "Orientation-sensitive NVMe USB-C enclosure connected via cable to compact hub.",
        ),
        "flat_phone_grasp": _library_scene(
            "flat_phone_grasp",
            "Grab flat phone off table",
            "grab_flat_phone_off_table__v01",
            "Low-profile flat smartphone edge grasp with fragile grip-force limit.",
        ),
        "cup_stack": _library_scene(
            "cup_stack",
            "Stack three cups",
            "stack_cups_three_high__v01",
            "Stack three tapered cups with alignment and gentle release.",
        ),
        "table_button_press": _library_scene(
            "table_button_press",
            "Press raised tabletop button",
            "press_raised_table_button__v01",
            "Raised tabletop push-button press with guarded collar clearance.",
        ),
        "din_terminal_screw": _library_scene(
            "din_terminal_screw",
            "DIN terminal block screw engagement",
            "din_terminal_tighten_screw_with_precision_driver__v01",
            "DIN rail terminal block with precision screwdriver torque-limited engagement.",
        ),
        # --- dual-robot showcase scenes (2 coordinated robots, shared physics) ---
        "dual_hub_usb": _library_scene(
            "dual_hub_usb",
            "Dual-arm: hold USB hub & insert USB-C cable",
            "dual_stabilize_hub_insert_usb_cable__v01",
            "Left arm stabilizes compact USB hub; right arm inserts USB-C cable (shared engine collision checks).",
            dual=True,
        ),
        "dual_hub_flash": _library_scene(
            "dual_hub_flash",
            "Dual-arm: hold hub & insert flash drive",
            "dual_stabilize_hub_insert_flash_drive__v01",
            "Left arm holds tight-spacing hub; right arm inserts USB flash drive.",
            dual=True,
        ),
        "dual_strip_plug": _library_scene(
            "dual_strip_plug",
            "Dual-arm: stabilize strip & insert US plug",
            "dual_stabilize_power_strip_insert_plug__v01",
            "Left arm stabilizes power strip; right arm inserts US plug.",
            dual=True,
        ),
        "dual_chassis_nvme": _library_scene(
            "dual_chassis_nvme",
            "Dual-arm: hold PCB chassis & connect NVMe",
            "dual_hold_chassis_insert_nvme__v01",
            "Left arm holds PCB; right arm reorients NVMe enclosure and connects USB-C cable.",
            dual=True,
        ),
        "dual_pcb_snap_lid": _library_scene(
            "dual_pcb_snap_lid",
            "Dual-arm: hold PCB case & press snap-fit lid",
            "dual_hold_pcb_press_snapfit_lid__v01",
            "Left arm stabilizes PCB/case; right arm presses perimeter snap-fit lid clips.",
            dual=True,
        ),
        "dual_audio_headphone": _library_scene(
            "dual_audio_headphone",
            "Dual-arm: hold audio interface & insert 3.5mm plug",
            "dual_hold_audio_interface_insert_headphone__v01",
            "Left arm holds USB audio interface; right arm inserts 3.5mm headphone plug.",
            dual=True,
        ),
        "dual_handoff_nvme": _library_scene(
            "dual_handoff_nvme",
            "Dual-arm: bimanual NVMe handoff & reorientation",
            "dual_bimanual_handoff_nvme_orientation__v01",
            "Bimanual handoff of awkwardly rotated NVMe enclosure, reorientation and hub connection.",
            dual=True,
        ),
        "dual_handoff_phone": _library_scene(
            "dual_handoff_phone",
            "Dual-arm: handoff & reorient flat phone",
            "dual_bimanual_handoff_phone_reorient__v01",
            "Bimanual handoff and reorientation of flat smartphone above ESD mat.",
            dual=True,
        ),
    }
)

# Hardened cable / port / unplugging / slip stress scenes (generated by
# scripts/assets/build_cable_scenarios.py).  Ground truth assignments live only
# in sim/assets/cable_scenarios.json (evaluation-only).
SCENES.update(
    {
        "cable_routing_a": SceneSpec(
            name="cable_routing_a",
            label="Multi-port cable routing (seed 9101)",
            xml_file="scene_cable_routing_a.xml",
            description=(
                "Colour-coded RJ45 patch panel with three Ethernet cable plugs on anchored, jointed flexible "
                "cable chains spawned draped, suspended and coiled; each cable has a distinct target port."
            ),
        ),
        "cable_routing_b": SceneSpec(
            name="cable_routing_b",
            label="Multi-port cable routing (seed 9207)",
            xml_file="scene_cable_routing_b.xml",
            description=(
                "Randomised multi-port Ethernet routing variant with different spawn poses, draped/suspended/coiled "
                "cables and swapped port assignments."
            ),
        ),
        "usb_port_matrix_a": SceneSpec(
            name="usb_port_matrix_a",
            label="USB-A/USB-C port matrix (seed 9303)",
            xml_file="scene_usb_port_matrix_a.xml",
            description=(
                "Tight USB-A / USB-C port row (24 mm pitch) with type-specific tunnels and anchored USB-A/USB-C "
                "cable plugs spawned draped and suspended."
            ),
        ),
        "usb_port_matrix_b": SceneSpec(
            name="usb_port_matrix_b",
            label="USB-A/USB-C port matrix (seed 9409)",
            xml_file="scene_usb_port_matrix_b.xml",
            description=(
                "Randomised USB port matrix variant with swapped colour labels and coiled/draped cable spawns."
            ),
        ),
        "rj45_latch_unplug": SceneSpec(
            name="rj45_latch_unplug",
            label="RJ45 latch unplug (dual-arm)",
            xml_file="scene_rj45_latch_unplug.xml",
            description=(
                "Seated RJ45 plug with a hinged spring latch catching on a port lip; depress the latch tab "
                "while pulling the plug straight out. Dual-arm mounts for a stabilising/depressing second arm."
            ),
            max_robots=2,
            dual=True,
            default_robot_count=2,
            robot_mounts=(
                {"name": "left", "pos": [0.22, -0.52, 0.0], "yaw_deg": 90.0},
                {"name": "right", "pos": [0.52, -0.52, 0.0], "yaw_deg": 90.0},
            ),
        ),
        "cable_slip_oily": SceneSpec(
            name="cable_slip_oily",
            label="Oily/smooth cable slip adaptation (seed 9603)",
            xml_file="scene_cable_slip_oily.xml",
            description=(
                "Low-friction oily Ethernet plug and normal reference plug on anchored jointed cables with "
                "per-object force limits, for slip detection and adaptive grip-force tests."
            ),
        ),
    }
)

_LEGACY_SCENE_ORDER = ("pick_place", "sorting", "connector")


def list_scenes() -> list[SceneSpec]:
    """Return the scenes to choose from, in a stable order (legacy harness first, showcase after).

    Rearranged benches exist only for training and are left out.
    """
    out = [SCENES[k] for k in _LEGACY_SCENE_ORDER if k in SCENES]
    out += [SCENES[k] for k in SCENES if k not in _LEGACY_SCENE_ORDER and not SCENES[k].layout]
    return out


def get_scene(name: str) -> SceneSpec:
    """Return a scene spec or raise ``KeyError`` with available names."""
    if name not in SCENES:
        raise KeyError(f"Unknown scene {name!r}. Available: {sorted(SCENES)}")
    return SCENES[name]
