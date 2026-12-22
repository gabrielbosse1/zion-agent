"""Task taxonomy, environment templates and task-specification loader.

This module is the declarative counterpart to :mod:`zion_agent.assetlib.task_scenes`.
It defines:

* the canonical manipulation skill taxonomy (used by the coverage matrix),
* reusable environment templates (room style, work surfaces, fixture affinity,
  camera and lighting presets),
* loading/validation/normalisation of domain task source catalogs found in
  ``library/task_sources/*.json``,
* deterministic variation expansion (multiple concrete scene variations per
  task: different room/table/lighting/camera/placement/distractors).

No simulation, rendering or model inference is performed here.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import catalog

GENERATOR_VERSION = "1.0.0"
TASK_SCHEMA_VERSION = "zion_agent.task_spec.v1"
TASK_SOURCES_DIR = catalog.LIBRARY_ROOT / "task_sources"

# ---------------------------------------------------------------------------
# Skill taxonomy
# ---------------------------------------------------------------------------
# Canonical ids are the 16 top-level skills requested for the robotics task
# taxonomy plus a few focused sub-skills used for coverage accounting.
SKILL_TAXONOMY: dict[str, dict[str, Any]] = {
    "object_identification": {
        "name": "Object identification",
        "group": "perception",
        "description": "Recognise object categories/instances from rendered RGB-D (open-vocabulary labels, colour/shape attributes, connectors/ports).",
        "evidence": ["localize_object label/score", "failed identification corrected after re-observation"],
    },
    "localization": {
        "name": "Object localization",
        "group": "perception",
        "description": "Estimate 3D position, extent, orientation and grasp points of objects from RGB-D and camera calibration.",
        "evidence": ["world centroid/bbox within tolerance", "successful reach/approach"],
    },
    "segmentation_depth": {
        "name": "Segmentation and depth interpretation",
        "group": "perception",
        "description": "Use SAM 3.1 masks and metric depth for occluded/similar-colour/thin/reflective objects and boundary reasoning.",
        "evidence": ["mask/instance chosen correctly", "depth-based clearance/pose reasoning"],
    },
    "grasping": {
        "name": "Grasping",
        "group": "manipulation",
        "description": "Select grasp pose/orientation/opening, close with force feedback, lift and confirm grasp.",
        "evidence": ["verify_grasp confirmed", "object lifted and stable"],
    },
    "tool_manipulation": {
        "name": "Tool manipulation",
        "group": "manipulation",
        "description": "Pick up and use tools (screwdrivers, pliers, wrenches, probes, scoop, brush) with correct orientation and contact.",
        "evidence": ["correct tool selected", "tool action changes target state"],
    },
    "cable_routing": {
        "name": "Cable routing and management",
        "group": "domain",
        "description": "Pick, bend/guide, route and secure cables through channels/ties/racks without tangling or disconnecting others.",
        "evidence": ["cable seated in channel/tie/port", "no collateral disconnects"],
    },
    "connector_insertion": {
        "name": "Connector insertion",
        "group": "domain",
        "description": "Align and insert plugs/connectors into matching sockets/ports (RJ45, USB, IEC, SATA, fiber, PCIe) with controlled force.",
        "evidence": ["connector seated in correct port", "orientation/latch correct"],
    },
    "electrical_manipulation": {
        "name": "Electrical hardware manipulation",
        "group": "domain",
        "description": "Operate plugs, outlets, power strips, switches, breakers, buttons, terminal blocks and wiring in virtual electrical scenarios.",
        "evidence": ["switch/breaker state toggled", "plug fully seated", "correct terminal wired"],
    },
    "computer_hardware_manipulation": {
        "name": "Computer hardware manipulation",
        "group": "domain",
        "description": "Handle motherboards, CPUs, RAM, GPUs, storage drives, PSUs, expansion cards and internal cables with precise alignment.",
        "evidence": ["component seated in correct slot/bay", "cable connected", "screw installed"],
    },
    "precision_positioning": {
        "name": "Precision positioning",
        "group": "manipulation",
        "description": "Place/insert/orient small or tight-tolerance parts accurately (screws, pins, connectors, ICs, pegs).",
        "evidence": ["target pose within tight tolerance", "insertion/thread engagement succeeds"],
    },
    "mechanical_assembly": {
        "name": "Mechanical assembly",
        "group": "domain",
        "description": "Assemble/disassemble parts (flanges, pipes, gears, shafts, brackets, hinges, fasteners) in correct order.",
        "evidence": ["parts mated/aligned", "fasteners tightened", "subassembly matches target configuration"],
    },
    "deformable_manipulation": {
        "name": "Deformable/flexible object manipulation",
        "group": "manipulation",
        "description": "Grasp, fold, unfold, squeeze, route or place cloth-like and flexible objects (rigid/compliant approximations in this library).",
        "evidence": ["cloth folded/repositioned as specified", "flexible item placed without snagging"],
    },
    "collision_avoidance": {
        "name": "Collision avoidance",
        "group": "planning",
        "description": "Plan/execute motion avoiding table edges, obstacles, fixtures, other objects and the robot itself.",
        "evidence": ["no collisions/unsafe contacts", "trajectory validated before motion"],
    },
    "multi_step_planning": {
        "name": "Multi-step planning",
        "group": "planning",
        "description": "Decompose long-horizon objectives into ordered subtasks, maintain state and adapt plans.",
        "evidence": ["TODO plan tracked", "ordered subtasks completed with verification"],
    },
    "failure_recovery": {
        "name": "Recovery after failed actions",
        "group": "robustness",
        "description": "Detect failed grasp/insertion/placement/switch action and recover (re-localise, re-approach, retry or replan).",
        "evidence": ["failure recorded", "subsequent corrective action succeeds"],
    },
    "reobservation_verification": {
        "name": "Re-observation and verification",
        "group": "robustness",
        "description": "Capture fresh observations and independently verify task outcome (never trust a finished action as success).",
        "evidence": ["fresh image/perception/state check", "success criteria independently confirmed"],
    },
    "opening_closing": {
        "name": "Opening and closing",
        "group": "manipulation",
        "description": "Open/close drawers, cabinet doors, latches, lids, boxes, packages and hinged covers.",
        "evidence": ["drawer/door/lid in requested open/closed state", "no damage/tip-over"],
    },
    "pouring_scooping": {
        "name": "Scooping, pouring and transferring",
        "group": "manipulation",
        "description": "Scoop, pour or transfer objects/liquids(represented rigidly) between containers with controlled orientation.",
        "evidence": ["contents transferred to target container", "spillage within tolerance"],
    },
    "sorting_organizing": {
        "name": "Sorting and organising",
        "group": "manipulation",
        "description": "Classify objects by attributes and arrange them into bins, trays, rows, stacks or shelves.",
        "evidence": ["all items in correct destination/order", "no misplaced/leftover items"],
    },
    "narrow_space_manipulation": {
        "name": "Manipulation in narrow spaces",
        "group": "manipulation",
        "description": "Reach into or around confined spaces (cases, racks, drawers, narrow passages) with limited clearance.",
        "evidence": ["object retrieved/placed inside narrow space without collision"],
    },
    "occlusion_handling": {
        "name": "Handling occlusion and partial views",
        "group": "perception",
        "description": "Reason about partially/fully occluded objects using multiple views, motion or re-observation.",
        "evidence": ["occluded target localised/found", "correct object manipulated despite occlusion"],
    },
    "inspection_diagnosis": {
        "name": "Inspection and fault diagnosis",
        "group": "domain",
        "description": "Inspect equipment/configuration, identify incorrect connections, missing/loose/misaligned parts or anomalies and repair.",
        "evidence": ["fault correctly identified", "repair/verification recorded"],
    },
}

TOP_LEVEL_SKILLS = [
    "object_identification",
    "localization",
    "segmentation_depth",
    "grasping",
    "tool_manipulation",
    "cable_routing",
    "connector_insertion",
    "electrical_manipulation",
    "computer_hardware_manipulation",
    "precision_positioning",
    "mechanical_assembly",
    "deformable_manipulation",
    "collision_avoidance",
    "multi_step_planning",
    "failure_recovery",
    "reobservation_verification",
    "opening_closing",
    "pouring_scooping",
    "sorting_organizing",
    "narrow_space_manipulation",
    "occlusion_handling",
    "inspection_diagnosis",
]

# ---------------------------------------------------------------------------
# Environment templates
# ---------------------------------------------------------------------------
ENV_TEMPLATES: dict[str, dict[str, Any]] = {
    "rack_workspace": {
        "label": "Server rack workspace",
        "styles": ["lab_room", "storage_room", "wide_open_room"],
        "tables": ["proc_server_build_bench", "var_grey_lab_bench", "proc_network_bench"],
        "room_floors": ["floor_tile", "floor_granite", "floor_wood"],
        "lightings": ["lab_bright", "office_daylight", "overcast"],
        "default_fixtures": ["server_rack_cabinet"],
        "table_min_m": (1.6, 0.75),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "room_wide", "robot_pov"],
        "domain": "networking",
    },
    "network_bench": {
        "label": "Network patching bench",
        "styles": ["lab_room", "small_office", "wide_open_room"],
        "tables": ["proc_network_bench", "proc_esd_electronics_bench", "ref_light_oak_work_table"],
        "room_floors": ["floor_tile", "floor_wood", "floor_carpet"],
        "lightings": ["lab_bright", "office_daylight", "office_warm"],
        "default_fixtures": ["network_switch_8port", "route_cable"],
        "table_min_m": (1.4, 0.70),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "room_wide", "robot_pov"],
        "domain": "networking",
    },
    "electrical_bench": {
        "label": "Electrical test bench",
        "styles": ["lab_room", "workshop_room", "small_office", "storage_room"],
        "tables": ["proc_electrical_bench", "proc_esd_electronics_bench", "var_grey_lab_bench"],
        "room_floors": ["floor_tile", "floor_granite", "floor_carpet"],
        "lightings": ["lab_bright", "office_daylight", "dramatic_side"],
        "default_fixtures": ["breaker_panel_8way"],
        "table_min_m": (1.35, 0.70),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "room_wide", "robot_pov"],
        "domain": "electrical",
    },
    "breaker_panel_bench": {
        "label": "Breaker panel workbench",
        "styles": ["lab_room", "storage_room", "workshop_room"],
        "tables": ["proc_electrical_bench", "proc_workshop_heavy_bench", "proc_esd_electronics_bench"],
        "room_floors": ["floor_tile", "floor_granite"],
        "lightings": ["lab_bright", "overcast", "dramatic_side"],
        "default_fixtures": ["breaker_panel_8way", "power_strip_4outlet"],
        "table_min_m": (1.35, 0.70),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "robot_pov"],
        "domain": "electrical",
    },
    "electronics_bench": {
        "label": "Electronics/ESD bench",
        "styles": ["lab_room", "small_office", "storage_room"],
        "tables": [
            "proc_esd_electronics_bench",
            "proc_network_bench",
            "proc_lab_biology_bench",
            "ref_light_oak_work_table",
        ],
        "room_floors": ["floor_tile", "floor_granite", "floor_carpet"],
        "lightings": ["lab_bright", "office_daylight", "overcast"],
        "default_fixtures": ["electronics_bench_mat"],
        "table_min_m": (1.45, 0.72),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "room_wide", "robot_pov"],
        "domain": "computer_hardware",
    },
    "computer_case_bench": {
        "label": "PC build bench",
        "styles": ["lab_room", "small_office", "storage_room"],
        "tables": ["proc_esd_electronics_bench", "proc_server_build_bench", "proc_workshop_heavy_bench"],
        "room_floors": ["floor_tile", "floor_carpet", "floor_wood"],
        "lightings": ["lab_bright", "office_daylight", "dramatic_side"],
        "default_fixtures": ["computer_case_open", "electronics_bench_mat"],
        "table_min_m": (1.55, 0.75),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "room_wide", "robot_pov"],
        "domain": "computer_hardware",
    },
    "mechanical_assembly": {
        "label": "Mechanical assembly bench",
        "styles": ["workshop_room", "lab_room", "storage_room"],
        "tables": ["proc_mech_assembly_bench", "proc_workshop_heavy_bench", "var_grey_lab_bench"],
        "room_floors": ["floor_granite", "floor_tile", "floor_wood"],
        "lightings": ["lab_bright", "office_daylight", "dramatic_side"],
        "default_fixtures": ["mechanical_assembly_jig"],
        "table_min_m": (1.5, 0.75),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "room_wide", "robot_pov"],
        "domain": "mechanical",
    },
    "workshop_bench": {
        "label": "Workshop bench",
        "styles": ["workshop_room", "storage_room", "lab_room"],
        "tables": [
            "proc_workshop_heavy_bench",
            "proc_mech_assembly_bench",
            "proc_server_build_bench",
            "var_oak_sled_training_table",
        ],
        "room_floors": ["floor_granite", "floor_wood", "floor_tile"],
        "lightings": ["lab_bright", "office_daylight", "dramatic_side", "overcast"],
        "default_fixtures": ["vise_bench"],
        "table_min_m": (1.5, 0.75),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "room_wide", "robot_pov"],
        "domain": "tools",
    },
    "cable_routing": {
        "label": "Cable routing bench",
        "styles": ["lab_room", "storage_room", "narrow_room"],
        "tables": ["proc_cable_routing_bench", "proc_network_bench", "ref_oak_conference_table"],
        "room_floors": ["floor_tile", "floor_carpet", "floor_wood"],
        "lightings": ["lab_bright", "office_daylight", "office_warm"],
        "default_fixtures": ["cable_channel_fixture"],
        "table_min_m": (1.4, 0.70),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "room_wide", "robot_pov"],
        "domain": "cables",
    },
    "household_table": {
        "label": "Household table",
        "styles": ["home_dining", "small_office", "wide_open_room"],
        "tables": [
            "proc_household_dining_table",
            "var_oak_round_table",
            "proc_small_side_desk",
            "ref_light_oak_work_table",
        ],
        "room_floors": ["floor_wood", "floor_plywood", "floor_tile"],
        "lightings": ["office_warm", "office_daylight", "evening_lamp"],
        "default_fixtures": [],
        "table_min_m": (1.0, 0.6),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "robot_pov"],
        "domain": "household",
    },
    "kitchen_counter": {
        "label": "Kitchen counter",
        "styles": ["home_dining", "small_office"],
        "tables": ["proc_household_kitchen_counter", "proc_household_dining_table", "proc_small_side_desk"],
        "room_floors": ["floor_tile", "floor_wood"],
        "lightings": ["office_warm", "lab_bright", "office_daylight"],
        "default_fixtures": [],
        "table_min_m": (1.1, 0.62),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "robot_pov"],
        "domain": "household",
    },
    "sorting_station": {
        "label": "Sorting station",
        "styles": ["storage_room", "lab_room", "wide_open_room", "small_office"],
        "tables": [
            "proc_packing_table",
            "proc_network_bench",
            "proc_mech_assembly_bench",
            "var_white_conference_small",
        ],
        "room_floors": ["floor_tile", "floor_wood", "floor_carpet"],
        "lightings": ["lab_bright", "office_daylight", "overcast"],
        "default_fixtures": ["tray_organizer", "storage_bin_small"],
        "table_min_m": (1.4, 0.75),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "room_wide", "robot_pov"],
        "domain": "sorting",
    },
    "packing_station": {
        "label": "Packing station",
        "styles": ["storage_room", "wide_open_room", "small_office"],
        "tables": ["proc_packing_table", "proc_esd_electronics_bench", "var_white_conference_small"],
        "room_floors": ["floor_tile", "floor_wood", "floor_carpet"],
        "lightings": ["lab_bright", "office_daylight", "office_warm"],
        "default_fixtures": ["shipping_box_large"],
        "table_min_m": (1.4, 0.75),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "room_wide", "robot_pov"],
        "domain": "packaging",
    },
    "drawer_cabinet": {
        "label": "Drawer/cabinet station",
        "styles": ["small_office", "storage_room", "home_dining"],
        "tables": ["proc_household_dining_table", "proc_esd_electronics_bench", "proc_small_side_desk"],
        "room_floors": ["floor_wood", "floor_carpet", "floor_tile"],
        "lightings": ["office_warm", "office_daylight", "lab_bright"],
        "default_fixtures": ["drawer_unit_small"],
        "table_min_m": (1.1, 0.65),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "robot_pov"],
        "domain": "household",
    },
    "narrow_passage": {
        "label": "Narrow passage / constrained reach",
        "styles": ["narrow_room", "small_office", "storage_room"],
        "tables": ["proc_small_side_desk", "proc_network_bench", "var_oak_small_desk", "proc_electrical_bench"],
        "room_floors": ["floor_carpet", "floor_tile", "floor_wood"],
        "lightings": ["overcast", "office_daylight", "dramatic_side"],
        "default_fixtures": ["narrow_passage_partition"],
        "table_min_m": (1.1, 0.6),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "robot_pov"],
        "domain": "manipulation",
    },
    "lab_bench": {
        "label": "Laboratory bench",
        "styles": ["lab_room", "storage_room", "small_office"],
        "tables": ["proc_lab_biology_bench", "proc_esd_electronics_bench", "var_grey_lab_bench"],
        "room_floors": ["floor_tile", "floor_granite"],
        "lightings": ["lab_bright", "overcast", "office_daylight"],
        "default_fixtures": ["lab_rack_tubes"],
        "table_min_m": (1.4, 0.72),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "room_wide", "robot_pov"],
        "domain": "lab",
    },
    "shelf_storage": {
        "label": "Shelf / storage bench",
        "styles": ["storage_room", "lab_room", "wide_open_room"],
        "tables": ["proc_packing_table", "proc_workshop_heavy_bench", "var_grey_lab_bench"],
        "room_floors": ["floor_tile", "floor_granite", "floor_wood"],
        "lightings": ["lab_bright", "overcast", "office_daylight"],
        "default_fixtures": ["storage_bin_small", "storage_bin_red"],
        "table_min_m": (1.4, 0.75),
        "camera_roles": ["overhead_table", "table_oblique", "table_closeup", "room_wide", "robot_pov"],
        "domain": "storage",
    },
}
TEMPLATE_NAMES = tuple(ENV_TEMPLATES.keys())

DOMAIN_LABELS = {
    "networking": "Network infrastructure and server racks",
    "electrical": "Electrical equipment and connectors",
    "computer_hardware": "Computer hardware",
    "mechanical": "Mechanical assembly",
    "mechanical_tools": "Tools and workshop",
    "tools": "Tools and workshop",
    "household": "Household manipulation",
    "deformable": "Cables and deformable objects",
    "cables": "Cables and deformable objects",
    "sorting": "Sorting and organisation",
    "packaging": "Opening packaging and containers",
    "lab": "Laboratory handling",
    "industrial": "Industrial manipulation",
    "electronics": "Electronics",
    "general": "General manipulation",
}

# Room styles alias: add a workshop room style in rooms.py if missing is handled
# by the generator; templates may also name "workshop_room" mapped here.
STYLE_ALIAS = {"workshop_room": "lab_room"}

TASK_REQUIRED_KEYS = (
    "task_id",
    "title",
    "domain",
    "objective",
    "environment_template",
    "required_assets",
    "initial_state",
    "success_criteria",
    "variations",
    "perception_prompts",
    "verification",
    "skills",
    "difficulty",
    "estimated_steps",
    "safety_notes",
    "tags",
)


def _known_asset_ids() -> set[str]:
    ids = {e.id for e in catalog.list_objects()}
    ids |= {e.id for e in catalog.list_tables()}
    return ids


def normalize_task(raw: dict[str, Any], source_file: str = "") -> dict[str, Any]:
    """Validate and normalise one task definition.

    Raises ``ValueError`` with a descriptive message if required fields are
    missing or if skill/template/asset references are invalid.
    """
    out = dict(raw)
    missing = [k for k in TASK_REQUIRED_KEYS if k not in out]
    if missing:
        raise ValueError(f"{out.get('task_id', '?')}: missing keys {missing}")
    tid = str(out["task_id"])
    if not re.fullmatch(r"[a-z0-9][a-z0-9_]{2,79}", tid):
        raise ValueError(f"invalid task_id {tid!r}")
    tmpl = out["environment_template"]
    if tmpl not in ENV_TEMPLATES:
        raise ValueError(f"{tid}: unknown environment_template {tmpl!r}")
    known = _known_asset_ids()
    assets = [str(a) for a in out["required_assets"]]
    if len(assets) < 1:
        raise ValueError(f"{tid}: required_assets empty")
    bad = [a for a in assets if a not in known]
    if bad:
        raise ValueError(f"{tid}: unknown asset(s) {bad}")
    fixtures = [str(a) for a in (out.get("fixtures") or [])]
    badf = [a for a in fixtures if a not in known]
    if badf:
        raise ValueError(f"{tid}: unknown fixture asset(s) {badf}")
    skills = list(out["skills"])
    bads = [s for s in skills if s not in SKILL_TAXONOMY]
    if bads:
        raise ValueError(f"{tid}: unknown skill(s) {bads}")
    out["required_assets"] = list(dict.fromkeys(assets))
    out["fixtures"] = list(dict.fromkeys(fixtures))
    for key in ("success_criteria", "variations", "perception_prompts", "skills", "tags"):
        val = out[key]
        if not isinstance(val, list) or not val:
            raise ValueError(f"{tid}: {key} must be a non-empty list")
        out[key] = [str(v) for v in val]
    out["difficulty"] = int(out["difficulty"])
    if not 1 <= out["difficulty"] <= 5:
        raise ValueError(f"{tid}: difficulty must be 1..5")
    out["estimated_steps"] = int(out["estimated_steps"])
    robot_count = int(out.get("robot_count", 1) or 1)
    if robot_count not in (1, 2):
        raise ValueError(f"{tid}: robot_count must be 1 or 2, got {robot_count}")
    out["robot_count"] = robot_count
    if out.get("dual_roles") is not None:
        dr = out["dual_roles"]
        if not isinstance(dr, dict) or set(dr.keys()) != {"left", "right"}:
            raise ValueError(f"{tid}: dual_roles must map 'left' and 'right' to role strings")
        out["dual_roles"] = {str(k): str(v) for k, v in dr.items()}
    if out.get("dual_arm_assignments") is not None:
        da = out["dual_arm_assignments"]
        if not isinstance(da, dict) or not set(da.keys()) <= {"left", "right"}:
            raise ValueError(f"{tid}: dual_arm_assignments keys must be 'left'/'right'")
        known_assets = set(assets)
        cleaned: dict[str, list[str]] = {}
        for arm, aids in da.items():
            if not isinstance(aids, list):
                raise ValueError(f"{tid}: dual_arm_assignments[{arm}] must be a list of asset ids")
            bad_assign = [a for a in aids if a not in known_assets]
            if bad_assign:
                raise ValueError(f"{tid}: dual_arm_assignments references unknown asset(s) {bad_assign}")
            cleaned[str(arm)] = [str(a) for a in aids]
        out["dual_arm_assignments"] = cleaned
    if robot_count == 2:
        out.setdefault(
            "dual_roles",
            {"left": "stabilize/hold the assembly", "right": "align and insert/manipulate the mating part"},
        )
    out["schema"] = TASK_SCHEMA_VERSION
    out["generator_version"] = GENERATOR_VERSION
    out["source_file"] = source_file
    out["template_config"] = tmpl
    return out


def load_task_sources(source_dir: Path | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    """Load and validate all ``*.json`` domain task catalogs.

    Returns ``(tasks, errors)``.  Tasks are sorted by task_id; duplicates are
    reported as errors and the first occurrence is kept.
    """
    src = Path(source_dir or TASK_SOURCES_DIR)
    tasks: list[dict[str, Any]] = []
    errors: list[str] = []
    seen: set[str] = set()
    if not src.exists():
        return [], [f"task source directory missing: {src}"]
    for path in sorted(src.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{path.name}: invalid JSON: {exc}")
            continue
        raw_tasks = data.get("tasks", []) if isinstance(data, dict) else data
        if not isinstance(raw_tasks, list):
            errors.append(f"{path.name}: 'tasks' must be a list")
            continue
        for raw in raw_tasks:
            if not isinstance(raw, dict):
                errors.append(f"{path.name}: non-dict task entry skipped")
                continue
            try:
                t = normalize_task(raw, path.name)
            except Exception as exc:
                errors.append(str(exc))
                continue
            if t["task_id"] in seen:
                errors.append(f"duplicate task_id {t['task_id']} in {path.name}")
                continue
            seen.add(t["task_id"])
            tasks.append(t)
    tasks.sort(key=lambda t: t["task_id"])
    return tasks, errors


def task_fixture_assets(task: dict[str, Any]) -> list[str]:
    """Return asset ids treated as static fixtures for a task's scene.

    Explicit ``fixtures`` plus ``required_assets`` that are marked
    non-manipulable (cabinets, mats, cases, jigs, panels) are static.
    Template default fixtures are only added if the task lists none and the
    template has a single primary fixture that suits the domain.
    """
    entries = {e.id: e for e in catalog.list_objects()}
    out: list[str] = []
    for aid in list(task.get("fixtures") or []) + list(task.get("required_assets") or []):
        e = entries.get(aid)
        if e is None:
            continue
        if (
            aid in (task.get("fixtures") or [])
            or e.data.get("manipulable") is False
            or e.data.get("category") == "fixture"
        ):
            if aid not in out:
                out.append(aid)
    return out


def task_dynamic_assets(task: dict[str, Any]) -> list[str]:
    """Return asset ids placed as free dynamic objects (including duplicates)."""
    fixtures = set(task_fixture_assets(task))
    out = []
    for aid in task.get("required_assets", []):
        if aid not in fixtures:
            out.append(aid)
    return out


def variation_count(task: dict[str, Any], default: int = 3) -> int:
    """Deterministic number of scene variations for a task (2-4)."""
    base = 2
    if task["difficulty"] >= 3:
        base = 3
    if task["difficulty"] >= 4 and len(task["required_assets"]) >= 3:
        base = 3
    return max(2, min(4, base))


def coverage_matrix(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute skill coverage counts and missing-skill analysis."""
    by_skill: dict[str, dict[str, Any]] = {}
    for sid, meta in SKILL_TAXONOMY.items():
        task_ids = [t["task_id"] for t in tasks if sid in t["skills"]]
        by_skill[sid] = {
            "name": meta["name"],
            "group": meta["group"],
            "top_level": sid in TOP_LEVEL_SKILLS,
            "task_count": len(task_ids),
            "tasks": task_ids,
            "description": meta["description"],
        }
    by_domain: dict[str, int] = {}
    by_template: dict[str, int] = {}
    by_difficulty: dict[str, int] = {}
    for t in tasks:
        by_domain[t["domain"]] = by_domain.get(t["domain"], 0) + 1
        by_template[t["environment_template"]] = by_template.get(t["environment_template"], 0) + 1
        by_difficulty[str(t["difficulty"])] = by_difficulty.get(str(t["difficulty"]), 0) + 1
    missing = [sid for sid, info in by_skill.items() if info["task_count"] == 0]
    by_robot_count = {"1": 0, "2": 0}
    dual_tasks = []
    for t in tasks:
        rc = str(int(t.get("robot_count", 1) or 1))
        by_robot_count[rc] = by_robot_count.get(rc, 0) + 1
        if rc == "2":
            dual_tasks.append(t["task_id"])
    return {
        "schema": "zion_agent.assetlib.skill_coverage.v1",
        "generated_from_task_count": len(tasks),
        "by_robot_count": by_robot_count,
        "dual_robot_tasks": dual_tasks,
        "skills": by_skill,
        "top_level_skills": TOP_LEVEL_SKILLS,
        "missing_skills": missing,
        "by_domain": dict(sorted(by_domain.items())),
        "by_template": dict(sorted(by_template.items())),
        "by_difficulty": dict(sorted(by_difficulty.items())),
        "task_count_by_skill": {sid: info["task_count"] for sid, info in by_skill.items()},
    }


def perception_config(task: dict[str, Any], cameras: list[dict[str, Any]], scene_id: str) -> dict[str, Any]:
    """Return a prepared (not executed) SAM 3.1 + depth perception config."""
    cam_entries = []
    for cam in cameras:
        w = int(cam.get("width", 640))
        h = int(cam.get("height", 480))
        fovy = float(cam.get("fovy_deg", 55.0))
        fy = h / (2.0 * math.tan(math.radians(fovy) / 2.0))
        fx = fy  # square pixels
        cam_entries.append(
            {
                "name": cam["name"],
                "role": cam.get("role"),
                "width": w,
                "height": h,
                "fovy_deg": fovy,
                "intrinsics": {
                    "fx": round(fx, 4),
                    "fy": round(fy, 4),
                    "cx": round(w / 2.0, 4),
                    "cy": round(h / 2.0, 4),
                },
                "pos": cam.get("pos"),
                "target": cam.get("target"),
            }
        )
    return {
        "schema": "zion_agent.perception_config.v1",
        "scene_id": scene_id,
        "provider": "auto",
        "provider_policy": "SAM 3.1 backends only (remote -> local_subprocess -> local_transformers); never falls back to colour segmenter",
        "model_id": "sam3.1",
        "segmentation": {
            "prompts": list(task.get("perception_prompts") or []),
            "return_masks": True,
            "return_world_positions": True,
            "mask_format": "rle",
            "min_score": 0.35,
        },
        "depth": {
            "enabled": True,
            "units": "metres",
            "source": "MuJoCo camera depth buffer (sim) / RealSense (hardware)",
            "range_m": [0.05, 6.0],
        },
        "cameras": cam_entries,
        "robot_pov": {
            "preferred_camera_order": ["cam_robot_pov", "cam_oblique", "cam_overhead", "wrist_rgb", "cam_corner_close"],
            "note": "Robot POV cameras prepared; camera extrinsics are stored in the scene XML and can be read from MuJoCo camera_info.",
        },
        "ground_truth": {
            "evaluation_only": True,
            "path": f"library/task_scenes/{scene_id}/ground_truth.json",
            "never_pass_to_model": True,
        },
        "execution": {
            "executed_on_notebook": False,
            "note": "Prepared only. Run SAM 3.1 on the dedicated PC with real rendered RGB-D frames.",
        },
    }


import math
