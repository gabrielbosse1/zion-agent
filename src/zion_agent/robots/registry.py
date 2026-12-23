"""Robot and simulation discovery plus construction from a unified URI.

Robot ids (used by the unified selector, config and tools):

* ``sim://rebot_b601_rs/<scene>`` – the real vendored ReBot Arm B601-RS model
  in a scene, e.g. ``sim://rebot_b601_rs/pick_place``.
* ``sim://rebot_b601_rs/<scene>?robots=2`` – a dual-arm simulation when the
  scene defines two mounts (``left``/``right`` namespaces sharing one engine).
* ``hardware://rebot_b601_rs`` – the connected robots listed in ``HardwareConfig.usb_robots``, or one
  ReBot Arm B601-RS over SocketCAN when that list is empty. The name is historical: the list may hold
  any mix of ReBot and LeRobot arms, each with its own port, calibration and limits.
  ``?port=can1&arm=right`` selects one.
* ``hardware://lerobot/<type>``  – one LeRobot arm, such as ``so101_follower``.

Kept in the list but never selectable: ``sim://so101_approx/<scene>`` (a removed placeholder model) and
``mock://rebot_b601_rs`` (a test double).
"""

from __future__ import annotations

import glob
import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from ..config import AppConfig, HardwareConfig, RobotSlotConfig
from .base import RobotDescriptor, RobotError
from .calibration import B601_KIND, LEROBOT_KIND, CalibrationStore, lerobot_type, resolve_port
from .lerobot_adapter import LEROBOT_ROBOTS, LeRobotAdapter, LeRobotAdapterConfig, LeRobotRobotSpec, needs_port
from .rebot_b601 import REBOT_RS_CANONICAL_LIMITS, ReBotB601Config, ReBotB601RSAdapter
from .simulation import SimRobot
from .system import RobotSystem

SIM_PREFIX = "sim://rebot_b601_rs/"
HARDWARE_ID = "hardware://rebot_b601_rs"
MOCK_ID = "mock://rebot_b601_rs"
LEROBOT_PREFIX = "hardware://lerobot/"
DEFAULT_SCENE_NAME = "pick_place"
DEFAULT_SIM_MODEL = "rebot_b601_rs"

# Generic dual mounts for the legacy app scenes (two bases at the front edge
# of the 0.5 x 0.9 m workbench, facing +Y into the table).
DEFAULT_DUAL_MOUNTS: tuple[dict[str, Any], ...] = (
    {"name": "left", "pos": [0.16, -0.60, 0.0], "yaw_deg": 90.0},
    {"name": "right", "pos": [0.60, -0.60, 0.0], "yaw_deg": 90.0},
)


@dataclass
class UsbDevice:
    """One discovered physical robot transport (USB serial or SocketCAN)."""

    path: str
    kind: str = "serial"  # serial | can
    device_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "kind": self.kind, "device_id": self.device_id}


def sim_robot_id(robot_model: str, scene: str) -> str:
    """Build a canonical simulation robot id ``sim://<model>/<scene>``."""
    return f"sim://{robot_model}/{scene}"


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def can_interfaces() -> list[str]:
    """Names of SocketCAN interfaces currently present (``can0`` ...)."""
    return sorted(Path(p).name for p in glob.glob("/sys/class/net/can*"))


def discover_usb_devices(extra_paths: list[str] | None = None) -> list[UsbDevice]:
    """Enumerate USB-serial and USB-CAN robot transports without opening them.

    Scans ``/dev/serial/by-id/*`` (stable device ids), ``/dev/ttyACM*``,
    ``/dev/ttyUSB*`` and ``/sys/class/net/can*``.  Extra paths from config are
    included verbatim (useful in tests or non-standard udev rules).  This
    function never imports hardware drivers and never opens a port.
    """
    found: list[UsbDevice] = []
    seen: set[str] = set()
    for p in sorted(glob.glob("/dev/serial/by-id/*")):
        try:
            real = str(Path(p).resolve())
        except OSError:
            real = p
        if real in seen:
            continue
        seen.add(real)
        found.append(UsbDevice(real, "serial", Path(p).name))
    for pat in ("/dev/ttyACM*", "/dev/ttyUSB*"):
        for p in sorted(glob.glob(pat)):
            if p not in seen:
                seen.add(p)
                found.append(UsbDevice(p, "serial", Path(p).name))
    for p in sorted(glob.glob("/sys/class/net/can*")):
        name = Path(p).name
        if name not in seen:
            seen.add(name)
            found.append(UsbDevice(name, "can", name))
    for raw in extra_paths or []:
        s = str(raw).strip()
        if s and s not in seen:
            seen.add(s)
            kind = "can" if s.startswith("can") and "/" not in s else "serial"
            found.append(UsbDevice(s, kind, Path(s).name))
    return found


def _hardware_driver_status() -> tuple[bool, str]:
    has_mb = _has_module("motorbridge")
    ifaces = can_interfaces()
    if not has_mb:
        return False, "motorbridge is not installed (pip install motorbridge)"
    if not ifaces:
        return False, (
            "No SocketCAN interface found (/sys/class/net/can*). Connect the USB-CAN "
            "adapter and bring up 'can0' at 1 Mbps."
        )
    if os.name == "nt":
        return False, "SocketCAN is Linux-only; Windows needs a vendor CAN driver."
    return True, ""


def _hardware_config_from_slot(
    slot: RobotSlotConfig,
    hw: HardwareConfig,
    *,
    arm_id: str | None = None,
) -> tuple[ReBotB601Config | None, dict[str, Any]]:
    """Build a per-robot ReBot config where slot safety/calibration only tighten defaults."""
    from .parity_verification import validate_slot_parity

    aid = str(arm_id or slot.arm_id or "main")
    validate_slot_parity(slot, aid)
    safety = dict(slot.safety or {})
    max_v = min(
        float(hw.rebot_max_velocity_deg_s),
        float(safety.get("max_velocity_deg_s", hw.rebot_max_velocity_deg_s) or hw.rebot_max_velocity_deg_s),
    )
    max_gv = min(
        float(hw.rebot_max_gripper_velocity_deg_s),
        float(
            safety.get("max_gripper_velocity_deg_s", hw.rebot_max_gripper_velocity_deg_s)
            or hw.rebot_max_gripper_velocity_deg_s
        ),
    )
    fault_t = min(
        float(hw.rebot_fault_temperature_c),
        float(safety.get("fault_temperature_c", hw.rebot_fault_temperature_c) or hw.rebot_fault_temperature_c),
    )
    warn_t = float(safety.get("warn_temperature_c", max(45.0, fault_t - 25.0)))
    warn_t = min(warn_t, fault_t - 1.0) if fault_t > 1.0 else warn_t
    calib = dict(slot.calibration or {})
    offsets = (
        calib.get("joint_offsets_deg")
        if isinstance(calib.get("joint_offsets_deg"), dict)
        else {k: v for k, v in calib.items() if isinstance(v, (int, float))}
    )
    limits: dict[str, tuple[float, float]] = {}
    for j, rng in (slot.limits_deg or {}).items():
        try:
            lo0, hi0 = REBOT_RS_CANONICAL_LIMITS[j]
            limits[j] = (max(lo0, float(rng[0])), min(hi0, float(rng[1])))
        except Exception:
            continue
    cfg = ReBotB601Config(
        port=resolve_port(slot) or hw.rebot_port,
        command_rate_hz=float(hw.rebot_command_rate_hz),
        max_velocity_deg_s=max_v,
        max_gripper_velocity_deg_s=max_gv,
        disable_torque_on_disconnect=bool(hw.rebot_disable_torque_on_disconnect),
        warn_temperature_c=warn_t,
        fault_temperature_c=fault_t,
        arm_id=aid,
        joint_offsets_deg={str(k): float(v) for k, v in offsets.items()},
        joint_limits_deg=limits,
        torque_warn_nm=float(safety.get("torque_warn_nm", 12.0)),
    )
    meta = slot.to_dict()
    meta.update(
        {
            "arm_id": aid,
            "port": cfg.port,
            "effective_safety": {
                "max_velocity_deg_s": cfg.max_velocity_deg_s,
                "max_gripper_velocity_deg_s": cfg.max_gripper_velocity_deg_s,
                "warn_temperature_c": cfg.warn_temperature_c,
                "fault_temperature_c": cfg.fault_temperature_c,
            },
            "effective_joint_offsets_deg": dict(cfg.joint_offsets_deg),
            "effective_limits_deg": {k: list(v) for k, v in limits.items()},
        }
    )
    return cfg, meta


class RobotRegistry:
    """Discovers selectable robots/simulations and builds adapters/systems."""

    @staticmethod
    def discover(config: AppConfig | None = None) -> list[RobotDescriptor]:
        """Return descriptors for every known robot/simulation entry.

        Args:
            config: Optional application config used to list configured USB
                slots (``config.hardware.usb_robots``); discovery works without it.
        """
        from ..sim.menagerie import MENAGERIE_ROBOTS, is_model_available
        from ..sim.models import REMOVED_ROBOT_MODELS, ROBOT_MODELS
        from ..sim.scenes import list_scenes

        out: list[RobotDescriptor] = []
        has_mujoco = _has_module("mujoco")
        for model_name, model in ROBOT_MODELS.items():
            model_ok = has_mujoco
            model_reason = "" if has_mujoco else "MuJoCo is not installed (pip install mujoco)"
            if has_mujoco and model_name in MENAGERIE_ROBOTS:
                model_ok, model_reason = is_model_available(model_name)
            for spec in list_scenes():
                label_model = model.label + (" — approximation" if model.approximation else "")
                is_dual_scene = bool(getattr(spec, "dual", False))
                arm_tag = " [dual-arm: 2 robots]" if is_dual_scene else " [single-robot]"
                source_tag = " (MuJoCo Menagerie)" if model_name in MENAGERIE_ROBOTS else ""
                out.append(
                    RobotDescriptor(
                        robot_id=sim_robot_id(model_name, spec.name),
                        label=f"{label_model}{source_tag} — Simulation: {spec.label}{arm_tag}",
                        kind="simulation",
                        available=model_ok,
                        reason=model_reason,
                        description=(
                            f"{spec.description} Robot model: {model.description}"
                            + (
                                " Two mounted arms (left/right) share one physics world."
                                if is_dual_scene
                                else " Single mounted arm."
                            )
                        ),
                    )
                )
                if int(getattr(spec, "max_robots", 1)) >= 2 and not is_dual_scene:
                    out.append(
                        RobotDescriptor(
                            robot_id=f"{sim_robot_id(model_name, spec.name)}?robots=2",
                            label=f"{label_model}{source_tag} — Dual-arm Simulation: {spec.label}",
                            kind="simulation",
                            available=model_ok,
                            reason=model_reason,
                            description=(
                                f"{spec.description} Dual-arm scene with two coordinated robots "
                                "(namespaced left/right arms sharing one physics world)."
                            ),
                        )
                    )
        for removed_name, removed_reason in REMOVED_ROBOT_MODELS.items():
            for spec in list_scenes():
                out.append(
                    RobotDescriptor(
                        robot_id=sim_robot_id(removed_name, spec.name),
                        label=f"REMOVED / unsupported simulation model {removed_name} — {spec.label}",
                        kind="simulation",
                        available=False,
                        reason=removed_reason,
                        description=f"Removed placeholder model ({spec.description}). Use reBot Arm B601-RS with real model files.",
                    )
                )
        hw_available, hw_reason = _hardware_driver_status()
        out.append(
            RobotDescriptor(
                robot_id=HARDWARE_ID,
                label="ReBot Arm B601-RS — Physical (CAN)",
                kind="hardware",
                available=hw_available,
                reason=hw_reason,
                description=(
                    "Physical arm over SocketCAN via motorbridge (RobStride MIT mode). "
                    "Emergency stop disables torque: the arm falls. "
                    "Configure hardware.usb_robots for two simultaneous USB/CAN robots."
                ),
            )
        )
        # Configured USB/CAN robot slots (distinct device ports and namespaces).
        if config is not None:
            hw = config.hardware
            slots = list(hw.usb_robots or [])
            present_paths = {d.path for d in discover_usb_devices(hw.usb_discovery_paths)}
            multi_slots = len(slots) > 1
            store = CalibrationStore(config.data_path("calibration"))
            # A single configured robot uses the plain hardware id listed above.
            for i, slot in enumerate(slots if multi_slots else []):
                rtype = lerobot_type(slot.kind)
                label = LEROBOT_ROBOTS.get(rtype, LeRobotRobotSpec(rtype)).label if rtype else "ReBot B601-RS"
                port = resolve_port(slot)
                usable, reason = True, ""
                if slot.kind == B601_KIND and not _has_module("motorbridge"):
                    usable, reason = False, "motorbridge is not installed (pip install motorbridge)"
                elif slot.kind != B601_KIND and not rtype:
                    usable, reason = False, f"Unknown robot kind {slot.kind!r}."
                elif not port and (not rtype or needs_port(rtype)):
                    usable, reason = False, "no port configured for this robot"
                elif port not in present_paths and "/" in port and not Path(port).exists():
                    reason = f"{port} is not plugged in"
                else:
                    reason = store.status(slot)["message"]
                out.append(
                    RobotDescriptor(
                        robot_id=RobotRegistry._slot_robot_id(slot, multi=True),
                        label=f"{label} '{slot.name or slot.arm_id}' ({port or 'network'})",
                        kind="hardware",
                        available=usable,
                        reason=reason,
                        description=(
                            f"Configured robot {i + 1} of {len(slots)}; arm_id={slot.arm_id!r}, "
                            f"cameras={slot.camera_ids}."
                        ),
                    )
                )
        out.append(
            RobotDescriptor(
                robot_id=MOCK_ID,
                label="REMOVED / unsupported: ReBot Arm B601-RS — Mock (test double only)",
                kind="mock",
                available=False,
                reason=(
                    "removed from supported robots: a mocked/mismatched definition cannot satisfy strict "
                    "real-model/LeRobot parity; MockReBot remains a test double only"
                ),
                description="Removed placeholder/mock robot; not selectable. Tests may instantiate MockReBot directly.",
            )
        )
        for rtype, rspec in LEROBOT_ROBOTS.items():
            out.append(
                RobotDescriptor(
                    robot_id=LEROBOT_PREFIX + rtype,
                    label=f"{rspec.label} — Physical (LeRobot)",
                    kind="hardware",
                    available=False,
                    reason=rspec.note
                    if not rspec.supported
                    else "Add it under Robots, with its port or address, to use it.",
                    description=f"LeRobot type {rtype}.",
                )
            )
        return out

    @staticmethod
    def parity_report(config: AppConfig | None = None) -> dict[str, Any]:
        """Return the supported-robot model/config parity report.

        Only robots backed by real repository model files and strict LeRobot
        configuration parity (simulation == hardware) appear in
        ``supported``; removed/unsupported entries are listed explicitly.
        """
        from ..sim.models import REMOVED_ROBOT_MODELS, ROBOT_MODELS
        from .rebot_b601_config import parity_report as _b601_parity

        report = _b601_parity()
        removed = [
            {"kind": "simulation_model", "id": f"sim://{name}/<scene>", "reason": reason}
            for name, reason in REMOVED_ROBOT_MODELS.items()
        ]
        removed.append({"kind": "mock", "id": MOCK_ID, "reason": "test double only; removed from supported robots"})
        supported = []
        if report.get("ok") and "rebot_b601_rs" in ROBOT_MODELS:
            supported.append(
                {
                    "model": "rebot_b601_rs",
                    "formats": ["simulation", "hardware"],
                    "real_model_files": report["files"],
                    "lerobot_robot_type": report["lerobot_robot_type"],
                    "ok": True,
                }
            )
        from ..sim.menagerie import MENAGERIE_ROBOTS, local_model_dir, model_manifest

        for mid in sorted(MENAGERIE_ROBOTS):
            info = MENAGERIE_ROBOTS[mid]
            local = local_model_dir(mid)
            supported.append(
                {
                    "model": mid,
                    "label": info.label,
                    "formats": ["simulation"],
                    "source": "mujoco_menagerie",
                    "menagerie_repo_dir": info.repo_dir,
                    "entry_xml": info.entry_xml,
                    "available_locally": local is not None,
                    "local_dir": str(local) if local else "",
                    "real_model_files": model_manifest(local) if local else {},
                    "ok": True,
                }
            )
        return {
            "schema": "zion_agent.supported_robot_parity.v1",
            "ok": bool(report.get("ok")),
            "supported": supported,
            "removed": removed,
            "details": report,
        }

    @staticmethod
    def parse(robot_id: str) -> dict[str, Any]:
        """Parse a robot id into ``{"kind", "model", "scene"}`` (+ ``params`` when query).

        Unknown ids fall back to the default simulation scene (with ``kind="unknown"``)
        so a stale config never prevents the application from starting.  Hardware /
        simulation ids may carry query parameters (``?arm=left&port=can0``,
        ``?robots=2``); they are returned under ``params`` only when present.
        """
        rid = (robot_id or "").strip()
        if rid.startswith("sim://"):
            rest = rid[len("sim://") :]
            path, q = (rest.split("?", 1) + [""])[:2] if "?" in rest else (rest, "")
            # Optional namespace alias: sim://menagerie/<model_id>/<scene>
            if path.startswith("menagerie/"):
                sub = path[len("menagerie/") :]
                parts = sub.split("/", 1)
                model = parts[0] if parts and parts[0] else DEFAULT_SIM_MODEL
                scene = parts[1] if len(parts) > 1 else ""
            else:
                parts = path.split("/", 1)
                model = parts[0] if parts and parts[0] else DEFAULT_SIM_MODEL
                scene = parts[1] if len(parts) > 1 else ""
            out: dict[str, Any] = {"kind": "simulation", "model": model, "scene": scene, "raw": rid}
            if q:
                out["params"] = {k: v[-1] for k, v in parse_qs(q).items()}
            return out
        if rid == HARDWARE_ID:
            return {"kind": "hardware", "model": "rebot_b601_rs", "scene": "", "raw": rid}
        if rid.startswith(HARDWARE_ID + "?"):
            q = {k: v[-1] for k, v in parse_qs(urlsplit(rid).query).items()}
            return {"kind": "hardware", "model": q.get("model", "rebot_b601_rs"), "scene": "", "raw": rid, "params": q}
        if rid.startswith(LEROBOT_PREFIX):
            rest = rid[len(LEROBOT_PREFIX) :]
            path, q = (rest.split("?", 1) + [""])[:2] if "?" in rest else (rest, "")
            out2: dict[str, Any] = {"kind": "lerobot", "model": path, "scene": "", "raw": rid}
            if q:
                out2["params"] = {k: v[-1] for k, v in parse_qs(q).items()}
            return out2
        if rid == MOCK_ID:
            return {"kind": "mock", "model": "rebot_b601_rs", "scene": "", "raw": rid}
        return {"kind": "unknown", "model": "", "scene": "", "raw": rid}

    @staticmethod
    def _make_slot(
        port: str, arm_id: str, hw: HardwareConfig, *, params: dict[str, Any] | None = None, kind: str = "rebot_b601_rs"
    ) -> RobotSlotConfig:
        params = params or {}
        return RobotSlotConfig(
            arm_id=str(params.get("arm") or arm_id),
            kind=str(params.get("kind") or kind),
            port=str(params.get("port") or port),
            device_id=str(params.get("device_id", "")),
            camera_ids=[],
            calibration={},
            safety={
                "max_velocity_deg_s": hw.rebot_max_velocity_deg_s,
                "max_gripper_velocity_deg_s": hw.rebot_max_gripper_velocity_deg_s,
            },
            name=str(params.get("name", "")),
        )

    @staticmethod
    def _slot_robot_id(slot: RobotSlotConfig, *, multi: bool) -> str:
        """Canonical adapter robot id for one configured slot (compatible with sibling branch)."""
        kind = str(slot.kind or "rebot_b601_rs")
        if kind.startswith("lerobot/"):
            rtype = kind.split("/", 1)[1]
            return (
                f"{LEROBOT_PREFIX}{rtype}?arm={slot.arm_id}&port={slot.port}" if multi else f"{LEROBOT_PREFIX}{rtype}"
            )
        return f"{HARDWARE_ID}?arm={slot.arm_id}&port={slot.port}" if multi else HARDWARE_ID

    @staticmethod
    def _build_robot_for_slot(
        slot: RobotSlotConfig,
        hw: HardwareConfig,
        *,
        multi: bool,
        controller_factory: Any = None,
        mode_enum: Any = None,
        lerobot_worker: Any = None,
        config: AppConfig | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        config = config or AppConfig(hardware=hw)
        store = CalibrationStore(config.data_path("calibration"))
        rid = RobotRegistry._slot_robot_id(slot, multi=multi)
        rtype = lerobot_type(slot.kind)
        if rtype:
            return RobotRegistry._build_lerobot(slot, config, rid, store, lerobot_worker)
        if slot.kind != B601_KIND:
            raise RobotError("unsupported_robot", f"Unknown robot kind {slot.kind!r}.")
        record = store.load(slot)
        if record is not None and record.joint_offsets_deg:
            slot = RobotSlotConfig(**{**slot.to_dict(), "calibration": {"joint_offsets_deg": record.joint_offsets_deg}})
        cfg, meta = _hardware_config_from_slot(slot, hw)
        adapter = ReBotB601RSAdapter(
            cfg,
            controller_factory=controller_factory,
            mode_enum=mode_enum,
            robot_id=rid,
            require_calibration=lambda: store.require(slot),
        )
        # Per-arm post-construction parity gate: joint order/directions/frame
        # must match the canonical model or the arm is quarantined.
        info = adapter.get_info()
        lc = info.get("lerobot_config") or {}
        from .rebot_b601_config import JOINT_DIRECTIONS as _DIRS
        from .rebot_b601_config import JOINT_NAMES as _JN

        if info.get("joints") != list(_JN) or lc.get("joint_directions") != {j: float(_DIRS[j]) for j in _JN}:
            raise RobotError(
                "parity_quarantine",
                f"Arm {rid!r} quarantined after construction: joint order/directions mismatch.",
                {"arm_id": rid, "arm_quarantined": True, "joints": info.get("joints")},
            )
        meta["robot_id"] = rid
        return adapter, meta

    @staticmethod
    def _build_lerobot(
        slot: RobotSlotConfig, config: AppConfig, robot_id: str, store: CalibrationStore, worker: Any
    ) -> tuple[Any, dict[str, Any]]:
        hw = config.hardware
        if worker is None:
            from ..lerobot_bridge.client import shared_worker

            worker = shared_worker(config)
        configured = float((slot.safety or {}).get("max_velocity_deg_s") or hw.lerobot_max_velocity_deg_s)
        rtype = lerobot_type(slot.kind)
        spec = LEROBOT_ROBOTS.get(rtype, LeRobotRobotSpec(rtype))
        cfg = LeRobotAdapterConfig(
            robot_type=rtype,
            calibration_id=store.robot_id(slot),
            calibration_dir=str(store.folder(slot)),
            port=resolve_port(slot),
            arm_id=slot.arm_id,
            label=f"{spec.label} ({slot.name or slot.arm_id})",
            options=dict(slot.options),
            command_rate_hz=hw.lerobot_command_rate_hz,
            max_velocity_deg_s=min(hw.lerobot_max_velocity_deg_s, configured),
            max_gripper_velocity_percent_s=hw.lerobot_max_gripper_velocity_percent_s,
            position_tolerance_deg=hw.lerobot_position_tolerance_deg,
            joint_limits_deg={k: (float(v[0]), float(v[1])) for k, v in slot.limits_deg.items()},
            urdf_cache_dir=str(config.data_path("robot_models")),
            urdf_path=slot.urdf_path,
            urdf_tip=slot.urdf_tip,
            tool_offset_m=(slot.tool_offset_m[0], slot.tool_offset_m[1], slot.tool_offset_m[2]),
            model_confirmed=slot.model_confirmed,
            gripper_max_width_m=slot.gripper_max_width_m,
            start_pose_deg=dict(slot.start_pose_deg),
        )
        adapter = LeRobotAdapter(cfg, worker, robot_id=robot_id, require_calibration=lambda: store.require(slot))
        return adapter, {**slot.to_dict(), "port": cfg.port, "robot_id": robot_id}

    @staticmethod
    def create_system(
        robot_id: str,
        config: AppConfig,
        *,
        hardware_config: HardwareConfig | None = None,
        controller_factory: Any = None,
        mode_enum: Any = None,
        lerobot_worker: Any = None,
    ) -> tuple[RobotSystem, Any | None]:
        """Build a :class:`RobotSystem` plus optional shared engine.

        For ``hardware://rebot_b601_rs`` the roster comes from
        ``config.hardware.usb_robots`` (slots with distinct arm ids and
        ports; empty preserves the legacy single-port behaviour).  A single
        simulation robot shares the one ``MuJoCoEngine`` exactly as before.
        """
        info = RobotRegistry.parse(robot_id)
        kind = info["kind"]
        params = dict(info.get("params") or {})
        if kind == "simulation":
            from ..sim.engine import MuJoCoEngine
            from ..sim.models import DEFAULT_ROBOT_MODEL, ROBOT_MODELS, get_robot_model
            from ..sim.scenes import DEFAULT_SCENE, SCENES

            scene = info.get("scene") or DEFAULT_SCENE
            if scene not in SCENES:
                scene = DEFAULT_SCENE
            model = info.get("model") or DEFAULT_ROBOT_MODEL
            if model not in ROBOT_MODELS:
                from ..sim.models import REMOVED_ROBOT_MODELS

                if model in REMOVED_ROBOT_MODELS:
                    raise RobotError(
                        "unsupported_robot", f"Simulation model {model!r} was {REMOVED_ROBOT_MODELS[model]}"
                    )
                raise RobotError(
                    "unsupported_robot", f"Unknown simulation robot model {model!r}. Available: {sorted(ROBOT_MODELS)}"
                )
            if model == "rebot_b601_rs":
                from .rebot_b601_config import parity_report as _b601_parity

                static_parity = _b601_parity()
                if not static_parity.get("ok"):
                    raise RobotError(
                        "parity_quarantine",
                        "Simulation robot quarantined: URDF/MJCF/LeRobot static parity check failed: "
                        + "; ".join(static_parity.get("problems") or [])[:400],
                        {"quarantined": static_parity.get("problems") or []},
                    )
            try:
                get_robot_model(model)
            except KeyError as exc:
                raise RobotError("unsupported_robot", str(exc)) from exc
            spec = SCENES[scene]
            want_dual = params.get("robots") in ("2", "dual", "true", "True") or (
                bool(getattr(spec, "dual", False)) and params.get("robots") not in ("1", "single")
            )
            width, height = config.sim_resolution()
            if want_dual and int(getattr(spec, "max_robots", 1)) >= 2:
                mounts = (
                    spec.mounts(model)
                    if (spec.robot_mounts or spec.library_scene_id)
                    else [dict(m, model=model) for m in DEFAULT_DUAL_MOUNTS]
                )
                if len(mounts) < 2:
                    mounts = [dict(m, model=model) for m in DEFAULT_DUAL_MOUNTS[:2]]
                engine = MuJoCoEngine(
                    scene,
                    robot_model=model,
                    width=width,
                    height=height,
                    solver_iterations=config.sim.solver_iterations,
                    gravity_compensation=config.sim.gravity_compensation,
                    max_steps_per_call=config.sim.max_physics_steps_per_call,
                    robots=mounts,
                )
                robots: list[tuple[str, Any]] = []
                for m in mounts:
                    arm = str(m["name"])
                    rid = f"{sim_robot_id(model, scene)}?arm={arm}"
                    robots.append((arm, SimRobot(engine, rid, engine.scene_spec.label, arm_id=arm, arm_label=arm)))
                system = RobotSystem(
                    robots,
                    engine=engine,
                    robot_id=f"{sim_robot_id(model, scene)}?robots=2",
                    label=f"{engine.scene_spec.label} — dual-arm simulation",
                )
                return system, engine
            mounts = spec.mounts(model)
            mount0 = mounts[0] if mounts else {"name": "main", "pos": [0.0, 0.0, 0.0], "yaw_deg": 0.0}
            engine = MuJoCoEngine(
                scene,
                robot_model=model,
                width=width,
                height=height,
                solver_iterations=config.sim.solver_iterations,
                gravity_compensation=config.sim.gravity_compensation,
                max_steps_per_call=config.sim.max_physics_steps_per_call,
                robots=[mount0],
            )
            arm_name = str(mount0.get("name", "main"))
            robot = SimRobot(engine, sim_robot_id(model, scene), engine.scene_spec.label, arm_id=arm_name)
            system = RobotSystem([(arm_name, robot)], engine=engine, robot_id=sim_robot_id(model, scene))
            return system, engine
        if kind == "lerobot":
            # One LeRobot arm, addressed directly; its settings come from the configured robot if there is one.
            params["kind"] = LEROBOT_KIND + str(info["model"])
            params.setdefault("arm", "main")
        if kind in ("hardware", "lerobot"):
            hw = hardware_config or config.hardware
            slots = list(hw.usb_robots or [])
            selected_arm = params.get("arm")
            selected_port = params.get("port")
            if selected_arm:
                match = [s for s in slots if s.arm_id == selected_arm]
                if match:
                    slots = match
                else:
                    slots = [
                        RobotSlotConfig(
                            arm_id=selected_arm,
                            port=selected_port or ("" if kind == "lerobot" else hw.rebot_port),
                            kind=params.get("kind", "rebot_b601_rs"),
                            camera_ids=list(hw.main_camera_ids or []),
                        )
                    ]
            elif not slots:
                slots = [
                    RobotSlotConfig(
                        arm_id="main",
                        port=selected_port or hw.rebot_port,
                        kind=params.get("kind", "rebot_b601_rs"),
                        camera_ids=list(hw.main_camera_ids or []),
                    )
                ]
            if len(slots) > hw.max_robots:
                raise ValueError(f"At most {hw.max_robots} robots are allowed (hardware.max_robots); got {len(slots)}.")
            arm_ids = [str(s.arm_id or f"arm{i + 1}") for i, s in enumerate(slots)]
            if len(set(arm_ids)) != len(arm_ids):
                raise ValueError(f"Duplicate arm_id in hardware robot roster: {arm_ids}")
            ports = [resolve_port(s) for s in slots]
            on_port = [
                p for p, s in zip(ports, slots) if p or not lerobot_type(s.kind) or needs_port(lerobot_type(s.kind))
            ]
            if len(set(on_port)) != len(on_port) or any(not p for p in on_port):
                raise ValueError(f"Each hardware robot needs a distinct non-empty port; got {ports}")
            multi = len(slots) > 1
            robots: list[tuple[str, Any]] = []
            metas: list[dict[str, Any]] = []
            for slot, arm in zip(slots, arm_ids):
                slot = RobotSlotConfig(**{**slot.to_dict(), "arm_id": arm})
                adapter, meta = RobotRegistry._build_robot_for_slot(
                    slot,
                    hw,
                    multi=multi,
                    controller_factory=controller_factory,
                    mode_enum=mode_enum,
                    lerobot_worker=lerobot_worker,
                    config=config,
                )
                robots.append((arm, adapter))
                metas.append(meta)
            system = RobotSystem(
                robots,
                engine=None,
                robot_id=(f"{HARDWARE_ID}?robots={len(slots)}" if multi else HARDWARE_ID),
                label=(f"{len(slots)} connected robots" if multi else metas[0].get("name") or "Single hardware robot"),
                hardware_slots=metas,
            )
            return system, None
        if kind == "mock":
            raise RobotError(
                "unsupported_robot",
                "mock://rebot_b601_rs was removed from supported robots (mismatched mock definition). "
                "Use the real reBot_b601_rs simulation/hardware adapter.",
            )
        # Unknown/stale id: reject explicitly instead of silently substituting
        # a different robot/model (prevents stale placeholder configs running).
        raise RobotError(
            "unsupported_robot",
            f"Unknown or removed robot id {robot_id!r}. Supported: sim://rebot_b601_rs/<scene> "
            "and hardware://rebot_b601_rs.",
        )

    @staticmethod
    def create(
        robot_id: str,
        config: AppConfig,
        *,
        hardware_config: HardwareConfig | None = None,
        controller_factory: Any = None,
        mode_enum: Any = None,
        lerobot_worker: Any = None,
    ) -> tuple[Any, Any | None]:
        """Instantiate the primary adapter for ``robot_id`` without connecting.

        Returns:
            ``(robot, engine)`` where ``engine`` is the shared
            :class:`MuJoCoEngine` for simulation robots and ``None`` otherwise.
            Use :meth:`create_system` to obtain every arm.
        """
        system, engine = RobotRegistry.create_system(
            robot_id,
            config,
            hardware_config=hardware_config,
            controller_factory=controller_factory,
            mode_enum=mode_enum,
            lerobot_worker=lerobot_worker,
        )
        return system.primary, engine
