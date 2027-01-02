"""Configuration model, operating-mode presets and YAML persistence.

All tunables of the harness live in :class:`AppConfig`.  The configuration is a
plain dataclass tree so it can be serialised to YAML, diffed and inspected.
Operating modes (``lightweight``, ``normal``, ``remote``) only change presets
(camera resolution, FPS, queue sizes, default AI backends); they never change
the tool or robot interfaces.

Every setting is described where it is defined (see :mod:`zion_agent.setting`); the settings screen is
built from these descriptions.

Precedence, lowest first: dataclass defaults, the YAML file, environment
variables such as ``ZION__TRAINING__SFT__MAX_STEPS=5``.

Failure behaviour: a malformed file or value raises :class:`ConfigError` with a
readable message.  Unknown keys are ignored in the application sections, so old
files keep working after upgrades, but rejected in ``training`` and in
environment variables, where a typo would silently waste a training run.
"""

from __future__ import annotations

import copy
import logging
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import yaml

from .setting import check_settings, setting
from .training.settings import TrainingConfig

logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """Raised when a configuration file cannot be read or validated."""


# --------------------------------------------------------------------------- #
# Operating modes
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ModePreset:
    """Resource profile selected by an operating mode.

    Attributes:
        name: Mode identifier.
        camera_width / camera_height: Default RGB capture resolution.
        camera_fps: Default capture rate (frames per second).
        depth_enabled: Whether depth capture is enabled by default.
        max_frame_queue: Bound of every in-memory frame queue.
        record_frames: Whether dataset recording stores RGB frames by default.
        record_depth: Whether dataset recording stores depth maps by default.
        description: Human readable summary shown in the UI.
    """

    name: str
    camera_width: int
    camera_height: int
    camera_fps: float
    depth_enabled: bool
    max_frame_queue: int
    record_frames: bool
    record_depth: bool
    description: str


MODE_PRESETS: dict[str, ModePreset] = {
    "lightweight": ModePreset(
        name="lightweight",
        camera_width=320,
        camera_height=240,
        camera_fps=8.0,
        depth_enabled=True,
        max_frame_queue=2,
        record_frames=True,
        record_depth=False,
        description=(
            "CPU-only, conservative camera resolution/FPS, no model loaded "
            "automatically, strict memory bounds. Default for 8 GB machines."
        ),
    ),
    "normal": ModePreset(
        name="normal",
        camera_width=640,
        camera_height=480,
        camera_fps=15.0,
        depth_enabled=True,
        max_frame_queue=4,
        record_frames=True,
        record_depth=True,
        description=(
            "Higher camera resolution and refresh rate, optional local model "
            "inference when resource checks pass. Intended for machines with "
            "more free RAM."
        ),
    ),
    "remote": ModePreset(
        name="remote",
        camera_width=640,
        camera_height=480,
        camera_fps=10.0,
        depth_enabled=True,
        max_frame_queue=3,
        record_frames=True,
        record_depth=True,
        description=(
            "Local UI, simulation, robot control, task management and logging; "
            "AI inference is delegated to optional remote servers."
        ),
    ),
}

DEFAULT_MODE = "lightweight"


def get_mode_preset(mode: str) -> ModePreset:
    """Return the preset for ``mode`` or raise :class:`ConfigError`."""
    try:
        return MODE_PRESETS[mode]
    except KeyError as exc:
        raise ConfigError(f"Unknown operating mode {mode!r}. Expected one of {sorted(MODE_PRESETS)}.") from exc


# --------------------------------------------------------------------------- #
# Configuration sections
# --------------------------------------------------------------------------- #


@dataclass
class StorageConfig:
    """Where persistent state lives (relative paths resolve to the project root)."""

    data_dir: str = setting(
        "data", "Data folder", "Recordings, videos and calibrations. Used at the next start.", level="developer"
    )
    config_file: str = setting("data/config.yaml", level="internal")


@dataclass
class SimConfig:
    """Simulation settings. They are used when a simulation starts."""

    render_width: int = setting(
        0, "Picture width", "0 uses the size of the performance mode.", low=0, high=1920, unit="px"
    )
    render_height: int = setting(
        0, "Picture height", "0 uses the size of the performance mode.", low=0, high=1080, unit="px"
    )
    gravity_compensation: bool = setting(
        True, "Hold the arm against gravity", "The real arms do this too. Without it the simulated arm sags."
    )
    solver_iterations: int = setting(
        50,
        "Solver iterations",
        "More makes contacts more exact and the simulation slower.",
        low=1,
        high=1000,
        level="developer",
    )
    max_physics_steps_per_call: int = setting(
        20000,
        "Most physics steps in one motion",
        "A motion that needs more is stopped.",
        low=100,
        high=1_000_000,
        level="developer",
    )


@dataclass
class RobotSlotConfig:
    """One physical robot of the setup, with its own port, calibration and limits.

    Attributes:
        arm_id: Stable namespace used in tool selectors (``robot="right"``);
            must be unique within the hardware roster.
        kind: ``rebot_b601_rs`` (driven directly over CAN) or ``lerobot/<type>``
            for any robot type of LeRobot, such as ``lerobot/so101_follower``.
        port: Device port (``can0`` for SocketCAN, ``/dev/ttyACM0`` or a
            ``/dev/serial/by-id/...`` path for USB serial adapters).
        device_id: Optional USB serial/by-id or CAN adapter serial used for
            discovery verification; recorded in telemetry/events.
        camera_ids: Cameras associated with this robot (independent mapping).
        calibration: Per-robot calibration values; for ReBot this is
            ``joint_offsets_deg`` mapping canonical joint -> zero offset in
            degrees (reported/commanded canonical = raw_canonical - offset).
        safety: Optional per-robot safety overrides. Values may only tighten
            the global adapter limits (``max_velocity_deg_s``,
            ``max_gripper_velocity_deg_s``, ``fault_temperature_c``,
            ``warn_temperature_c``). Attempts to loosen are clamped.
        options: Extra LeRobot options of this robot, such as ``side`` for an OpenArm.
        urdf_path: URDF to use instead of the one in the catalogue.
        urdf_tip: Link of that URDF that carries the tool.
        tool_offset_m: Tool point relative to the tool frame of the model, in metres.
        model_confirmed: A person compared the model with the real arm. Needed for Cartesian motion
            when no source documents that they match.
        gripper_max_width_m: Jaw gap when fully open; 0 when unknown.
        start_pose_deg: Pose a person puts the arm in before connecting. Only for joints whose motors
            report no position (degrees; the gripper in LeRobot's units).
        name: Optional human-readable label.
        max_velocity_deg_s: Alias for safety["max_velocity_deg_s"].
    """

    arm_id: str = "main"
    kind: str = "rebot_b601_rs"
    port: str = "can0"
    device_id: str = ""
    camera_ids: list[str] = field(default_factory=list)
    calibration: dict[str, float] = field(default_factory=dict)
    safety: dict[str, float] = field(default_factory=dict)
    limits_deg: dict[str, list[float]] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)
    urdf_path: str = ""
    urdf_tip: str = ""
    tool_offset_m: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    model_confirmed: bool = False
    gripper_max_width_m: float = 0.0
    start_pose_deg: dict[str, float] = field(default_factory=dict)
    name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HardwareConfig:
    """Limits of the physical robots and the list of connected ones. Used when a robot connects."""

    max_robots: int = setting(
        16, "Most robots", "The setup refuses to add more arms than this.", low=1, high=64, level="developer"
    )
    rebot_max_velocity_deg_s: float = setting(
        40.0, "ReBot: fastest joint", "The limits of one arm can only be lower.", low=1, high=360, unit="°/s"
    )
    rebot_max_gripper_velocity_deg_s: float = setting(
        120.0, "ReBot: fastest gripper", "Speed of the gripper's motor.", low=5, high=1000, unit="°/s"
    )
    rebot_fault_temperature_c: float = setting(
        95.0, "ReBot: stop when a motor is hotter than", "", low=40, high=145, unit="°C"
    )
    rebot_disable_torque_on_disconnect: bool = setting(
        True, "ReBot: switch the motors off when it disconnects", "The arm falls when its motors lose power."
    )
    rebot_command_rate_hz: float = setting(
        100.0, "ReBot: commands per second", "", low=10, high=500, unit="Hz", level="developer"
    )
    lerobot_max_velocity_deg_s: float = setting(
        40.0, "LeRobot robots: fastest joint", "The limits of one arm can only be lower.", low=1, high=360, unit="°/s"
    )
    lerobot_max_gripper_velocity_percent_s: float = setting(
        100.0, "LeRobot robots: fastest gripper", "Percent of its opening.", low=1, high=1000, unit="%/s"
    )
    lerobot_position_tolerance_deg: float = setting(
        3.0,
        "LeRobot robots: allowed position error",
        "A motion that ends further from its target is reported as not reached.",
        low=0.1,
        high=15,
        unit="°",
    )
    lerobot_command_rate_hz: float = setting(
        50.0, "LeRobot robots: commands per second", "", low=5, high=200, unit="Hz", level="developer"
    )
    # Set on the Robots screen. When the list is empty, hardware://rebot_b601_rs uses rebot_port.
    usb_robots: list[RobotSlotConfig] = field(default_factory=list, metadata={"level": "internal"})
    rebot_port: str = setting("can0", level="internal")
    main_camera_ids: list[str] = setting([], level="internal")
    # Enumerate serial/CAN/USB devices for diagnostics/discovery (injectable in tests).
    usb_discovery_paths: list[str] = setting([], level="internal")


@dataclass
class LeRobotConfig:
    """The separate Python environment LeRobot runs in."""

    python: str = setting("", "Python of LeRobot's environment", "Empty looks for .venv-lerobot in the project.")
    min_free_memory_mb: int = setting(
        1000, "Free memory needed to start", "LeRobot does not start with less.", low=0, high=256_000, unit="MB"
    )
    idle_stop_s: float = setting(
        300.0,
        "Stop after no robot was used for",
        "Frees memory. 0 keeps LeRobot running.",
        low=0,
        high=86_400,
        unit="s",
    )
    trust_simulation_code: bool = setting(
        False,
        "Allow simulations that are program code from the Hub",
        "Some benchmarks download and run code that other people wrote. Turn this on only for sources you trust.",
    )
    start_timeout_s: float = setting(
        60.0, "Longest start", "Raise it on a slow computer.", low=5, high=1800, unit="s", level="developer"
    )
    call_timeout_s: float = setting(
        10.0, "Longest answer to a robot command", "", low=1, high=120, unit="s", level="developer"
    )


@dataclass
class SafetyConfig:
    """Motion safety gates shared by tool calls and adapters."""

    max_velocity_deg_s: float = setting(
        60.0,
        "Fastest joint in a planned motion",
        "A robot's own limit can be lower. The lowest one counts.",
        low=1,
        high=360,
        unit="°/s",
    )
    max_acceleration_deg_s2: float = setting(240.0, "Strongest acceleration", "", low=10, high=5000, unit="°/s²")
    max_joint_travel_deg: float = setting(
        270.0,
        "Longest way of one joint in a motion",
        "A motion that turns a joint further is refused.",
        low=5,
        high=720,
        unit="°",
    )
    table_safety_z_m: float = setting(
        0.105,
        "Lowest height of the tool in relative moves",
        "Above the base of the robot.",
        low=-1,
        high=2,
        unit="m",
    )
    check_collisions: bool = setting(
        True, "Check planned motions for collisions", "Works when the robot has a collision model, as simulations do."
    )
    require_collision_model_for_cartesian: bool = setting(
        False,
        "Refuse tool-point moves without a collision model",
        "Off by default: a physical robot without a collision model still moves, unchecked (collision_checked=false), "
        "so keep steps small and look after each one. Turn on to refuse Cartesian moves on such robots entirely.",
    )
    collision_margin_m: float = setting(0.005, "Distance that counts as too close", "", low=0, high=0.2, unit="m")
    min_limit_margin_deg: float = setting(0.0, "Distance to keep from the joint limits", "", low=0, high=45, unit="°")
    verified_force_margin: float = setting(
        1.15,
        "Force allowed by the checks",
        "A checked run fails when its peak force is above the object's limit times this. "
        "It allows for the filter of the sensor, not for damage.",
        low=1.0,
        high=1.15,
        level="developer",
    )
    max_contact_force_n: float = setting(
        25.0,
        "Strongest push of a force skill",
        "Skills such as plug_in and press_part stop above this force. A call can only ask for less.",
        low=1,
        high=60,
        unit="N",
    )


@dataclass
class CameraOverride:
    """Per-camera user settings (alias, association, explicit capture settings)."""

    alias: str = ""
    robot_id: str = ""
    enabled: bool = True
    width: int = 0  # 0 => use mode preset
    height: int = 0
    fps: float = 0.0  # 0 => use mode preset
    depth: bool = True
    placement: dict[str, Any] = field(default_factory=dict)  # result of cameras.placement.place_camera


@dataclass
class CameraSetupEntry:
    """One camera configured in the Connected Robot (USB) source setup.

    Attributes:
        name: Human-friendly camera name shown in the UI and used as alias.
        camera_id: User-assigned stable source id (e.g. ``realsense:123456`` or
            ``overhead_usb``).  Must be unique within the setup.
        serial: Optional hardware serial number used to bind the RealSense
            device; when empty it is parsed from ``camera_id`` if present.
        enabled: Whether the camera is exposed to tools/views.
        type: ``realsense``, ``usb`` (webcams and capture cards) or ``stream`` (network cameras) for the
            built-in drivers, or a LeRobot camera type such as ``zmq``.
        options: Options of the type, such as ``device``, ``address`` or LeRobot's ``server_address``.
        depth: Whether depth capture is requested for this camera.
        width / height / fps: Explicit stream overrides (0 = mode preset).
    """

    name: str = ""
    camera_id: str = ""
    serial: str = ""
    robot_id: str = ""
    type: str = "realsense"
    options: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    depth: bool = True
    width: int = 0
    height: int = 0
    fps: float = 0.0


@dataclass
class SourceSetupConfig:
    """Persisted source/setup selection shown in the embedded setup panel.

    Attributes:
        configured: True after the user saved the setup panel at least once
            (the workspace is always visible; the panel is non-blocking).
        source: ``"simulation"`` or ``"usb"``.
        simulation_id: Unified robot id of the selected simulation scene.
        usb_robot_id: Hardware robot id used for the Connected Robot (USB) path.
        usb_cameras: Camera names and ids configured for the USB path.
    """

    configured: bool = False
    source: str = "simulation"
    simulation_id: str = "sim://rebot_b601_rs/pick_place"
    usb_robot_id: str = "hardware://rebot_b601_rs"
    usb_cameras: list[CameraSetupEntry] = field(default_factory=list)


@dataclass
class CamerasConfig:
    """Settings of all cameras. Each camera has its own on the Cameras screen."""

    width: int = setting(
        0,
        "Picture width",
        "For cameras without a size of their own. 0 uses the performance mode's.",
        low=0,
        high=4096,
        unit="px",
    )
    height: int = setting(0, "Picture height", "0 uses the performance mode's.", low=0, high=4096, unit="px")
    fps: float = setting(0.0, "Pictures per second", "0 uses the performance mode's.", low=0, high=240)
    capture_timeout_s: float = setting(
        2.0, "Longest wait for a picture", "Raise it for cameras on a slow network.", low=0.1, high=60, unit="s"
    )
    open_timeout_s: float = setting(
        20.0, "Longest wait for a camera to open", "", low=1, high=300, unit="s", level="developer"
    )
    idle_close_s: float = setting(
        30.0,
        "Close a camera after no use for",
        "Frees USB bandwidth, so more cameras fit on one computer. RealSense cameras stay open.",
        low=1,
        high=86_400,
        unit="s",
    )
    realsense_enabled: bool = setting(True, "Look for RealSense cameras")
    overrides: dict[str, CameraOverride] = field(default_factory=dict, metadata={"level": "internal"})


@dataclass
class PerceptionConfig:
    """How objects are found in pictures.

    ``auto`` uses SAM 3.1 only: a server if one answers, else this computer if the model fits, else an
    error. Another method is never used in its place.
    """

    provider: str = setting(
        "auto",
        "Where SAM 3.1 runs",
        "Automatic tries a server first and then this computer. It never uses another method.",
        choices={
            "auto": "Automatic",
            "remote": "On a server",
            "local_subprocess": "On this computer, in its own process",
            "local_transformers": "On this computer, inside the application",
            "none": "Off",
            "fallback": "Colours only, for tests (not SAM 3.1)",
            "mock": "Made-up results, for tests (not SAM 3.1)",
        },
    )
    remote_url: str = setting("http://127.0.0.1:8765", "Server address")
    remote_timeout_s: float = setting(120.0, "Longest answer of the server", "", low=1, high=3600, unit="s")
    box_threshold: float = setting(
        0.5, "Certainty needed for an object", "Lower finds more objects and more mistakes.", low=0, high=1
    )
    relaxed_box_threshold: float = setting(
        0.35,
        "Certainty for a second try",
        "Used once when nothing was found. Small connectors often need it. 1 never tries again.",
        low=0,
        high=1,
    )
    mask_threshold: float = setting(
        0.5, "Certainty needed for the outline", "Lower makes outlines larger.", low=0, high=1
    )
    max_masks: int = setting(8, "Most objects in one search", "", low=1, high=100)
    table_height_m: float = setting(
        0.10,
        "Height of the table",
        "Over the base of the robot. Cameras without depth need it to work out where objects are.",
        low=-1,
        high=2,
        unit="m",
    )
    pair_cameras: bool = setting(
        False,
        "Measure with two cameras",
        "Where depth is missing, a second camera with a known place is used without being asked for. It takes twice as long.",
    )
    track_distance_m: float = setting(
        0.18,
        "Farthest move that is still the same object",
        "Between two looks. A lower value keeps similar objects apart.",
        low=0.005,
        high=5,
        unit="m",
    )
    track_memory_s: float = setting(600.0, "Remember an object that is not seen for", "", low=1, high=86_400, unit="s")
    local_model_dir: str = setting("models/sam3.1", "Folder of the model on this computer")
    local_device: str = setting(
        "auto", "Processor", "", choices={"auto": "Automatic", "cuda": "Graphics card", "cpu": "CPU"}
    )
    # float32 is the usable CPU dtype: measured ~110 s per prompt on the 8 GB target. bfloat16 is
    # pathologically slow on CPUs without AVX-512 BF16 (first forward pass > 14 min on the target).
    local_dtype: str = setting(
        "float32",
        "Number format",
        "bfloat16 is very slow on most CPUs.",
        choices={"float32": "float32", "bfloat16": "bfloat16", "float16": "float16", "auto": "Automatic"},
        level="developer",
    )
    local_num_threads: int = setting(0, "CPU threads", "0 chooses by itself.", low=0, high=256, level="developer")
    local_timeout_s: float = setting(
        300.0, "Longest answer on this computer", "", low=10, high=7200, unit="s", level="developer"
    )
    # Measured local peak ~3.7 GB, plus a margin.
    required_free_ram_mb: int = setting(
        3800,
        "Free memory needed on this computer",
        "The model does not load with less.",
        low=0,
        high=256_000,
        unit="MB",
    )
    allow_low_memory: bool = setting(
        False, "Load it even when the memory is probably too small", "The computer can freeze."
    )


@dataclass
class PolicyProfile:
    """One learned policy and how it fits this setup.

    Attributes:
        name: Name used in the interface and by the language model.
        path: LeRobot policy on the Hub (``owner/name``) or a local folder.
        revision: Commit to use; empty takes the newest when it loads.
        description: What the policy can do. The language model reads this to decide when to use it.
        device: ``auto``, ``cpu`` or ``cuda``.
        arm: Arm the policy moves; empty when the joint names say so or there is only one.
        joints: Joints in the order of the policy's values, such as ``left.elbow_flex``. A leading minus
            reverses one. Empty uses the names in the policy's training data.
        cameras: Camera for each picture the policy needs. Empty matches them by name.
        units: ``robot`` (degrees, gripper as the robot reports it), ``gripper_percent`` (degrees, gripper
            0 to 100) or ``normalized`` (-100 to 100 of the calibrated range, gripper 0 to 100).
        control_fps: Actions per second; 0 uses the rate of the training data.
    """

    name: str = "default"
    path: str = ""
    revision: str = ""
    description: str = ""
    device: str = "auto"
    arm: str = ""
    joints: list[str] = field(default_factory=list)
    cameras: dict[str, str] = field(default_factory=dict)
    units: str = "robot"
    control_fps: float = 0.0

    def __post_init__(self) -> None:
        if self.units not in ("robot", "gripper_percent", "normalized"):
            raise ValueError(f"Unknown policy units {self.units!r}: use robot, gripper_percent or normalized")
        if self.control_fps < 0:
            raise ValueError("control_fps must not be negative")


@dataclass
class VLAConfig:
    """Learned policies that move the robot by themselves.

    Attributes:
        backend: ``none`` (default: off), ``lerobot`` (this computer), ``remote`` (``scripts/vla_server.py`` on
            another one) or ``demonstration`` (a script that is not a learned policy).
        policies: The policies that can be used. One is loaded at a time.
        policy: Name of the selected one; empty takes the first.
        remote_url: The policy server.
    """

    backend: str = setting("none", level="internal")
    policies: list[PolicyProfile] = field(default_factory=list, metadata={"level": "internal"})
    policy: str = setting("", level="internal")
    remote_url: str = setting("http://127.0.0.1:8766", level="internal")
    max_duration_s: float = setting(
        90.0, "Longest task", "The policy is stopped after this. Loading does not count.", low=1, high=1800, unit="s"
    )
    max_steps: int = setting(1000, "Most actions in one task", "", low=1, high=100_000)
    control_fps: float = setting(
        0.0, "Actions per second", "0 uses the rate each policy was trained with.", low=0, high=200
    )
    chunk_size: int = setting(
        0,
        "Actions to run from one prediction",
        "Fewer reacts sooner and needs a faster computer. 0 runs all of them.",
        low=0,
        high=1000,
    )
    remote_timeout_s: float = setting(120.0, "Longest answer of the policy server", "", low=1, high=3600, unit="s")
    load_timeout_s: float = setting(
        900.0, "Longest load", "Includes the download of a new policy.", low=10, high=86_400, unit="s"
    )
    required_free_ram_mb: int = setting(
        1500, "Free memory needed", "A policy does not load with less.", low=0, high=256_000, unit="MB"
    )
    allow_low_memory: bool = setting(
        False, "Load a policy even when the memory is probably too small", "The computer can freeze."
    )

    def __post_init__(self) -> None:
        if self.backend == "local":  # its name before every LeRobot policy was supported
            self.backend = "lerobot"
        names = [p.name for p in self.policies]
        if len(set(names)) != len(names):
            raise ValueError("Two policies have the same name")

    def active_policy(self) -> PolicyProfile:
        """The selected policy; one without a path when none is configured."""
        return next((p for p in self.policies if p.name == self.policy), None) or next(
            iter(self.policies), PolicyProfile()
        )


@dataclass
class LLMConfig:
    """The language model that decides what the robot does."""

    provider: str = setting(
        "none",
        "Service",
        "Ollama, vLLM, LM Studio and most services speak the OpenAI format.",
        choices={
            "none": "None",
            "openai_compatible": "OpenAI format",
            "anthropic": "Anthropic",
            "opencode": "opencode on this computer",
            "mock": "Fixed answers, for tests",
        },
    )
    model: str = setting("", "Model", "Its name at the service, such as qwen3.5:9b. For opencode, ollama/qwen3.5:9b.")
    base_url: str = setting(
        "",
        "Address",
        "Empty uses the service's own, or starts opencode's server. Ollama is http://127.0.0.1:11434/v1.",
    )
    api_key_env: str = setting(
        "OPENAI_API_KEY",
        "Environment variable with the key",
        "The name of the variable, never the key itself. The key is not saved. opencode uses its own sign-ins.",
    )
    temperature: float = setting(
        0.2, "Temperature", "0 always gives the most likely answer. opencode decides this itself.", low=0, high=2
    )
    max_tokens: int = setting(
        2048, "Longest answer", "opencode decides this itself.", low=16, high=200_000, unit="tokens"
    )
    context_window: int = setting(
        0,
        "Memory of the model",
        "Shown on the Activity screen. 0 means unknown.",
        low=0,
        high=10_000_000,
        unit="tokens",
    )
    timeout_s: float = setting(60.0, "Longest wait for an answer", "", low=1, high=3600, unit="s")
    enable_thinking: bool = setting(
        True,
        "Thinking",
        "Chat-template thinking switch, sent to Qwen servers as chat_template_kwargs. Thinking is "
        "always on: the trained policy plans inside its <think> block, so deployment asks the "
        "server for the same rendering it was trained with.",
    )
    max_agent_iterations: int = setting(25, "Most turns in one task", "The agent stops after this.", low=1, high=1000)
    max_images_per_turn: int = setting(
        4, "Most pictures in one turn", "More show the model more and cost more.", low=0, high=32
    )


@dataclass
class VoiceConfig:
    """Wake word and speech to text (off by default)."""

    enabled: bool = setting(False, "Listen for spoken tasks")
    wake_word: str = setting("Dum-E", "Wake word")
    wake_aliases: list[str] = setting(
        ["dummy", "dum e", "dumme", "dum ee", "dumie", "dum-e", "dum e."],
        "Other spellings of the wake word",
        "What the speech recognition may write instead, separated by commas.",
    )
    sensitivity: float = setting(
        0.6, "How close it must sound", "Lower reacts more often, also by mistake.", low=0, high=1
    )
    language: str = setting("en", "Language", "", choices={"en": "English", "pt": "Portuguese (Brazil)"})
    input_device: str = setting("", "Microphone", "Empty uses the computer's default.")
    backend: str = setting(
        "auto",
        "Wake word program",
        "",
        choices={
            "auto": "Automatic",
            "openwakeword": "openWakeWord",
            "porcupine": "Porcupine",
            "none": "Off",
        },
        level="developer",
    )
    openwakeword_model_path: str = setting("", "openWakeWord model file", level="developer")
    porcupine_access_key_env: str = setting(
        "PICOVOICE_ACCESS_KEY",
        "Environment variable with the Porcupine key",
        "The name of the variable, never the key itself.",
        level="developer",
    )
    stt_backend: str = setting(
        "auto",
        "Speech recognition",
        "",
        choices={"auto": "Automatic", "faster_whisper": "faster-whisper", "none": "Off"},
        level="developer",
    )
    stt_model: str = setting(
        "base", "Speech recognition model", "tiny, base, small, medium or large-v3.", level="developer"
    )


@dataclass
class ExecutionConfig:
    """Limits of scripts and motions."""

    robot_motion_timeout_s: float = setting(20.0, "Longest motion", "", low=1, high=600, unit="s")
    python_timeout_s: float = setting(10.0, "Longest script", "", low=0.5, high=300, unit="s")
    python_memory_mb: int = setting(768, "Memory of a script", "", low=64, high=65_536, unit="MB")
    python_max_output_chars: int = setting(
        8000, "Longest output of a script", "The rest is cut.", low=100, high=1_000_000, unit="characters"
    )


@dataclass
class TestingConfig:
    """Testing models, by hand or from another program."""

    __test__ = False  # not a test class, whatever pytest thinks of the name

    max_steps: int = setting(8, "Steps a model may take in a test", "", low=1, high=1000)
    api_port: int = setting(
        8770, "Port for test programs", "Only programs on this computer can connect.", low=1024, high=65_535
    )


@dataclass
class RecordingConfig:
    """What is saved while the robot works."""

    record_video: bool = setting(False, "Record a video of every evaluated attempt")
    video_width: int = setting(
        1280, "Video size", "", choices={960: "960 x 540", 1280: "1280 x 720", 1920: "1920 x 1080"}
    )
    video_fps: float = setting(5.0, "Pictures per second in videos", "", low=1, high=30)
    video_cameras: int = setting(2, "Robot cameras in videos", "Shown beside the scene.", low=0, high=3)
    record_frames: bool = setting(True, "Save camera pictures in episodes")
    record_depth: bool = setting(False, "Save depth in episodes", "Needs much more space.")
    record_frames_every_n: int = setting(1, "Save one picture out of", "", low=1, high=1000)
    jpeg_quality: int = setting(85, "Quality of saved pictures", "", low=30, high=100, unit="%")
    max_events_in_memory: int = setting(
        2000, "Events kept in memory", "All events are on the disk too.", low=100, high=1_000_000, level="developer"
    )


@dataclass
class ContextConfig:
    """What the agent still knows late in a long task."""

    max_events_before_compaction: int = setting(200, "Summarise after this many events", "", low=10, high=100_000)
    keep_recent_events: int = setting(25, "Newest events to keep in full", "", low=0, high=1000)
    max_prompt_chars: int = setting(
        12_000, "Longest summary for the model", "", low=500, high=1_000_000, unit="characters"
    )
    max_observations: int = setting(20, "Observations to keep", low=1, high=1000, level="developer")
    max_tool_outputs: int = setting(20, "Tool results to keep", low=1, high=1000, level="developer")
    max_failures: int = setting(20, "Failures to keep", low=1, high=1000, level="developer")
    max_decisions: int = setting(30, "Decisions to keep", low=1, high=1000, level="developer")


@dataclass
class UIConfig:
    """How the window looks and how often it draws."""

    theme: str = setting(
        "system",
        "Colours",
        "Used at the next start.",
        choices={"system": "As the computer", "light": "Light", "dark": "Dark"},
    )
    viewer_fps: float = setting(
        10.0,
        "Main picture: pictures per second",
        "It draws less often by itself when the computer is slow.",
        low=0.1,
        high=60,
    )
    viewer_width: int = setting(800, "Main picture: width", "", low=160, high=1920, unit="px")
    camera_fps: float = setting(4.0, "Camera pictures: pictures per second", "", low=0.1, high=60)
    camera_width: int = setting(320, "Camera pictures: width", "", low=80, high=1920, unit="px")
    camera_parallel: int = setting(
        2, "Cameras read at the same time", "More needs more USB bandwidth and memory.", low=1, high=32
    )
    dataset_width: int = setting(
        480, "Dataset pictures: width", "Smaller plays more smoothly.", low=80, high=1920, unit="px"
    )
    picture_history: int = setting(60, "Pictures of the agent to keep on the screen", "", low=1, high=1000)
    step_history: int = setting(400, "Steps of the agent to keep on the screen", "", low=1, high=10_000)
    window_width: int = setting(1480, "Window width at the start", "", low=1024, high=7680, unit="px")
    window_height: int = setting(920, "Window height at the start", "", low=700, high=4320, unit="px")


@dataclass
class AppConfig:
    """Root configuration object for the whole harness."""

    mode: str = setting(
        DEFAULT_MODE,
        "Performance mode",
        "Sets the size and rate of the camera pictures that have no setting of their own.",
        choices={
            "lightweight": "Light, for computers with 8 GB of memory",
            "normal": "Normal, with larger pictures",
            "remote": "Models on a server, with larger pictures",
        },
    )
    robot: str = setting("sim://rebot_b601_rs/pick_place", level="internal")
    storage: StorageConfig = field(default_factory=StorageConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    lerobot: LeRobotConfig = field(default_factory=LeRobotConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    cameras: CamerasConfig = field(default_factory=CamerasConfig)
    source_setup: SourceSetupConfig = field(default_factory=SourceSetupConfig, metadata={"level": "internal"})
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    vla: VLAConfig = field(default_factory=VLAConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    testing: TestingConfig = field(default_factory=TestingConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    # -- derived helpers ---------------------------------------------------- #

    @property
    def preset(self) -> ModePreset:
        """Active :class:`ModePreset` for :attr:`mode`."""
        return get_mode_preset(self.mode)

    def data_path(self, *parts: str) -> Path:
        """Resolve a path inside the configured data directory."""
        return Path(self.storage.data_dir, *parts)

    def sim_resolution(self) -> tuple[int, int]:
        """Return ``(width, height)`` used for simulation rendering."""
        p = self.preset
        return (
            int(self.sim.render_width or p.camera_width),
            int(self.sim.render_height or p.camera_height),
        )

    def camera_settings(self, camera_id: str) -> dict[str, Any]:
        """Effective capture settings for a camera (override merged over preset)."""
        p = self.preset
        ov = self.cameras.overrides.get(camera_id)
        return {
            "alias": ov.alias if ov else "",
            "robot_id": ov.robot_id if ov else "",
            "enabled": ov.enabled if ov else True,
            "width": int((ov.width if ov else 0) or self.cameras.width or p.camera_width),
            "height": int((ov.height if ov else 0) or self.cameras.height or p.camera_height),
            "fps": float((ov.fps if ov else 0) or self.cameras.fps or p.camera_fps),
            "depth": bool((ov.depth if ov else True) and p.depth_enabled),
            "placement": ov.placement if ov else {},
            "max_frame_queue": p.max_frame_queue,
        }

    def apply_mode_defaults(self) -> None:
        """Reset mode-dependent fields.

        Remote mode only switches the fallback perception provider; VLA remains
        disabled by default and is never auto-enabled by changing operating mode.
        """
        if self.mode == "remote":
            if self.perception.provider == "fallback":
                self.perception.provider = "remote"

    # -- serialisation ------------------------------------------------------ #

    def to_dict(self) -> dict[str, Any]:
        """Return a plain nested dict (YAML/JSON serialisable)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AppConfig":
        """Build a config from a nested dict, ignoring unknown keys."""
        if not data:
            return cls()
        if not isinstance(data, dict):
            raise ConfigError(f"Configuration root must be a mapping, got {type(data).__name__}")
        obj = _fill_dataclass(cls, data)
        return obj

    def copy(self) -> "AppConfig":
        """Return a deep copy."""
        return copy.deepcopy(self)


# --------------------------------------------------------------------------- #
# Dataclass (de)serialisation helpers
# --------------------------------------------------------------------------- #


def setting_level(section: Any, name: str) -> str:
    """Return ``user``, ``developer`` or ``internal`` for one field of a settings dataclass."""
    return next(f.metadata.get("level", "user") for f in fields(section) if f.name == name)


def _fill_dataclass(dc_type: Any, data: dict[str, Any], *, strict: bool = False, where: str = "configuration") -> Any:
    """Populate a (possibly nested) dataclass from a dict.

    ``strict`` rejects unknown keys and changed internal fields; it applies to ``training``.
    """
    kwargs: dict[str, Any] = {}
    strict = strict or dc_type is TrainingConfig
    if strict:
        known = {f.name: f for f in fields(dc_type)}
        unknown = sorted(set(data) - set(known))
        if unknown:
            raise ConfigError(f"Unknown setting(s) {unknown} in {dc_type.__name__}; known: {sorted(known)}")
    hints = get_type_hints(dc_type)
    for f in fields(dc_type):
        if f.name not in data:
            continue
        value = data[f.name]
        ftype = hints.get(f.name, f.type)
        if is_dataclass(ftype):
            if value is None:
                continue
            if not isinstance(value, dict):
                raise ConfigError(f"Section {f.name!r} must be a mapping")
            kwargs[f.name] = _fill_dataclass(ftype, value, strict=strict, where=f.name)
        else:
            kwargs[f.name] = _coerce_field(ftype, value, f.name)
            if strict and f.metadata.get("level") == "internal":
                default = getattr(dc_type(), f.name)
                if kwargs[f.name] != default:
                    raise ConfigError(f"{dc_type.__name__}.{f.name} is set by the pipeline and cannot be configured")
    try:
        section = dc_type(**kwargs)
        check_settings(section, where)
        return section
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def _apply_environment(raw: dict[str, Any], environ: Any) -> dict[str, Any]:
    """Overlay ``ZION__SECTION__FIELD=value`` variables; values are parsed as YAML."""
    raw = copy.deepcopy(raw)
    for variable in sorted(environ):
        if not variable.startswith("ZION__"):
            continue
        path = variable[len("ZION__") :].lower().split("__")
        section, node = AppConfig, raw
        for depth, name in enumerate(path):
            hints = get_type_hints(section) if is_dataclass(section) else {}
            if name not in hints:
                raise ConfigError(f"{variable} does not match any setting")
            section = hints[name]
            if depth == len(path) - 1:
                if is_dataclass(section):
                    raise ConfigError(f"{variable} names a section, not a setting")
                node[name] = yaml.safe_load(environ[variable])
            else:
                node = node.setdefault(name, {})
    return raw


def _coerce_field(field_type: Any, value: Any, name: str) -> Any:
    """Best-effort conversion of scalar/list/dict fields, with readable errors."""
    if value is None:
        return value
    origin = get_origin(field_type)
    args = get_args(field_type)
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"Field {name!r} must be a list")
        if args and is_dataclass(args[0]):
            out = []
            for i, item in enumerate(value):
                if not isinstance(item, dict):
                    raise ConfigError(f"Entry {name}[{i}] must be a mapping")
                out.append(_fill_dataclass(args[0], item))
            return out
        return list(value)
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"Field {name!r} must be a mapping")
        if args and is_dataclass(args[1]):
            entries = {}
            for k, v in value.items():
                if not isinstance(v, dict):
                    raise ConfigError(f"Entry {name}.{k} must be a mapping")
                entries[str(k)] = _fill_dataclass(args[1], v)
            return entries
        return dict(value)
    if field_type is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"Field {name!r} must be a boolean")
    if field_type is int:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"Field {name!r} must be an integer")
        return int(value)
    if field_type is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"Field {name!r} must be a number")
        return float(value)
    if field_type is str:
        return str(value)
    return value


# --------------------------------------------------------------------------- #
# File IO
# --------------------------------------------------------------------------- #


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load configuration from ``path``.

    If ``path`` is ``None`` or does not exist, defaults are used.  Environment
    overrides apply in every case.  A file that exists but cannot be parsed raises :class:`ConfigError`.
    """
    if path is None:
        default = AppConfig().storage.config_file
        path = Path(default)
    path = Path(path)
    raw: Any = {}
    if path.exists():
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception as exc:  # yaml.YAMLError, OSError, UnicodeDecodeError
            raise ConfigError(f"Could not read configuration {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Configuration root must be a mapping, got {type(raw).__name__}")
    return AppConfig.from_dict(_apply_environment(raw, os.environ))


def save_config(cfg: AppConfig, path: str | Path | None = None) -> Path:
    """Persist configuration to ``path`` (defaults to ``<data_dir>/config.yaml``).

    Creates parent directories.  Returns the path written.
    """
    path = Path(path) if path is not None else cfg.data_path("config.yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")
    tmp.replace(path)
    return path
