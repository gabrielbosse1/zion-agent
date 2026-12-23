"""Configuration model, operating-mode presets and YAML persistence.

All tunables of the harness live in :class:`AppConfig`.  The configuration is a
plain dataclass tree so it can be serialised to YAML, diffed and inspected.
Operating modes (``lightweight``, ``normal``, ``remote``) only change presets
(camera resolution, FPS, queue sizes, default AI backends); they never change
the tool or robot interfaces.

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
        ui_preview_fps: Refresh rate of the camera preview in the UI.
        ui_preview_width: Width in pixels of the UI preview (aspect preserving).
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
    ui_preview_fps: float
    ui_preview_width: int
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
        ui_preview_fps=4.0,
        ui_preview_width=320,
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
        ui_preview_fps=8.0,
        ui_preview_width=480,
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
        ui_preview_fps=6.0,
        ui_preview_width=400,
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

    data_dir: str = "data"
    config_file: str = "data/config.yaml"


@dataclass
class SimConfig:
    """Simulation defaults.  Resolution follows the active mode unless overridden."""

    scene: str = "sorting"
    render_width: int = 0  # 0 => use mode preset
    render_height: int = 0  # 0 => use mode preset
    solver_iterations: int = 50
    gravity_compensation: bool = True
    max_physics_steps_per_call: int = 20000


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
    name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HardwareConfig:
    """Physical robot adapter settings and the list of connected robots."""

    max_robots: int = 16

    rebot_port: str = "can0"
    rebot_command_rate_hz: float = 100.0
    rebot_max_velocity_deg_s: float = 40.0
    rebot_max_gripper_velocity_deg_s: float = 120.0
    rebot_disable_torque_on_disconnect: bool = True
    rebot_fault_temperature_c: float = 95.0
    lerobot_command_rate_hz: float = 50.0
    lerobot_max_velocity_deg_s: float = 40.0
    lerobot_max_gripper_velocity_percent_s: float = 100.0
    # Connected robots.  When empty,
    # hardware://rebot_b601_rs uses the legacy single-port fields above.
    usb_robots: list[RobotSlotConfig] = field(default_factory=list)
    # Cameras associated with the legacy single hardware robot.
    main_camera_ids: list[str] = field(default_factory=list)
    # Enumerate serial/CAN/USB devices for diagnostics/discovery (injectable in tests).
    usb_discovery_paths: list[str] = field(default_factory=list)


@dataclass
class LeRobotConfig:
    """The separate Python environment LeRobot runs in.

    Attributes:
        python: Python of that environment; empty looks for ``.venv-lerobot``.
        min_free_memory_mb: Refuse to start LeRobot with less memory available.
        start_timeout_s: Time allowed for LeRobot to load.
        call_timeout_s: Time allowed for one robot command.
        idle_stop_s: Stop LeRobot after this long without robots, to free memory; 0 keeps it.
        trust_simulation_code: Allow benchmarks whose simulation is program code from the Hub.
    """

    python: str = ""
    min_free_memory_mb: int = 1000
    start_timeout_s: float = 60.0
    call_timeout_s: float = 10.0
    idle_stop_s: float = 300.0
    trust_simulation_code: bool = False


@dataclass
class SafetyConfig:
    """Motion safety gates shared by tool calls and adapters.

    Attributes:
        check_collisions: Validate collision state along planned motions when the
            robot provides a real collision model (simulation).  Robots without a
            model report ``supported=False`` and are gated by
            ``require_collision_model_for_cartesian``.
        collision_margin_m: Desired clearance for proximity warnings.
        max_joint_travel_deg: Maximum per-joint travel allowed for one
            IK/Cartesian command before refusing as unsafe (``unsafe_motion``).
        min_limit_margin_deg: Joint-limit margin required for IK solutions.
        max_velocity_deg_s / max_acceleration_deg_s2: Default limits used when
            validating trajectories and deriving automatic motion durations.
        require_collision_model_for_cartesian: Refuse Cartesian/IK moves on
            hardware adapters that have no geometric collision model.
        table_safety_z_m: Minimum TCP height used by relative moves / checks.
        verified_force_margin: Verifiers reject a run whose peak force exceeds the
            object's limit times this factor. It absorbs sensor filtering, not damage.
    """

    check_collisions: bool = True
    collision_margin_m: float = 0.005
    max_joint_travel_deg: float = 270.0
    min_limit_margin_deg: float = 0.0
    max_velocity_deg_s: float = 60.0
    max_acceleration_deg_s2: float = 240.0
    require_collision_model_for_cartesian: bool = True
    table_safety_z_m: float = 0.105
    verified_force_margin: float = 1.15

    def __post_init__(self) -> None:
        if not 1.0 <= self.verified_force_margin <= 1.15:
            raise ValueError("safety.verified_force_margin must be between 1.0 and 1.15")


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
        type: ``realsense`` for the built-in driver, or a LeRobot camera type such as ``opencv`` or ``zmq``.
        options: Options of the LeRobot type, such as ``index_or_path`` or ``server_address``.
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
    """Camera manager settings.

    Attributes:
        idle_close_s: Close a LeRobot camera after this long without a capture, to free USB bandwidth.
    """

    overrides: dict[str, CameraOverride] = field(default_factory=dict)
    realsense_enabled: bool = True
    idle_close_s: float = 30.0


@dataclass
class PerceptionConfig:
    """Segmentation provider settings.

    provider:
        ``auto``              remote if reachable, else local if it passes the
                              resource check, else ``unavailable`` (never
                              silently substituted with another model).
        ``remote``            SAM 3.1 on a remote / self-hosted server.
        ``local_transformers`` SAM 3.1 loaded in-process through transformers.
        ``local_subprocess``  SAM 3.1 in a separate ``.venv-ai`` server process
                              launched on localhost (memory can be reclaimed).
        ``fallback``          explicit, clearly-labelled classical colour/blob
                              segmenter.  NOT SAM 3.1.
        ``none``              segmentation disabled.
    """

    provider: str = "auto"
    remote_url: str = "http://127.0.0.1:8765"
    remote_timeout_s: float = 120.0
    local_model_dir: str = "models/sam3.1"
    local_subprocess: bool = True
    local_impl: str = "transformers"
    # float32 is the usable CPU dtype: measured ~110 s per prompt on the 8 GB target. bfloat16 is
    # pathologically slow on CPUs without AVX-512 BF16 (first forward pass > 14 min on the target).
    local_dtype: str = "float32"
    local_device: str = "auto"  # auto | cuda | cpu (auto selects GPU when available)
    local_num_threads: int = 0  # 0 => auto
    min_free_ram_mb: int = 2500
    required_free_ram_mb: int = 3800  # measured local peak RSS ~3.7 GB + runtime margin
    allow_low_memory: bool = False
    box_threshold: float = 0.5
    mask_threshold: float = 0.5
    max_masks: int = 8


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
        remote_url / remote_timeout_s: The policy server and the time allowed for one prediction.
        load_timeout_s: Time allowed for downloading and loading a policy.
        max_duration_s: Time limit of one task, without loading.
        max_steps: Most actions in one task.
        chunk_size: Most actions to run from one prediction; 0 runs all the policy returns.
        control_fps: Actions per second for every policy; 0 uses each policy's own rate.
        required_free_ram_mb: Refuse to start LeRobot for a policy with less memory available.
        allow_low_memory: Load a policy even when it probably does not fit.
    """

    backend: str = "none"
    policies: list[PolicyProfile] = field(default_factory=list)
    policy: str = ""
    remote_url: str = "http://127.0.0.1:8766"
    remote_timeout_s: float = 120.0
    load_timeout_s: float = 900.0
    max_duration_s: float = 90.0
    max_steps: int = 1000
    chunk_size: int = 0
    control_fps: float = 0.0
    required_free_ram_mb: int = 1500
    allow_low_memory: bool = False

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
    """Reasoning-LLM provider settings.  Unused in Stage 1 (no LLM required)."""

    provider: str = "none"  # none | openai_compatible | anthropic | mock
    model: str = ""
    base_url: str = ""
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.2
    max_tokens: int = 2048
    context_window: int = 0  # 0 => unknown
    timeout_s: float = 60.0
    max_agent_iterations: int = 25


@dataclass
class VoiceConfig:
    """Wake-word and speech-to-text settings (optional, disabled by default)."""

    enabled: bool = False
    wake_word: str = "Dum-E"
    wake_aliases: list[str] = field(
        default_factory=lambda: ["dummy", "dum e", "dumme", "dum ee", "dumie", "dum-e", "dum e."]
    )
    sensitivity: float = 0.6  # transcript fuzzy-match threshold in [0, 1]
    backend: str = "auto"  # auto | openwakeword | porcupine | none
    openwakeword_model_path: str = ""
    porcupine_access_key_env: str = "PICOVOICE_ACCESS_KEY"
    stt_backend: str = "auto"  # auto | faster_whisper | none
    stt_model: str = "base"
    language: str = "en"  # "en" or "pt" (Brazilian Portuguese)
    input_device: str = ""


@dataclass
class ExecutionConfig:
    """Limits for Python code execution and tool calls."""

    python_timeout_s: float = 10.0
    python_memory_mb: int = 768
    python_max_output_chars: int = 8000
    tool_timeout_s: float = 30.0
    robot_motion_timeout_s: float = 20.0


@dataclass
class MemoryConfig:
    """Memory budgets (MiB) per subsystem and safety reserve for the OS."""

    system_reserve_mb: int = 700
    sim_budget_mb: int = 1500
    cameras_budget_mb: int = 300
    perception_budget_mb: int = 5000
    vla_budget_mb: int = 3500
    ui_budget_mb: int = 500


@dataclass
class RecordingConfig:
    """Dataset recording settings.

    ``record_frames``/``record_depth`` are global overrides for episode
    recording; the lightweight mode preset also defaults depth recording to
    off (the UI passes the preset-dependent flag when starting recording).

    Attributes:
        record_video: Record a video of every evaluated attempt.
        video_width: Width in pixels of these videos (960, 1280 or 1920). The height is 9/16 of it.
        video_fps: Pictures per second in these videos.
        video_cameras: How many robot cameras they show beside the scene, 0 to 3.
    """

    enabled: bool = False
    record_video: bool = False
    video_width: int = 1280
    video_fps: float = 5.0
    video_cameras: int = 2
    record_frames: bool = True
    record_depth: bool = False
    jpeg_quality: int = 85
    max_events_in_memory: int = 2000
    record_frames_every_n: int = 1

    def __post_init__(self) -> None:
        if self.video_width not in (960, 1280, 1920):
            raise ValueError("recording.video_width must be 960, 1280 or 1920")
        if not 1 <= self.video_fps <= 30:
            raise ValueError("recording.video_fps must be between 1 and 30")
        if not 0 <= self.video_cameras <= 3:
            raise ValueError("recording.video_cameras must be between 0 and 3")


@dataclass
class ContextConfig:
    """Long-horizon context compaction thresholds."""

    max_events_before_compaction: int = 200
    token_budget: int = 6000
    max_observations: int = 20
    max_tool_outputs: int = 20
    max_failures: int = 20
    max_decisions: int = 30
    keep_recent_events: int = 25


@dataclass
class UIConfig:
    """Desktop interface preferences.

    Attributes:
        theme: ``system`` (follow the computer), ``light`` or ``dark``.
        viewer_fps / viewer_width: Most pictures per second and width in pixels of the simulation view.
            It draws less often by itself when the computer is slow.
        camera_fps / camera_width: The same for each camera picture beside it.
        dataset_width: Width in pixels of each camera when a dataset is played. Smaller plays more smoothly.
        camera_parallel: Cameras read at the same time. More uses more USB bandwidth and memory.
        picture_history / step_history: How many of the agent's pictures and steps stay on the screen.
    """

    window_width: int = 1480
    window_height: int = 920
    theme: str = "system"
    viewer_fps: float = 10.0
    viewer_width: int = 800
    camera_fps: float = 4.0
    camera_width: int = 320
    dataset_width: int = 480
    camera_parallel: int = 2
    picture_history: int = 60
    step_history: int = 400

    def __post_init__(self) -> None:
        if self.theme not in ("system", "light", "dark"):
            raise ValueError("ui.theme must be system, light or dark")
        if not (0 < self.viewer_fps <= 60 and 0 < self.camera_fps <= 60):
            raise ValueError("Pictures per second must be above 0 and at most 60")
        if not 160 <= self.viewer_width <= 1920 or not all(
            80 <= width <= 1920 for width in (self.camera_width, self.dataset_width)
        ):
            raise ValueError("Picture widths must be 160 (viewer) or 80 (others) to 1920 pixels")
        if min(self.camera_parallel, self.picture_history, self.step_history) < 1:
            raise ValueError("camera_parallel, picture_history and step_history must be at least 1")


@dataclass
class AppConfig:
    """Root configuration object for the whole harness."""

    mode: str = DEFAULT_MODE
    robot: str = "sim://rebot_b601_rs/pick_place"
    storage: StorageConfig = field(default_factory=StorageConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    lerobot: LeRobotConfig = field(default_factory=LeRobotConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    cameras: CamerasConfig = field(default_factory=CamerasConfig)
    source_setup: SourceSetupConfig = field(default_factory=SourceSetupConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    vla: VLAConfig = field(default_factory=VLAConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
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
            "width": int((ov.width if ov else 0) or p.camera_width),
            "height": int((ov.height if ov else 0) or p.camera_height),
            "fps": float((ov.fps if ov else 0) or p.camera_fps),
            "depth": bool((ov.depth if ov else True) and p.depth_enabled),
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
        get_mode_preset(obj.mode)  # validate mode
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


def _fill_dataclass(dc_type: Any, data: dict[str, Any], *, strict: bool = False) -> Any:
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
            kwargs[f.name] = _fill_dataclass(ftype, value, strict=strict)
        else:
            kwargs[f.name] = _coerce_field(ftype, value, f.name)
            if strict and f.metadata.get("level") == "internal":
                default = getattr(dc_type(), f.name)
                if kwargs[f.name] != default:
                    raise ConfigError(f"{dc_type.__name__}.{f.name} is set by the pipeline and cannot be configured")
    try:
        return dc_type(**kwargs)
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
