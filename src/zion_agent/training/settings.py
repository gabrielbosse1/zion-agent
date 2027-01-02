"""Typed settings of the training pipeline, the ``training`` section of the configuration.

This module imports nothing heavy, so the application and its settings form can load it.
Every value has one definition here; ``configs/training.yaml`` only holds overrides.

Fields marked :func:`internal` are filled in by the pipeline (paths, seeds, adapter shape)
and are rejected in configuration files. Fields marked :func:`developer` need knowledge of
the algorithms; the settings form shows them separately. All others are user settings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

QWEN35_MODEL_ID = "Qwen/Qwen3.5-0.8B"
QWEN35_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


def internal(default: Any) -> Any:
    """Field computed by the pipeline."""
    return field(default=default, metadata={"level": "internal"})


def developer(default: Any) -> Any:
    """Field that only makes sense to someone changing the algorithms."""
    return field(default=default, metadata={"level": "developer"})


class _Settings:
    def to_dict(self) -> dict[str, Any]:
        """Return a plain nested dict."""
        return asdict(self)  # type: ignore[call-overload]


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


@dataclass
class ModelSettings(_Settings):
    """Base model and its LoRA adapter, shared by all stages."""

    model_id: str = QWEN35_MODEL_ID
    revision: str = QWEN35_REVISION
    # "auto" is bfloat16 on the CPU and where the GPU has it, float16 on others such as the T4.
    dtype: str = "auto"
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    include_vision: bool = developer(True)
    train_linear_attention: bool = developer(True)
    local_files_only: bool = developer(False)

    def __post_init__(self) -> None:
        _require(len(self.revision) == 40, "model.revision must be a full commit id, not a branch name")
        _require(self.lora_rank > 0, "model.lora_rank must be positive")


@dataclass
class DataSettings(_Settings):
    """Which samples are built from the reconstructed trajectories."""

    dataset_dir: str = "runtime/datasets/sft"
    require_sam31: bool = True
    include_images: bool = True
    languages: list[str] = field(default_factory=lambda: ["en", "pt-BR"])
    variants_per_task: int = 4
    auxiliary_ratio: float = 0.15
    max_auxiliary: int = 400
    physical_rows_per_type: int = 12
    max_train_rows: int = developer(0)
    # Prefer rows whose teacher followed the prompt's initial robot inspection when any exist.
    prefer_protocol_compliant: bool = True

    def __post_init__(self) -> None:
        _require(0.0 <= self.auxiliary_ratio < 1.0, "data.auxiliary_ratio must be in [0, 1)")


@dataclass
class EvalSettings(_Settings):
    """Held-out language and tool-call evaluation."""

    # Full default suite is 96 cases (90 physical held-out + 6 tool-selection).
    max_cases: int = 128
    max_new_tokens: int = 64
    baseline: bool = True
    regression_thresholds: dict[str, float] = field(default_factory=dict)


@dataclass
class CheckpointSettings(_Settings):
    """Where checkpoints go. The token is never part of the configuration."""

    hf_repo_id: str = ""
    private: bool = True
    keep_last: int = 3
    # "auto" continues the newest valid checkpoint, "none" starts fresh, and a reference
    # such as "grpo/step_000010" continues from exactly that one.
    resume: str = "auto"
    # Optional cross-run checkpoint folder or Hugging Face path loaded before the selected stage.
    initial_checkpoint: str = ""
    token_env: str = developer("HF_TOKEN")


@dataclass
class SFTConfig(_Settings):
    """Stage 1: supervised fine-tuning on tool-call decisions."""

    # One epoch of the current dataset is about 851 built samples (749 trajectory + 102 auxiliary)
    # / 4 samples per step = ~213 steps. Measured on a Colab T4: 120 steps took 4485 s
    # (37.4 s/step), so 220 steps is about two 70-75 min sessions.
    max_steps: int = 220
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_ratio: float = 0.05
    # Long-horizon targeted tasks can exceed 20k tokens; keep room for 20-30 calls.
    max_length: int = 40960
    save_every: int = 20
    eval_every: int = 40
    log_every: int = 1
    regression_gate: bool = True
    # Problems only warn; the stage stops after this many bad checks in a row (0: never).
    # With eval_every=40 over 220 steps this can stop after 3 failed evaluations.
    stop_after_bad_checks: int = 3
    # A checkpoint folder whose weights a new run starts from, to go on learning with other examples.
    start_weights: str = ""
    adapter_mode: str = developer("lora")  # lora | qlora | full
    quantization: str = developer("none")
    gradient_checkpointing: bool = developer(True)
    include_images: bool = internal(True)
    image_base_dir: str = internal("")
    output_dir: str = internal("outputs/training/sft")
    resume_from: str = internal("")
    seed: int = internal(3407)
    dtype: str = internal("auto")
    lora_rank: int = internal(16)
    lora_alpha: float = internal(32.0)
    lora_dropout: float = internal(0.05)
    include_vision: bool = internal(True)
    train_linear_attention: bool = internal(True)
    max_eval_cases: int = internal(128)
    eval_max_new_tokens: int = internal(64)
    regression_thresholds: dict[str, float] = field(default_factory=dict, metadata={"level": "internal"})


@dataclass
class GRPOConfig(_Settings):
    """Stage 2: online GRPO in the MuJoCo tool environment."""

    max_steps: int = 20
    group_size: int = 4
    tasks: list[str] = field(
        default_factory=lambda: [
            # Short ones first: reaching, pressing and pulling with one skill each.
            "reach_cube",
            "bench_stop_button",
            "table_button_press",
            "bench_drawer",
            "pick_place",
            "sorting",
            "upgrade_pc_cpu",
            "upgrade_eu_plug",
            "upgrade_net_patch",
            "flat_phone_grasp",
            "cable_slip_oily",
            "bench_plug",
        ]
    )
    robots: list[str] = field(default_factory=lambda: ["rebot_b601_rs"])
    languages: list[str] = field(default_factory=lambda: ["en", "pt-BR"])
    max_turns: int = 24
    play_together: bool = True  # the attempts of a step at the same time; same results, much faster
    max_new_tokens: int = 320
    # The full tool list of the deployed registry is estimated at 21k-25k tokens (not measured here); the prompt must fit with the
    # system prompt and the conversation. On a T4 the long prompt runs with gradient checkpointing and the
    # chunked loss (only the answer tokens get logits).
    max_prompt_tokens: int = 32768
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    temperature: float = 0.8
    top_p: float = 0.95
    save_every: int = 5
    eval_every: int = 5
    log_every: int = 1
    randomize_objects: bool = True
    regression_gate: bool = True
    # Problems only warn; the stage stops after this many bad checks in a row (0: never).
    stop_after_bad_checks: int = 20
    clip_eps: float = developer(0.2)
    kl_coef: float = developer(0.02)
    entropy_coef: float = developer(0.005)
    epochs_per_group: int = developer(2)
    replay_weight: float = developer(0.1)
    replay_every: int = developer(1)
    replay_max_length: int = developer(40960)
    enable_thinking: bool = developer(True)  # always on: the plan trains as the model's <think> text
    randomization_m: float = developer(0.015)
    # What differs between episodes, see training/variation.py. Shares of all episodes come first:
    # as recorded, no camera with depth, only some cameras with depth.
    clean_episodes: float = developer(0.25)
    no_depth_episodes: float = developer(0.15)
    some_depth_episodes: float = developer(0.25)
    cable_bend_deg: float = developer(6.0)
    start_noise_deg: float = developer(3.0)
    camera_shift_m: float = developer(0.02)
    camera_turn_deg: float = developer(1.5)
    camera_place_error_m: float = developer(0.003)
    # Simulated depth sensor error (see cameras/depth_error.py); 0 keeps rendered depth exact.
    depth_noise_m: float = developer(0.002)
    depth_scale_error: float = developer(0.005)
    depth_dropout: float = developer(0.02)
    # Degraded-capability randomization (see training/variation.py): shares of episodes where the
    # tools see no gripper force or no collision model, plus a biased/noisy force in the rest.
    # The reward still uses the true forces, so gentler handling wins in every mode.
    no_force_episodes: float = developer(0.20)
    no_collision_episodes: float = developer(0.25)
    force_offset_n: float = developer(1.0)
    force_noise_n: float = developer(0.5)
    render_width: int = developer(320)
    render_height: int = developer(240)
    max_kl_spike: float = developer(0.5)
    reward_weights: dict[str, float] = field(default_factory=dict, metadata={"level": "developer"})
    # Robot time at which the time half of the speed reward has fallen to 0.5 (an estimate).
    speed_time_scale_s: float = developer(60.0)
    output_dir: str = internal("outputs/training/grpo")
    resume_from: str = internal("")
    seed: int = internal(3407)
    dtype: str = internal("auto")
    lora_rank: int = internal(16)
    lora_alpha: float = internal(32.0)
    include_vision: bool = internal(True)
    train_linear_attention: bool = internal(True)
    # P0 fix: feed camera/overlay pixels to the RL policy (was hardcoded off in the render).
    include_images: bool = developer(True)
    max_images_per_turn: int = developer(4)
    # The same tool call this many times in a row ends the attempt: a collapse, not a plan.
    max_repeated_calls: int = developer(4)
    max_eval_cases: int = internal(128)
    eval_max_new_tokens: int = internal(64)
    regression_thresholds: dict[str, float] = field(default_factory=dict, metadata={"level": "internal"})

    def __post_init__(self) -> None:
        _require(self.group_size >= 2, "grpo.group_size must be at least 2")
        _require(self.speed_time_scale_s > 0, "grpo.speed_time_scale_s must be above 0")
        _require(self.max_images_per_turn >= 0, "grpo.max_images_per_turn must be >= 0")
        shares = (self.clean_episodes, self.no_depth_episodes, self.some_depth_episodes)
        _require(
            min(shares) >= 0 and self.clean_episodes <= 1 and sum(shares[1:]) <= 1,
            "grpo.clean_episodes, no_depth_episodes and some_depth_episodes are shares between 0 and 1",
        )


@dataclass
class RTPOConfig(_Settings):
    """Stage 2: Reasoning and Tool-Use Preference Optimization (offline DPO over decision points).

    RTPO compares an observation-conditioned tool decision against a worse alternative
    (wrong tool, wrong arguments, skipped inspection, redundant action, premature or false
    completion) using a frozen reference adapter. It uses only saved observations and
    preferences; it never runs SAM 3.1, MuJoCo rollouts or online rewards.
    """

    # Preference jsonl written by scripts/datasets.py or training/rtpo_data.py
    preferences_file: str = "runtime/datasets/rtpo/preferences.jsonl"
    # Shorter compact prompts make a step about 1.5x an SFT step; 120 steps is estimated at
    # two ~60 min sessions. No RTPO T4 timing has been measured yet.
    max_steps: int = 120
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_ratio: float = 0.05
    # The longest long-horizon reasoning rows are about 20k tokens before the RTPO turn.
    max_length: int = 40960
    save_every: int = 20
    eval_every: int = 40
    log_every: int = 1
    regression_gate: bool = True
    # eval_every=40 over 120 steps gives 3 evaluations; two bad checks in a row can stop.
    stop_after_bad_checks: int = 3
    # DPO temperature: beta = 0.1 is a good starting point for a 0.8B LoRA adapter.
    beta: float = 0.1
    label_smoothing: float = 0.0
    loss_type: str = "sigmoid"  # sigmoid | hinge
    # "process" weights each pair once by its failure category (PROCESS_WEIGHTS);
    # "uniform" gives every pair weight 1.0. Metadata weight is informational only.
    weighting: str = "process"
    # Regularise free-form plan/closing text less than the actual tool-call XML/arguments.
    plan_token_weight: float = 0.25
    # Freeze the reference to the adapter at stage start; "base" compares against base Qwen.
    reference: str = "frozen_adapter"
    # A compatible checkpoint folder (SFT or RTPO) to start from; empty starts from base Qwen
    # with a fresh adapter (explicitly allowed, reference then stays at the base distribution).
    start_weights: str = ""
    adapter_mode: str = developer("lora")  # lora | qlora
    quantization: str = developer("none")
    gradient_checkpointing: bool = developer(True)
    # Subtle RTPO negatives depend on the pictures; pair_sample forwards every prefix image.
    include_images: bool = developer(True)
    image_base_dir: str = internal("")
    output_dir: str = internal("outputs/training/rtpo")
    resume_from: str = internal("")
    seed: int = internal(3407)
    dtype: str = internal("auto")
    lora_rank: int = internal(16)
    lora_alpha: int = internal(32.0)
    lora_dropout: float = internal(0.05)
    include_vision: bool = internal(True)
    train_linear_attention: bool = internal(True)
    max_eval_cases: int = internal(128)
    eval_max_new_tokens: int = internal(64)
    regression_thresholds: dict[str, float] = field(default_factory=dict, metadata={"level": "internal"})

    def __post_init__(self) -> None:
        _require(float(self.beta) > 0.0, "rtpo.beta must be above 0")
        _require(self.loss_type in ("sigmoid", "hinge"), "rtpo.loss_type must be sigmoid or hinge")
        _require(self.weighting in ("process", "uniform"), "rtpo.weighting must be process or uniform")
        _require(0.0 <= float(self.plan_token_weight) <= 1.0, "rtpo.plan_token_weight must be in [0, 1]")
        _require(self.reference in ("frozen_adapter", "base"), "rtpo.reference must be frozen_adapter or base")
        _require(self.adapter_mode in ("lora", "qlora"), "rtpo.adapter_mode must be lora or qlora")


# All supported gripper arms (Menagerie parallel-jaw catalog plus the ReBot B601) train reaching.
# Tabletop pick/sort/connector practice uses the arms with a reachable tabletop workspace:
# low_cost_robot_arm and google_robot are reach-only (the latter is a fixed-base tall mount).
_GRIPPER_ARMS = (
    "rebot_b601_rs",
    "franka_emika_panda",
    "ufactory_xarm7",
    "robotstudio_so101",
    "low_cost_robot_arm",
    "agilex_piper",
    "arx_l5",
    "trossen_wx250s",
    "trossen_vx300s",
    "i2rt_yam",
    "google_robot",
)
_TABLETOP_ARMS = tuple(arm for arm in _GRIPPER_ARMS if arm not in ("low_cost_robot_arm", "google_robot"))
_CONNECTOR_ARMS = tuple(arm for arm in _TABLETOP_ARMS if arm != "robotstudio_so101")  # its port is out of reach
_REACH_ARMS = (
    *_GRIPPER_ARMS,
    "universal_robots_ur5e",
    "universal_robots_ur10e",
    "kuka_iiwa_14",
    "kinova_gen3",
    "ufactory_lite6",
    "unitree_z1",
    "fanuc_crx5ia",
    "flexiv_rizon4",
    "flexiv_rizon4s",
    "robotis_omy_3m",
    "seeed_rebot_devarm",
    "rethink_robotics_sawyer",
)


def _default_rl_envs() -> list[dict[str, Any]]:
    """Stage 3 practice across supported arms and reachable task combinations."""
    return [
        *({"task": "pick_place", "robot_model": arm} for arm in _TABLETOP_ARMS),
        *({"task": "sorting", "robot_model": arm} for arm in _TABLETOP_ARMS),
        *({"task": "connector_insert", "robot_model": arm} for arm in _CONNECTOR_ARMS),
        *({"task": "reach", "robot_model": arm} for arm in _REACH_ARMS),
    ]


def _default_rl_eval_envs() -> list[dict[str, Any]]:
    """Held-out Menagerie arms, never reusing the practice combination, on reachable reach tasks."""
    return [
        {"task": "reach", "robot_model": "trs_so_arm100"},
        {"task": "reach_sorting", "robot_model": "trs_so_arm100"},
        {"task": "reach", "robot_model": "dynamixel_2r"},
    ]


@dataclass
class GeneralRLConfig(_Settings):
    """Stage 3: PPO with discrete action bins in the RL environments."""

    # Two sessions of RL; doubled from 24576. No T4 RL timing has been measured yet.
    total_steps: int = 49152
    # Transitions per update, over all environments together.
    rollout_steps: int = 512
    num_envs: int = 16
    epochs: int = 2
    minibatch_size: int = 32
    learning_rate: float = 1e-4
    head_learning_rate: float = 2.5e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    # 0 uses each task's own horizon (reach 120; pick_place/connector 250; sorting 300).
    max_episode_steps: int = 0
    train_envs: list[dict[str, Any]] = field(default_factory=_default_rl_envs)
    eval_envs: list[dict[str, Any]] = field(default_factory=_default_rl_eval_envs)
    save_every: int = 8192
    eval_every: int = 16384
    # Per task, always the same ones.
    eval_episodes: int = 5
    log_every: int = 512
    regression_gate: bool = True
    # Problems only warn; the stage stops after this many bad checks in a row (0: never).
    # eval_every=16384 over 49152 steps gives 3 post-initial checks; two bad ones can stop.
    stop_after_bad_checks: int = 3
    gamma: float = developer(0.97)
    gae_lambda: float = developer(0.95)
    clip_eps: float = developer(0.2)
    entropy_coef: float = developer(0.01)
    # An update ends early once the policy has moved this far from the one that collected the data.
    target_kl: float = developer(0.05)
    value_coef: float = developer(0.5)
    # Pull towards the frozen starting action heads + adapter (SFT/RTPO), not the untrained heads.
    kl_coef: float = developer(0.02)
    replay_weight: float = developer(0.05)
    replay_every: int = developer(2)
    replay_max_length: int = developer(40960)
    # The heads read the state after this many of the model's layers (0: all), and only the last
    # ``train_layers`` of those learn. On a T4, 4 layers learned as well as 12 in half the time.
    policy_layers: int = developer(4)
    train_layers: int = developer(4)
    n_bins: int = developer(5)
    # "tcp_delta" moves the tool point; with "joint_delta" the policy must learn the arm's geometry too.
    action_mode: str = developer("tcp_delta")
    action_scale_m: float = developer(0.05)
    # The 0.1 s control step plus the task default reach horizon gives the controller time to arrive;
    # the older 0.02 s / 40-step setting reached only 7 of 20 targets in time.
    control_dt: float = developer(0.1)
    action_scale_deg: float = developer(8.0)
    env_processes: bool = developer(True)
    # Only in practice; the tests stay comparable. Goals and objects are seen this much out of place, as
    # a camera would measure them, and the reBot's joints start this far from their usual angles.
    position_error_m: float = developer(0.005)
    start_noise_deg: float = developer(5.0)
    max_kl_spike: float = developer(0.5)
    output_dir: str = internal("outputs/training/rl")
    resume_from: str = internal("")
    seed: int = internal(3407)
    dtype: str = internal("auto")
    lora_rank: int = internal(16)
    lora_alpha: float = internal(32.0)
    include_vision: bool = internal(True)
    train_linear_attention: bool = internal(True)
    max_eval_cases: int = internal(128)
    eval_max_new_tokens: int = internal(64)
    regression_thresholds: dict[str, float] = field(default_factory=dict, metadata={"level": "internal"})

    def __post_init__(self) -> None:
        for name in ("save_every", "eval_every"):
            _require(
                getattr(self, name) % self.rollout_steps == 0,
                f"rl.{name} must be a multiple of rl.rollout_steps, or it never triggers",
            )
        _require(
            self.num_envs >= 1 and self.rollout_steps % self.num_envs == 0,
            "rl.rollout_steps must be a multiple of rl.num_envs",
        )
        _require(self.policy_layers >= 0 and self.train_layers >= 1, "rl.train_layers must be positive")
        _require(self.max_episode_steps >= 0, "rl.max_episode_steps must be 0 (task default) or positive")


@dataclass
class ToolRLConfig(GRPOConfig):
    """Stage 3: PPO on tool calls through the real production harness.

    The model sees the same compact system prompt, policy tools and tool-result transcript as
    SFT/RTPO and acts only by calling tools. GRPO settings keep their meaning; ``group_size``
    attempts at different tasks are played per step and a small critic rewards individual turns.
    Camera pixels are fed to the policy the same way as GRPO (``include_images``, ``max_images_per_turn``).
    ``allow_training_rollouts`` is an explicit safety switch for this stage.
    """

    environment: str = "targeted"
    # Pick-and-place scenes plus precise cable plugging: the contact-rich skill the SAM 3.1
    # grounding and the gripper closure have to carry on a real robot.
    tasks: list[str] = field(
        default_factory=lambda: [
            "targeted_one_bin",
            "targeted_straight_drawer",
            "targeted_two_colours",
            "connector",
            "cable_routing_a",
            "bench_plug",
        ]
    )
    robot_model: str = "rebot_b601_rs"
    robots: list[str] = field(default_factory=lambda: ["franka_emika_panda", "robotstudio_so101", "trossen_wx250s"])
    # Deliberate Stage-3 budget (not GRPO's legacy 20): with a group of attempts per step and the
    # first steps training only the critic, 20 steps cannot change the policy. 80 steps at the
    # default group size is a small, observable run; raise it once the eval gates stay green.
    max_steps: int = 80
    max_turns: int = 30
    max_episodes: int = 20
    rollout_steps: int = 512
    max_tool_calls_per_turn: int = 4
    max_concurrent_envs: int = 1
    max_memory_mb: int = 4096
    allow_training_rollouts: bool = False
    trajectory_dir: str = "runtime/rl/episodes"
    benchmark_python: str = ""
    second_camera: bool = False
    stop_after_bad_checks: int = 3
    output_dir: str = internal("outputs/training/tool_rl")
    learning_rate: float = 1e-5
    gamma: float = developer(0.99)
    gae_lambda: float = developer(0.95)
    critic_learning_rate: float = developer(1e-3)
    critic_epochs: int = developer(50)
    critic_memory_turns: int = developer(1024)
    # In the first steps only the critic learns.
    critic_warmup_steps: int = developer(2)

    def __post_init__(self) -> None:
        if self.robot_model and self.robot_model != "rebot_b601_rs" and list(self.robots) == ["rebot_b601_rs"]:
            self.robots = [self.robot_model]
        super().__post_init__()
        _require(
            self.environment
            in ("targeted", "varied", "custom", "simulation", "metagen", "menagerie", "metaworld", "robocasa"),
            "rl_tool.environment is not supported",
        )
        _require(self.max_turns >= 1 and self.max_episodes >= 1, "rl_tool budgets must be positive")
        _require(self.max_concurrent_envs >= 1, "rl_tool.max_concurrent_envs must be at least 1")
        _require(bool(self.tasks), "rl_tool.tasks must not be empty")
        from .tasks_v2 import TASKS_V2

        unknown = [t for t in self.tasks if not t.startswith("targeted_") and t not in TASKS_V2]
        _require(not unknown, f"rl_tool.tasks has unknown task ids: {unknown}")
        _require(bool(self.robots), "rl_tool.robots must not be empty")
        _require(bool(self.languages), "rl_tool.languages must not be empty")
        _require(0 < self.gamma <= 1 and 0 <= self.gae_lambda <= 1, "tool_rl.gamma and gae_lambda are at most 1")
        _require(self.critic_epochs >= 1 and self.critic_memory_turns >= 1, "the critic needs something to learn")
        _require(
            0 <= self.critic_warmup_steps < self.max_steps,
            "tool_rl.critic_warmup_steps must be below tool_rl.max_steps, or the model never learns",
        )


@dataclass
class TrainingConfig(_Settings):
    """Everything one training run needs, apart from credentials."""

    run_name: str = "qwen35-robotics"
    seed: int = 3407
    output_dir: str = "outputs/training"
    stages: list[str] = field(default_factory=lambda: ["sft", "rtpo", "tool_rl"])
    model: ModelSettings = field(default_factory=ModelSettings)
    data: DataSettings = field(default_factory=DataSettings)
    sft: SFTConfig = field(default_factory=SFTConfig)
    rtpo: RTPOConfig = field(default_factory=RTPOConfig)
    # Legacy online GRPO stage kept for compatibility; new runs use rtpo.
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    rl: GeneralRLConfig = field(default_factory=GeneralRLConfig)
    rl_tool: ToolRLConfig = field(default_factory=ToolRLConfig)
    eval: EvalSettings = field(default_factory=EvalSettings)
    checkpoint: CheckpointSettings = field(default_factory=CheckpointSettings)

    def __post_init__(self) -> None:
        # One or two bad checks in a row can be eval noise on a small held-out set; stop only on three.
        _require(
            all(c.stop_after_bad_checks >= 3 for c in (self.sft, self.rtpo, self.grpo, self.rl, self.rl_tool)),
            "stop_after_bad_checks must be at least 3, so one noisy eval cannot end a run",
        )
        _require(not ("rtpo" in self.stages and "grpo" in self.stages), "choose either rtpo or legacy grpo, not both")
        order = [s for s in ("sft", "rtpo", "grpo", "tool_rl", "rl") if s in self.stages]
        if "grpo" in self.stages and "rtpo" not in self.stages:
            order = [s for s in ("sft", "grpo", "tool_rl", "rl") if s in self.stages]
        _require(
            bool(self.stages) and self.stages == order,
            "stages must be a non-empty ordered subset of sft, rtpo (or legacy grpo), tool_rl, rl in that order",
        )

    @property
    def tool_rl(self) -> ToolRLConfig:
        """Stage-3 tool-calling RL uses the ``rl_tool`` configuration section."""
        return self.rl_tool

    def stage(self, name: str, **run_values: Any) -> Any:
        """Return the settings of one stage with every internal field filled in."""
        source = getattr(self, name)
        shared = {
            **self.model.to_dict(),
            "seed": self.seed,
            "output_dir": f"{self.output_dir}/{name}",
            "regression_thresholds": self.eval.regression_thresholds,
            "max_eval_cases": self.eval.max_cases,
            "eval_max_new_tokens": self.eval.max_new_tokens,
            "include_images": self.data.include_images,
            **run_values,
        }
        # Every other field was validated when the configuration was loaded.
        known = {f.name for f in fields(source) if f.metadata.get("level") == "internal"}
        return type(source)(**{**source.to_dict(), **{k: v for k, v in shared.items() if k in known}})
