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

    dataset_dir: str = "runtime/dataset/sft"
    require_sam31: bool = True
    include_images: bool = False
    languages: list[str] = field(default_factory=lambda: ["en", "pt-BR"])
    variants_per_task: int = 4
    auxiliary_ratio: float = 0.15
    max_auxiliary: int = 400
    physical_rows_per_type: int = 12
    max_train_rows: int = developer(0)

    def __post_init__(self) -> None:
        _require(0.0 <= self.auxiliary_ratio < 1.0, "data.auxiliary_ratio must be in [0, 1)")


@dataclass
class EvalSettings(_Settings):
    """Held-out language and tool-call evaluation."""

    max_cases: int = 64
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
    token_env: str = developer("HF_TOKEN")


@dataclass
class SFTConfig(_Settings):
    """Stage 1: supervised fine-tuning on tool-call decisions."""

    max_steps: int = 60
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_ratio: float = 0.05
    # The longest of the 28 recorded trajectories has 20,211 tokens.
    max_length: int = 24576
    save_every: int = 15
    eval_every: int = 15
    log_every: int = 1
    regression_gate: bool = True
    # Problems only warn; the stage stops after this many bad checks in a row (0: never).
    stop_after_bad_checks: int = 20
    # A checkpoint folder whose weights a new run starts from, to go on learning with other examples.
    start_weights: str = ""
    adapter_mode: str = developer("lora")  # lora | qlora | full
    quantization: str = developer("none")
    gradient_checkpointing: bool = developer(True)
    include_images: bool = internal(False)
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
    max_eval_cases: int = internal(64)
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
    max_prompt_tokens: int = 24576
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
    replay_max_length: int = developer(24576)
    enable_thinking: bool = developer(False)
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
    max_eval_cases: int = internal(64)
    eval_max_new_tokens: int = internal(64)
    regression_thresholds: dict[str, float] = field(default_factory=dict, metadata={"level": "internal"})

    def __post_init__(self) -> None:
        _require(self.group_size >= 2, "grpo.group_size must be at least 2")
        _require(self.speed_time_scale_s > 0, "grpo.speed_time_scale_s must be above 0")
        shares = (self.clean_episodes, self.no_depth_episodes, self.some_depth_episodes)
        _require(
            min(shares) >= 0 and self.clean_episodes <= 1 and sum(shares[1:]) <= 1,
            "grpo.clean_episodes, no_depth_episodes and some_depth_episodes are shares between 0 and 1",
        )


@dataclass
class ToolRLConfig(GRPOConfig):
    """Stage 3: PPO on tool calls, where every turn is judged by a small critic.

    The settings of GRPO mean the same here, except ``group_size``: so many attempts, at different
    tasks, are played in one step.
    """

    learning_rate: float = 1e-5
    gamma: float = developer(0.99)
    gae_lambda: float = developer(0.95)
    critic_learning_rate: float = developer(1e-3)
    critic_epochs: int = developer(50)
    critic_memory_turns: int = developer(1024)
    # In the first steps only the critic learns.
    critic_warmup_steps: int = developer(2)

    def __post_init__(self) -> None:
        super().__post_init__()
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
    stages: list[str] = field(default_factory=lambda: ["sft", "grpo", "tool_rl"])
    model: ModelSettings = field(default_factory=ModelSettings)
    data: DataSettings = field(default_factory=DataSettings)
    sft: SFTConfig = field(default_factory=SFTConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    tool_rl: ToolRLConfig = field(default_factory=ToolRLConfig)
    eval: EvalSettings = field(default_factory=EvalSettings)
    checkpoint: CheckpointSettings = field(default_factory=CheckpointSettings)

    def __post_init__(self) -> None:
        _require(
            all(c.stop_after_bad_checks >= 0 for c in (self.sft, self.grpo, self.tool_rl)),
            "stop_after_bad_checks must not be negative",
        )
        order = [s for s in ("sft", "grpo", "tool_rl") if s in self.stages]
        _require(
            bool(self.stages) and self.stages == order,
            "stages must be a non-empty subset of sft, grpo, tool_rl in that order",
        )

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
