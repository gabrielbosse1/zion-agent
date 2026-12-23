"""Load Qwen3.5 with a LoRA adapter, refusing any other architecture."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import chunked_attention, gated_delta
from .lora_adapter import count_trainable, inject_lora, load_adapter_state_dict, unfreeze_all
from .settings import QWEN35_MODEL_ID, QWEN35_REVISION


class ModelDependencyError(Exception):
    """Explicit dependency/loading error (never silently falls back)."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


@dataclass
class LoadedQwen35:
    model: Any
    processor: Any
    tokenizer: Any
    model_id: str
    revision: str
    adapter_mode: str
    adapter_report: dict[str, Any] = field(default_factory=dict)
    dtype: str = ""
    device: str = ""
    quantization: str = "none"

    def summary(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "adapter_mode": self.adapter_mode,
            "adapter": self.adapter_report,
            "dtype": self.dtype,
            "device": self.device,
            "quantization": self.quantization,
            "trainable_parameters": count_trainable(self.model),
        }


def _resolve_dtype(torch: Any, name: str | None) -> Any:
    n = str(name or "auto").lower()
    if n in ("auto", ""):
        # A T4 has no bfloat16; in float16, for which the trainers scale the loss, it is about
        # twice as fast as in float32. On the CPU, float32 runs out of 12 GB in the first SFT step.
        if not torch.cuda.is_available():
            return torch.bfloat16
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    if n in ("bf16", "bfloat16"):
        return torch.bfloat16
    if n in ("fp16", "float16"):
        return torch.float16
    if n in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported dtype {name!r}")


def build_tiny_qwen35_model(*, vocab_size: int = 256, include_vision: bool = True) -> Any:
    """Create a tiny random Qwen3.5 architecture model for smoke tests (no weights)."""
    try:
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    except Exception as exc:
        raise ModelDependencyError(
            "transformers_missing_or_old",
            "Qwen3.5 classes require transformers>=5.27 (pip install -U transformers).",
        ) from exc
    text_cfg = dict(
        vocab_size=int(vocab_size),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    vision_cfg = dict(
        depth=1,
        hidden_size=16,
        num_heads=2,
        intermediate_size=32,
        out_hidden_size=32,
        patch_size=4,
        spatial_merge_size=2,
        temporal_patch_size=1,
        num_position_embeddings=16,
    )
    cfg = Qwen3_5Config(
        text_config=text_cfg,
        vision_config=vision_cfg,
        image_token_id=min(vocab_size - 6, 250),
        video_token_id=min(vocab_size - 5, 251),
        vision_start_token_id=min(vocab_size - 4, 252),
        vision_end_token_id=min(vocab_size - 3, 253),
    )
    return Qwen3_5ForConditionalGeneration(cfg)


def load_qwen35_model(
    model_id: str = QWEN35_MODEL_ID,
    revision: str | None = QWEN35_REVISION,
    *,
    adapter_mode: str = "lora",
    quantization: str = "none",
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.05,
    include_vision: bool = True,
    train_linear_attention: bool = True,
    dtype: str = "auto",
    device_map: str | None = "auto",
    local_files_only: bool = False,
    trust_remote_code: bool = False,
    use_kernels: bool = False,
    gradient_checkpointing: bool = True,
    lora_seed: int = 3407,
    existing_adapter_state: dict[str, Any] | None = None,
) -> LoadedQwen35:
    """Load Qwen3.5 with explicit quantization/adapter configuration.

    Raises:
        ModelDependencyError: for missing torch/transformers/bitsandbytes/peft or
            incompatible architecture/loading failures (never silent fallback).
    """
    try:
        import torch
    except Exception as exc:
        raise ModelDependencyError("torch_missing", "PyTorch is required (pip install torch).") from exc
    try:
        from transformers import AutoProcessor, AutoTokenizer

        try:
            from transformers import AutoModelForImageTextToText as _AutoModel
        except Exception:
            from transformers import AutoModelForVision2Seq as _AutoModel  # type: ignore
    except Exception as exc:
        raise ModelDependencyError(
            "transformers_missing",
            "transformers is required (pip install 'transformers>=5.27').",
        ) from exc
    if adapter_mode not in ("lora", "qlora", "full"):
        raise ValueError("adapter_mode must be lora, qlora or full")
    if quantization not in ("none", "4bit", "8bit"):
        raise ValueError("quantization must be none, 4bit or 8bit")
    if adapter_mode == "qlora" and quantization == "none":
        quantization = "4bit"
    if adapter_mode == "full" and quantization != "none":
        raise ModelDependencyError(
            "incompatible_config",
            "Full fine-tuning with bitsandbytes quantization is not supported; "
            "use adapter_mode='qlora' or quantization='none'.",
        )
    quant_config = None
    if quantization in ("4bit", "8bit"):
        try:
            from transformers import BitsAndBytesConfig
        except Exception as exc:
            raise ModelDependencyError(
                "bitsandbytes_missing", "4/8-bit quantization requires bitsandbytes (pip install bitsandbytes)."
            ) from exc
        try:
            import bitsandbytes  # noqa: F401
        except Exception as exc:
            raise ModelDependencyError(
                "bitsandbytes_missing",
                "bitsandbytes is required for QLoRA/4-bit loading (pip install bitsandbytes).",
            ) from exc
        compute_dtype = _resolve_dtype(torch, dtype)
        if quantization == "4bit":
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
        else:
            quant_config = BitsAndBytesConfig(load_in_8bit=True)

    kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": bool(trust_remote_code),
        "local_files_only": bool(local_files_only),
        # Hub kernelization (FLA/triton) is optional and fails on ROCm/CPU without
        # triton; the reference PyTorch implementation is used unless explicitly enabled.
        "use_kernels": bool(use_kernels),
    }
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
        if device_map:
            kwargs["device_map"] = device_map
    else:
        dt = _resolve_dtype(torch, dtype)
        # Transformers 5.x uses `dtype`; older accepts torch_dtype.
        kwargs["dtype"] = dt
        if device_map and str(device_map) != "none":
            kwargs["device_map"] = device_map
    if not use_kernels:
        gated_delta.install(small_card=chunked_attention.needed())
    try:
        model = _AutoModel.from_pretrained(model_id, **kwargs)
    except TypeError:
        # Compatibility with older transformers keyword name.
        if "dtype" in kwargs:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
            kwargs.pop("use_kernels", None)
            model = _AutoModel.from_pretrained(model_id, **kwargs)
        else:
            raise
    except Exception as exc:
        raise ModelDependencyError("model_load_failed", f"Failed to load {model_id}@{revision}: {exc}") from exc
    # Verify Qwen3.5 architecture compatibility explicitly.
    model_type = str(getattr(getattr(model, "config", None), "model_type", ""))
    archs = list(getattr(getattr(model, "config", None), "architectures", []) or [])
    if model_type != "qwen3_5" and "Qwen3_5" not in " ".join(archs):
        raise ModelDependencyError(
            "incompatible_architecture",
            f"Loaded model is {model_type!r} ({archs}); expected Qwen3.5 architecture. "
            "This pipeline verifies architecture compatibility instead of assuming generic support.",
        )
    if chunked_attention.needed():
        chunked_attention.install(model)
    try:
        processor = AutoProcessor.from_pretrained(
            model_id,
            revision=revision,
            trust_remote_code=bool(trust_remote_code),
            local_files_only=bool(local_files_only),
        )
        tokenizer = getattr(processor, "tokenizer", None)
    except Exception:
        processor = None
        tokenizer = None
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            revision=revision,
            trust_remote_code=bool(trust_remote_code),
            local_files_only=bool(local_files_only),
        )
        processor = tokenizer
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token = getattr(tokenizer, "eos_token", None) or tokenizer.pad_token

    report: dict[str, Any] = {}
    if adapter_mode in ("lora", "qlora"):
        model, lora_rep = inject_lora(
            model,
            rank=int(lora_rank),
            alpha=float(lora_alpha),
            dropout=float(lora_dropout),
            include_vision=bool(include_vision),
            train_linear_attention=bool(train_linear_attention),
            seed=int(lora_seed),
        )
        report = lora_rep.to_dict()
        if existing_adapter_state:
            restored = load_adapter_state_dict(model, existing_adapter_state)
            if 2 * restored != len(existing_adapter_state) or restored != len(lora_rep.adapted_modules):
                raise ModelDependencyError("adapter_mismatch", "The previous stage's adapter has other layers.")
    elif adapter_mode == "full":
        unfreeze_all(model)
        report = {
            "backend": "full",
            "trainable_parameters": count_trainable(model),
            "total_parameters": int(sum(p.numel() for p in model.parameters())),
        }
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        model.enable_input_require_grads()
    device = str(next(model.parameters()).device)
    return LoadedQwen35(
        model=model,
        processor=processor,
        tokenizer=tokenizer,
        model_id=model_id,
        revision=str(revision or ""),
        adapter_mode=adapter_mode,
        adapter_report=report,
        dtype=str(dtype),
        device=device,
        quantization=quantization,
    )
