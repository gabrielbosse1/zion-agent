"""Stage 2 GRPO trainer for Qwen3.5 on real MuJoCo tool-use tasks.

Each rollout runs through the production ``ToolTaskEnvironment`` (which wraps
``HarnessApp -> POVSession -> ToolRegistry``), so the policy only interacts via
the same model-facing tools as production.  Rewards come from the independent
verifier and explicit process/safety/measurement components (never model
self-claims).  Updates use group-normalised advantages, clipped probability ratios,
KL control against the frozen reference adapter, entropy monitoring, gradient
clipping, optional Stage-1 replay SFT and periodic evaluation/regression gates.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import fields
from typing import Any, Callable, Generator

from ..agent.model_interface import collect_tool_images, image_observation_text
from ..perception.base import SegmentationProvider, is_sam31_provider
from ..resources import release_memory
from ..rng import derive_seed, seed_torch
from ..robots.contact_skills import CONTACT_SKILLS
from .checkpointing import CheckpointError
from .evaluation import (
    detect_reward_hacking,
    experiment_fingerprint,
    save_metrics,
    training_stability_metrics,
)
from .lora_adapter import ReferenceAdapter, trainable_parameters
from .prompt_cache import TOP_K, PromptCache, generate_together
from .prompt_variation import PromptVariationStore
from .qwen35_chat import parse_qwen35_tool_calls_with_errors, render_qwen35_chat
from .qwen35_collator import Qwen35LossMaskedCollator
from .qwen35_model import LoadedQwen35, load_qwen35_model
from .rewards import compute_grpo_rewards, group_advantages, repeated_call_streak, speed_score
from .served import ServedQwen
from .settings import GRPOConfig
from .stage_sft import LOSS_CHUNK
from .tool_env import ToolTaskEnvironment
from .trainer_base import StageTrainer, generation_mode, is_oom_error
from .variation import VariationSettings


class GRPOTrainingError(Exception):
    """Structured Stage-2 training error."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


# --------------------------------------------------------------------------- #
# Reward construction (pure/testable)
# --------------------------------------------------------------------------- #


def _process_reward_components(rollout: dict[str, Any]) -> dict[str, float]:
    """Small, non-gameable physical/process reward components."""
    trace = rollout.get("tool_trace") or []
    names = [str(t.get("name") or "") for t in trace]
    obs_tools = {
        "get_image",
        "get_depth_map",
        "get_camera_intrinsics",
        "localize_object",
        "inspect_multiview",
        "get_robot_state",
        "get_robot_capabilities",
        "get_tcp_pose",
        "get_joint_positions",
        "probe_geometry",
        "get_force_telemetry",
        "get_effort",
    }
    measured = sum(1 for n in names if n in obs_tools)
    motion = sum(
        1
        for n in names
        if n
        in {
            "move_to_pose",
            "move_linear",
            "move_relative",
            "move_joints",
            "move_to_joints",
            "move_joint",
            "plan_trajectory",
            "solve_ik",
            "check_collision",
            "grasp_object",
            "grip_by_sight",
            "servo_contact_move",
            *CONTACT_SKILLS,
            "set_gripper",
            "open_gripper",
            "close_gripper",
        }
    )
    measurement = min(1.0, measured / 3.0) if names else 0.0
    valid = 0
    for t in trace:
        if bool(t.get("ok")) and not t.get("parse_error"):
            valid += 1
    validity = valid / max(1, len(trace)) if trace else 0.0
    # Verification must happen after the last motion/grasp call. Only looking verifies nothing.
    last_motion = max(
        [
            i
            for i, n in enumerate(names)
            if n
            in {
                "move_to_pose",
                "move_linear",
                "move_relative",
                "move_joints",
                "move_to_joints",
                "grasp_object",
                "grip_by_sight",
                "servo_contact_move",
                *CONTACT_SKILLS,
                "set_gripper",
                "open_gripper",
                "close_gripper",
            }
        ],
        default=-1,
    )
    post_verify = 0.0
    if last_motion >= 0:
        after = names[last_motion + 1 :]
        if any(
            n
            in {
                "get_image",
                "inspect_multiview",
                "verify_grasp",
                "get_robot_state",
                "get_force_telemetry",
                "assess_grip_stability",
                "get_tcp_pose",
            }
            for n in after
        ):
            post_verify = 1.0
    return {
        "physical_observation_coverage": round(measurement, 4),
        "tool_validity_ratio": round(validity, 4),
        "post_action_verification": round(post_verify, 4),
        "motion_attempted": 1.0 if motion > 0 else 0.0,
    }


def compute_stage2_reward(
    *,
    verification: dict[str, Any],
    telemetry: dict[str, Any] | None = None,
    tool_trace: list[dict[str, Any]] | None = None,
    session_record: dict[str, Any] | None = None,
    thinking_text: str = "",
    speed: float = 0.0,
    progress: float = 0.0,
    label: str | None = "one_shot",
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Combine verifier-backed rewards with bounded process rewards."""
    base = compute_grpo_rewards(
        tool_trace=tool_trace,
        session_record=session_record,
        verification=verification,
        telemetry=telemetry,
        thinking_text=thinking_text,
        speed=speed,
        progress=progress,
        label=label,
        weights=weights,
    )
    rollout_proxy = {"tool_trace": tool_trace or []}
    proc = _process_reward_components(rollout_proxy)
    components = dict(base.get("rewards") or {})
    components.update(proc)
    # Bounded shaping: process terms cannot outweigh independent success/safety.
    shaping = (
        0.05 * proc["physical_observation_coverage"]
        + 0.04 * proc["post_action_verification"]
        + 0.02 * proc["tool_validity_ratio"]
    )
    total = float(base.get("total", 0.0)) + shaping
    if not math.isfinite(total):
        total = -1.0
    return {
        "rewards": {k: round(float(v), 4) for k, v in components.items()},
        "total": round(total, 4),
        "shaping": round(shaping, 4),
        "details": dict(base.get("details") or {}),
    }


# --------------------------------------------------------------------------- #
# Rollout collection
# --------------------------------------------------------------------------- #

# Codes of ``localize_object`` that mean SAM 3.1 itself is broken, not that the policy did something wrong.
_BROKEN_PERCEPTION = ("unavailable", "out_of_memory", "remote_error")
EMPTY_UPDATE = {"skipped": True, "loss": 0.0, "kl": 0.0, "entropy": 0.0}


def _prompt_messages(reset_info: dict[str, Any]) -> list[dict[str, Any]]:
    """The initial model-facing messages, exactly as the production harness builds them.

    The environment's ``reset`` returns the deployment system prompt (``agent.md`` via
    ``build_system_prompt_now``) and the production user message (objective + environment
    snapshot via ``build_observation_message``). Training on anything else would teach a prompt
    the robot never sees, so a missing prompt is an error, never a compact stand-in.
    """
    messages = list(reset_info.get("messages") or [])
    if not messages:
        raise GRPOTrainingError("no_observation", "The environment returned no production messages.")
    if any(str(m.get("role")) == "system" for m in messages):
        return messages
    system_prompt = str(reset_info.get("system_prompt") or "")
    if not system_prompt:
        raise GRPOTrainingError("no_system_prompt", "The environment returned no production system prompt.")
    return [{"role": "system", "content": system_prompt}, *messages]


def _production_tool_content(res: dict[str, Any], tool_name: str) -> str:
    """The exact tool-result content the production harness sends, via ``result_to_tool_message``.

    ``env.step`` returns per-call result dicts whose ``raw`` field is the full
    ``ToolResult.to_dict()``; sanitize it exactly as ``result_to_tool_message`` does so the
    RL policy sees the same full tool result (not the SFT-compacted subset) it sees at
    deployment.
    """
    from ..events import json_dumps
    from ..sim2real import sanitize_tool_result_dict

    raw = res.get("raw") if isinstance(res.get("raw"), dict) else None
    if raw is None:
        raw = {"ok": res.get("ok", False), "tool": tool_name, "data": res.get("data") or {}, "error": res.get("error")}
    return json_dumps(sanitize_tool_result_dict(raw))


def _generate_text(
    loaded: LoadedQwen35 | ServedQwen,
    prompt_text: str,
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int | None = None,
    prompt_cache: PromptCache | None = None,
    prompt_ids: list[int] | None = None,
    prompt_images: list[Any] | None = None,
    prompt_pixels: Any = None,
) -> tuple[str, list[int], list[int]]:
    if isinstance(loaded, ServedQwen):
        return loaded.generate_text(
            prompt_text, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, seed=seed
        )
    import torch

    tok = loaded.tokenizer
    model = loaded.model
    if prompt_ids is not None:
        input_ids = torch.tensor([list(prompt_ids)], dtype=torch.long)
    else:
        enc = tok(prompt_text, add_special_tokens=False, return_tensors="pt")
        input_ids = enc["input_ids"]
    if input_ids.shape[1] == 0:
        raise GRPOTrainingError("empty_prompt", "Rendered prompt tokenized to zero tokens.")
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    attention = torch.ones_like(input_ids)
    kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        # An overflow in float16 would otherwise end the whole process on a GPU.
        "remove_invalid_values": True,
        "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        "eos_token_id": tok.eos_token_id,
    }
    # Pixel input: pass the processor-expanded pixel_values / image_grid_thw so the
    # vision tower actually sees the camera frames (the P0 fix for the RL policy).
    if prompt_pixels is not None:
        pixel_values, image_grid_thw = prompt_pixels
        if pixel_values is not None:
            kwargs["pixel_values"] = pixel_values.to(device)
        if image_grid_thw is not None:
            kwargs["image_grid_thw"] = image_grid_thw.to(device)
    if temperature and temperature > 0:
        kwargs.update(do_sample=True, temperature=float(temperature), top_p=float(top_p), top_k=TOP_K)
        if seed is not None:
            torch.manual_seed(int(seed))
    else:
        kwargs.update(do_sample=False)
    with generation_mode(model), torch.no_grad():
        if prompt_cache is not None and input_ids.shape[1] > 1 and "pixel_values" not in kwargs:
            kwargs["past_key_values"] = prompt_cache.read(model, input_ids)
        gen = model.generate(input_ids=input_ids, attention_mask=attention, **kwargs)
        if "past_key_values" in kwargs:
            assert prompt_cache is not None
            prompt_cache.answered(gen[0].tolist(), kwargs["past_key_values"])
    new_ids = gen[0, input_ids.shape[1] :].tolist()
    text = tok.decode(new_ids, skip_special_tokens=True).strip()
    return text, input_ids[0].tolist(), new_ids


def _render_with_budget(
    messages: list[dict[str, Any]],
    tok: Any,
    tools: list[dict[str, Any]],
    *,
    max_prompt_tokens: int,
    enable_thinking: bool,
    include_images: bool = False,
    images_by_message: dict[int, list[Any]] | None = None,
    processor: Any = None,
) -> tuple[str, list[int], list[dict[str, Any]], list[Any], Any]:
    """Render a GRPO prompt, trimming oldest completed turns to fit the budget.

    When ``include_images`` is set and images are present, the processor expands the image
    placeholders and the returned ``pixel_values``/``image_grid_thw`` are the model-facing
    pixels for the rendered prompt.  The returned ``images`` list is the placeholder-ordered
    image list for the (possibly trimmed) message list.
    """

    def render(
        msgs: list[dict[str, Any]],
    ) -> tuple[str, list[int], list[Any], Any]:
        text, images = render_qwen35_chat(
            msgs,
            tok,
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=bool(enable_thinking),
            # Gate on the flag only: RL attaches images directly to message dicts (read via
            # msg.get("images") in normalize_messages_for_qwen), so images_by_message may be
            # None/empty while images are still present on the messages.
            include_images=bool(include_images),
            images_by_message=images_by_message,
        )
        if images and processor is not None:
            batch = processor(
                text=[text],
                images=images,
                return_tensors="pt",
                padding=False,
            )
            ids = [int(x) for x in batch["input_ids"][0].tolist()]
            pv = batch.get("pixel_values")
            grid = batch.get("image_grid_thw")
            return text, ids, list(images), (pv, grid)
        return text, tok(text, add_special_tokens=False)["input_ids"], list(images), None

    prompt_text, ids, images, pixels = render(messages)
    if len(ids) <= int(max_prompt_tokens):
        return prompt_text, ids, messages, images, pixels
    if len(messages) <= 2:
        raise GRPOTrainingError(
            "prompt_too_long",
            f"Base prompt length {len(ids)} exceeds max_prompt_tokens={max_prompt_tokens}; raise max_prompt_tokens.",
        )
    head = messages[:2]
    tail = messages[2:]
    turns: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for m in tail:
        if str(m.get("role")) == "assistant" and current:
            turns.append(current)
            current = [m]
        else:
            current.append(m)
    if current:
        turns.append(current)
    while turns:
        turns.pop(0)
        trimmed = head + [m for turn in turns for m in turn]
        prompt_text, ids, images, pixels = render(trimmed)
        if len(ids) <= int(max_prompt_tokens):
            return prompt_text, ids, trimmed, images, pixels
    raise GRPOTrainingError(
        "prompt_too_long",
        f"Prompt still exceeds max_prompt_tokens={max_prompt_tokens} after trimming turns; raise max_prompt_tokens.",
    )


UNREADABLE_CALL = "The call was cut off or not readable. Write one short line, then the complete call."


def _split_think(text: str) -> tuple[str, str]:
    """Split a generated answer into (reasoning, rest).

    Thinking is always on: the model's plan arrives inside ``<think>`` and belongs in the
    history's ``reasoning_content`` — exactly where SFT puts the recorded plan — never in the
    visible content that later turns are trained on.
    """
    match = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    if match:
        return match.group(1).strip(), text[: match.start()] + text[match.end() :]
    # With thinking on, the generation prompt already opened <think>: the completion then
    # leads with the reasoning and closes the block.
    if "</think>" in text:
        head, tail = text.split("</think>", 1)
        return head.strip(), tail
    return "", text


def collect_grpo_rollout(
    env: ToolTaskEnvironment,
    loaded: LoadedQwen35 | ServedQwen,
    *,
    max_new_tokens: int = 192,
    temperature: float = 0.8,
    top_p: float = 0.95,
    prompt_cache: PromptCache | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Run one policy rollout in the production tool environment.

    ``options`` are those of :func:`_play`. Attempts with the same weights can share a ``prompt_cache``.
    """
    prompt_cache = prompt_cache or PromptCache()
    attempt = _play(env, loaded.tokenizer, max_new_tokens=max_new_tokens, **options)
    prompt_text, prompt_ids, prompt_images, prompt_pixels, seed = next(attempt)
    while True:
        answer = _generate_text(
            loaded,
            prompt_text,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            prompt_cache=prompt_cache,
            prompt_ids=prompt_ids,
            prompt_images=prompt_images,
            prompt_pixels=prompt_pixels,
        )
        try:
            prompt_text, prompt_ids, prompt_images, prompt_pixels, seed = attempt.send(answer)
        except StopIteration as finished:
            return finished.value


def collect_together(
    envs: list[ToolTaskEnvironment],
    loaded: LoadedQwen35,
    plans: list[dict[str, Any]],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    **options: Any,
) -> list[dict[str, Any] | Exception]:
    """Play one attempt in each environment. The model writes the answers of all of them at once.

    Every attempt goes as it would alone. One that fails gives its error and does not stop the others.
    When images are enabled the batched text-only path cannot carry the per-attempt pixels, so each
    attempt is played on its own through :func:`collect_grpo_rollout`.
    """
    if options.get("include_images"):
        return [
            collect_grpo_rollout(
                env, loaded, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, **options, **plan
            )
            for env, plan in zip(envs, plans, strict=True)
        ]
    import torch

    model, tok = loaded.model, loaded.tokenizer
    device = next(model.parameters()).device
    first = PromptCache()
    caches = [first, *(PromptCache(first) for _ in plans[1:])]
    attempts = [
        _play(env, tok, max_new_tokens=max_new_tokens, **options, **plan) for env, plan in zip(envs, plans, strict=True)
    ]
    results: list[Any] = [None] * len(plans)
    waiting: dict[int, Any] = {}

    def go_on(number: int, answer: Any) -> None:
        try:
            waiting[number] = attempts[number].send(answer)
        except StopIteration as finished:
            results[number] = finished.value
        except Exception as exc:
            results[number] = exc.with_traceback(None)  # it holds the tensors of the failed step

    for number in range(len(plans)):
        go_on(number, None)
    while waiting:
        numbers = sorted(waiting)
        asked = [waiting.pop(number) for number in numbers]
        prompts = [
            tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device) for text, _ in asked
        ]
        with generation_mode(model), torch.no_grad():
            answers = generate_together(
                model,
                prompts,
                [caches[number] for number in numbers],
                [seed for _, seed in asked],
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                end=tok.eos_token_id,
            )
        for number, prompt, ids in zip(numbers, prompts, answers, strict=True):
            go_on(number, (tok.decode(ids, skip_special_tokens=True).strip(), prompt[0].tolist(), ids))
    return results


def _play(
    env: ToolTaskEnvironment,
    tok: Any,
    *,
    task_id: str,
    robot_model: str = "rebot_b601_rs",
    seed: int = 1000,
    sampling_seed: int = 1000,
    language: str = "en",
    variation_index: int = 0,
    max_turns: int = 8,
    max_new_tokens: int = 192,
    max_prompt_tokens: int = 4096,
    enable_thinking: bool = True,
    include_images: bool = False,
    processor: Any = None,
    max_images_per_turn: int = 4,
    max_repeated_calls: int = 4,
    scene_options: dict[str, Any] | None = None,
    reward_weights: dict[str, float] | None = None,
    speed_time_scale_s: float = 60.0,
    judge_turns: bool = False,
) -> Generator[tuple[str, list[int], list[Any], Any, int], tuple[str, list[int], list[int]], dict[str, Any]]:
    """Play one attempt. Yields a prompt with its seed, takes the answer with its tokens, returns the rollout.

    ``seed`` fixes the scene; ``sampling_seed`` fixes the generated tokens. Members of one
    GRPO group share the first and differ in the second, otherwise their rewards would
    compare different problems. ``scene_options`` go to the environment's ``reset``. With
    ``judge_turns`` every segment records how much of the task was done after it.
    """
    reset = env.reset(
        task_id=task_id,
        robot_model=robot_model,
        seed=int(seed),
        language=language,
        variation_index=variation_index,
        **(scene_options or {}),
    )
    language = str(reset.get("language") or language)  # a changed scene chooses its own
    messages = _prompt_messages(reset)
    # The deployed tool registry, in full, as deployment offers it.
    from .qwen35_chat import normalize_tool_list

    tools = normalize_tool_list(reset["tools"])
    offered = {t["function"]["name"] for t in tools}
    tool_trace: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    generated_texts: list[str] = []
    total_calls = 0
    collapsed = False
    for turn in range(max(1, int(max_turns))):
        try:
            prompt_text, prompt_ids, messages, prompt_images, prompt_pixels = _render_with_budget(
                messages,
                tok,
                tools,
                max_prompt_tokens=max_prompt_tokens,
                enable_thinking=bool(enable_thinking),
                include_images=bool(include_images),
                # RL attaches images to the tool messages themselves (msg["images"]), so the
                # SFT-style images_by_message channel is unused here.
                images_by_message=None,
                processor=processor,
            )
        except GRPOTrainingError as exc:
            if turn == 0 or exc.code != "prompt_too_long":
                raise
            break  # one huge tool result: judge what was done so far
        text, prompt_ids2, completion_ids = yield (
            prompt_text,
            prompt_ids,
            prompt_images,
            prompt_pixels,
            derive_seed(sampling_seed, "turn", turn),
        )
        generated_texts.append(text)
        segments.append(
            {
                "turn": turn,
                "prompt_text": prompt_text,
                "completion_text": text,
                "prompt_ids": prompt_ids2,
                "completion_ids": completion_ids,
                "prompt_images": prompt_images,
                "prompt_pixels": prompt_pixels,
                "progress": segments[-1]["progress"] if segments else 0.0,  # until a call changes it
            }
        )
        calls, _ = parse_qwen35_tool_calls_with_errors(text)
        started = "<tool_call>" in text
        # Cut off or misspelt; that is not how the model stops.
        if not calls and (started or len(completion_ids) >= max_new_tokens):
            error = {"code": "unreadable_call", "message": UNREADABLE_CALL}
            reasoning, rest = _split_think(text)
            said = rest.split("<tool_call>")[0].strip() if started else ""
            answer = _production_tool_content({"ok": False, "error": error}, "")
            failed_message: dict[str, Any] = {"role": "assistant", "content": said}
            if reasoning:
                failed_message["reasoning_content"] = reasoning
            messages += [
                failed_message,
                {"role": "tool", "tool_call_id": f"g{turn}_0", "name": "", "content": answer},
            ]
            tool_trace.append(
                {
                    "name": "unreadable_call",
                    "arguments": {},
                    "ok": False,
                    "error": error,
                    "result": {"ok": False, "error": error},
                    "parse_error": "unreadable",
                    "turn": turn,
                }
            )
            continue
        if not calls:
            break
        normalized_calls = []
        for i, c in enumerate(calls):
            normalized_calls.append(
                {
                    "id": f"g{turn}_{i}",
                    "name": c["name"],
                    "arguments": c["arguments"],
                }
            )
        assistant_text = text
        # The registry also holds tools for people, such as the emergency stop or a reset of the scene.
        allowed = [c for c in normalized_calls if c["name"] in offered]
        step_out = env.step(allowed, assistant_text=assistant_text)
        done = iter(step_out.get("results") or [])
        unknown = {"ok": False, "data": {}, "error": {"code": "unknown_tool", "message": "There is no such tool."}}
        results = [next(done, None) if c["name"] in offered else unknown for c in normalized_calls]
        reasoning, said = _split_think(text)
        for c in calls:  # the template writes the calls itself; twice in the history teaches to repeat them
            said = said.replace(c["raw"], "")
        said = said.split("<tool_call>")[0]  # a last one that was cut off
        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": said.strip(),
            "tool_calls": normalized_calls,
        }
        if reasoning:
            assistant_message["reasoning_content"] = reasoning
        messages.append(assistant_message)
        turn_images: list[dict[str, Any]] = []
        captions: list[str] = []
        for i, c in enumerate(normalized_calls):
            res: dict[str, Any] = results[i] or {"ok": False, "error": {"code": "missing_result"}}
            ok = bool(res.get("ok")) if "ok" in res else bool((res.get("error") or {}).get("code") in (None, ""))
            err = res.get("error")
            tool_trace.append(
                {
                    "name": c["name"],
                    "arguments": c["arguments"],
                    "ok": ok,
                    "error": err,
                    "result": res,
                    "parse_error": "",
                    "turn": turn,
                }
            )
            content = _production_tool_content(res, c["name"])
            tool_msg: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": c["id"],
                "name": c["name"],
                "content": content,
            }
            messages.append(tool_msg)
            # Pictures of a successful call, as AgentSession takes them: the same pictures, the same
            # cap for the whole turn, and one user message after the turn's tool messages.
            if include_images and res.get("ok") and len(turn_images) < int(max_images_per_turn):
                res_data = res.get("data") if isinstance(res.get("data"), dict) else {}
                budget = int(max_images_per_turn) - len(turn_images)
                for _img, path in collect_tool_images(res_data, budget):
                    try:
                        from PIL import Image

                        turn_images.append({"image": Image.open(path).convert("RGB"), "path": path})
                        captions.append(f"{c['name']}: {path}")
                    except Exception:
                        continue
            total_calls += 1
        if turn_images:
            messages.append(
                {
                    "role": "user",
                    "content": image_observation_text(captions),
                    "images": turn_images,
                }
            )
        # The same call again and again is a collapse, not a plan: stop the attempt (it scores what it did).
        if repeated_call_streak(tool_trace) >= int(max_repeated_calls):
            collapsed = True
            break
        if judge_turns:
            segments[-1]["progress"] = env.progress()
        # What this turn pressed too hard (0..1, cumulative): turn-level RL charges the increase here.
        segments[-1]["force_excess"] = env.force_excess()
        # A tool error from the environment is useful context; stop if too many calls.
        if total_calls >= 32:
            break
    verification_bundle = env.verify()
    verification = verification_bundle.get("verification") or {}
    telemetry = verification_bundle.get("telemetry") or {}
    robot_time_s = float(verification_bundle["robot_time_s"])
    if segments:
        segments[-1]["progress"] = float(verification_bundle.get("progress") or 0.0)
    reward = compute_stage2_reward(
        verification=verification,
        telemetry=telemetry,
        tool_trace=tool_trace,
        thinking_text=" ".join(generated_texts),
        speed=speed_score(
            turns=len(segments), max_turns=max_turns, robot_time_s=robot_time_s, time_scale_s=speed_time_scale_s
        ),
        progress=float(verification_bundle.get("progress") or 0.0),
        label="one_shot",
        weights=reward_weights,
    )
    return {
        "task_id": task_id,
        "robot_model": robot_model,
        "language": language,
        "variant_id": reset.get("variant_id"),
        "seed": int(seed),
        "segments": segments,
        "tool_trace": tool_trace,
        "verification": verification,
        "verification_bundle": {
            "outcome": verification_bundle.get("outcome"),
            "verified": verification_bundle.get("verified"),
            "success": verification_bundle.get("success"),
            "progress": verification_bundle.get("progress"),
            "classification": verification_bundle.get("classification"),
        },
        "telemetry": telemetry,
        "collapsed": collapsed,
        "reward": reward["total"],
        "reward_components": reward["rewards"],
        "reward_details": reward["details"],
        "completion": "\n".join(generated_texts),
        "tool_call_count": total_calls,
        "variation": verification_bundle.get("variation") or {},
        "robot_time_s": robot_time_s,
    }


# --------------------------------------------------------------------------- #
# Token log-probability / KL helpers
# --------------------------------------------------------------------------- #


def _sequences(segments: list[dict[str, Any]]) -> list[tuple[list[int], list[tuple[int, int, int]], Any]]:
    """Join the answers of an attempt whose prompts continue each other.

    Returns token lists, each with the ``(number of the segment, first token, end)`` of its answers and
    the pixels of the group (or ``None`` for text-only). The pixels are those of the *last* prompt in the
    group: each prompt repeats the pictures of the earlier turns, so the last one holds every picture the
    joined tokens contain. Using the first prompt's pixels would leave the later pictures without data.
    As the model never sees what comes later, reading them once gives the same values as one pass for each answer.
    """
    joined: list[tuple[list[int], list[tuple[int, int, int]], Any]] = []
    for number, segment in enumerate(segments):
        prompt, answer = list(segment["prompt_ids"]), list(segment["completion_ids"])
        if not prompt or not answer:
            raise GRPOTrainingError("empty_generation", "An answer or its prompt has no tokens.")
        if not joined or prompt[: len(joined[-1][0])] != joined[-1][0]:
            joined.append(([], [], None))
        joined[-1][0][:] = prompt + answer
        joined[-1][1].append((number, len(prompt), len(prompt) + len(answer)))
        joined[-1] = (joined[-1][0], joined[-1][1], segment.get("prompt_pixels"))
    return joined


def _warp_logits(logits: Any, *, temperature: float, top_p: float, top_k: int) -> Any:
    """Warp logits exactly as sampling does: temperature, then top-k, then top-p.

    Masked entries take a large finite negative instead of ``-inf`` so a token that falls out
    of the truncated set under new weights still gives a finite (clamped) ratio in the PPO
    update instead of an infinite loss. Mirrors ``generate``/``generate_together`` warpers.
    """
    import torch

    warped = logits / max(float(temperature), 1e-3)
    if top_k and int(top_k) > 0:
        keep = min(int(top_k), warped.shape[-1])
        threshold = torch.topk(warped, keep, dim=-1).values[..., -1:].clone()
        warped = warped.masked_fill(warped < threshold, -1e9)
    if top_p is not None and float(top_p) < 1.0:
        ordered, order = torch.sort(warped, dim=-1, descending=True)
        cumulative = torch.cumsum(torch.softmax(ordered, dim=-1), dim=-1)
        remove = cumulative > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        warped = warped.scatter(-1, order, ordered.masked_fill(remove, -1e9))
    return warped


def _forward_logprobs(
    model: Any,
    ids: list[int],
    answers: list[tuple[int, int, int]],
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    pixels: Any = None,
) -> dict[int, dict[str, Any]]:
    """Log-probability and entropy of each token of the answers, and the model's state before each answer.

    When ``pixels`` is set (``(pixel_values, image_grid_thw``) from the processor), they are passed to
    the backbone so the vision tower sees the camera frames during the PPO forward pass.

    The logits are warped exactly as generation warps them (temperature, then top-k, then top-p):
    the ratios compare the distribution that wrote the answer with the one being trained, so a
    token the sampler could not draw must not quietly reappear in the recompute. Masked entries
    take a large finite negative instead of ``-inf`` so a token that falls out of the truncated
    set under new weights still gives a finite (clamped) ratio instead of an infinite loss.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    device = next(model.parameters()).device
    tokens = torch.tensor([ids], dtype=torch.long, device=device)
    fwd: dict[str, Any] = {"input_ids": tokens, "use_cache": False}
    if pixels is not None:
        pixel_values, image_grid_thw = pixels
        if pixel_values is not None:
            fwd["pixel_values"] = pixel_values.to(device)
        if image_grid_thw is not None:
            fwd["image_grid_thw"] = image_grid_thw.to(device)
    hidden = model.model(**fwd).last_hidden_state[0]

    def score(part: Any, wanted: Any) -> tuple[Any, Any]:
        logits = _warp_logits(model.lm_head(part).float(), temperature=temperature, top_p=top_p, top_k=top_k)
        log_probs = torch.log_softmax(logits, dim=-1)
        entropy = -(log_probs.exp() * log_probs).sum(dim=-1)
        return log_probs.gather(-1, wanted.unsqueeze(-1)).squeeze(-1), entropy

    out = {}
    for number, start, end in answers:
        # The scores of 248k words take the most memory, so only a few tokens have theirs at a time.
        parts = zip(hidden[start - 1 : end - 1].split(LOSS_CHUNK), tokens[0, start:end].split(LOSS_CHUNK), strict=True)
        scored = [checkpoint(score, *part, use_reentrant=False) for part in parts]
        out[number] = {
            "logp": torch.cat([logp for logp, _ in scored]),
            "entropy": torch.cat([entropy for _, entropy in scored]),
            "state": hidden[start - 1].detach().float(),
        }
    return out


def _recompute_logprobs(
    loaded: LoadedQwen35,
    segments: list[dict[str, Any]],
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
) -> list[dict[str, Any]]:
    """The values of :func:`_forward_logprobs` for every segment, without gradients."""
    import torch

    found: dict[int, dict[str, Any]] = {}
    with torch.no_grad():
        for ids, answers, pixels in _sequences(segments):
            found.update(
                _forward_logprobs(
                    loaded.model, ids, answers, temperature=temperature, top_p=top_p, top_k=top_k, pixels=pixels
                )
            )
    return [found[i] for i in range(len(segments))]


def _broken_perception(rollout: dict[str, Any]) -> list[dict[str, Any]]:
    """Errors of SAM 3.1 itself, which say nothing about the policy."""
    return [
        t["error"]
        for t in rollout["tool_trace"]
        if t["name"] == "localize_object" and (t["error"] or {}).get("code") in _BROKEN_PERCEPTION
    ]


class GRPOTrainer(StageTrainer):
    """Online GRPO trainer with reference KL, replay SFT and regression gates.

    ``sam`` is the segmentation provider used inside the tool environment. Without it the
    colour segmenter answers ``localize_object``, which is only acceptable in tests.
    """

    stage = "grpo"
    min_rollouts = 2  # one attempt alone has nothing to be compared with

    def __init__(
        self,
        config: GRPOConfig | dict[str, Any],
        *,
        model_loader: Callable[..., LoadedQwen35] | None = None,
        env_factory: Callable[..., ToolTaskEnvironment] | None = None,
        sam: SegmentationProvider | None = None,
        **shared: Any,
    ):
        super().__init__(config if isinstance(config, GRPOConfig) else GRPOConfig(**config), **shared)
        self.model_loader = model_loader or load_qwen35_model
        self.env_factory = env_factory
        self.sam = sam
        self.reference: ReferenceAdapter | None = None
        self.env: Any = None
        self.other_envs: list[Any] = []  # for attempts that are played together
        self.collected = 0
        self.failed_steps = 0

    def _extra_state(self) -> dict[str, Any]:
        return {"reference": self.reference.state if self.reference else None}

    def _load_extra_state(self, state: dict[str, Any]) -> None:
        if self.reference is not None:
            if state["reference"] is None:
                raise CheckpointError("checkpoint has no reference policy but kl_coef > 0")
            self.reference.state = state["reference"]

    def _make_env(self, variation_store: PromptVariationStore | None, number: int = 0) -> ToolTaskEnvironment:
        if self.env_factory is not None:
            return self.env_factory(variation_store=variation_store)
        if not is_sam31_provider(self.sam):
            raise GRPOTrainingError(
                "perception_requires_sam31",
                "GRPO training requires an actual SAM 3.1 provider; the colour fallback or a "
                "non-SAM provider is test-only.",
            )
        return ToolTaskEnvironment(
            self.config.tasks[0],
            robot_model=self.config.robots[0],
            variation_store=variation_store,
            data_dir=self.output_dir / (f"env_{number}" if number else "env"),
            render_width=self.config.render_width,
            render_height=self.config.render_height,
            sam=self.sam,
        )

    def _rollout(self, variation_store: PromptVariationStore | None, **options: Any) -> dict[str, Any] | None:
        """Collect one rollout; None when the simulation, SAM or the GPU memory failed twice.

        Such a failure says nothing about the policy, so the rollout is thrown away and the
        environment is built again. Before the first rollout has worked, a failure is a mistake
        in the configuration and ends the run.
        """

        for _ in range(2):
            error: Exception | None = None
            try:
                rollout = collect_grpo_rollout(self.env, self.loaded, **options)
                broken = _broken_perception(rollout)
                if not broken:
                    self.collected += 1
                    return rollout
                error = GRPOTrainingError("perception_failed", f"SAM 3.1 does not answer: {broken[0]}")
            except Exception as exc:
                error = exc
            if not self.collected:
                raise error
            print(
                f"[{self.stage}] WARNING at step {self.global_step + 1}: rollout of {options['task_id']} thrown away, "
                f"{type(error).__name__}: {error}"
            )
            error = None  # it holds the tensors of the failed step
            self.env.close()
            release_memory()
            self.env = self._make_env(variation_store)
        return None

    def _collect(
        self, variation_store: PromptVariationStore | None, plans: list[dict[str, Any]], **options: Any
    ) -> list[dict[str, Any]]:
        """Play the attempts of one step, together if possible. One that fails is repeated alone."""
        results: list[Any] = [None] * len(plans)
        if self.config.play_together and len(plans) > 1:
            while len(self.other_envs) < len(plans) - 1:
                self.other_envs.append(self._make_env(variation_store, len(self.other_envs) + 1))
            try:
                results = collect_together([self.env, *self.other_envs], self.loaded, plans, **options)
            except Exception as exc:  # above all too little memory
                print(f"[{self.stage}] step {self.global_step + 1}: playing one by one, {type(exc).__name__}: {exc}")
            release_memory()
        prompt_cache = PromptCache()  # the weights are new in every step
        rollouts = []
        for plan, result in zip(plans, results, strict=True):
            if isinstance(result, dict) and not _broken_perception(result):
                self.collected += 1
                rollouts.append(result)
                continue
            if isinstance(result, Exception):
                print(f"[{self.stage}] step {self.global_step + 1}: {plan['task_id']} is repeated, {result!r}")
            alone = self._rollout(variation_store, **plan, **options, prompt_cache=prompt_cache)
            if alone is not None:
                rollouts.append(alone)
        return rollouts

    def _prepare(self) -> None:
        """Create what the stage needs besides the model, before a checkpoint is loaded."""
        if self.config.kl_coef > 0:
            self.reference = ReferenceAdapter(self.loaded.model)

    def _attempts(self, step_idx: int) -> list[dict[str, Any]]:
        """What to play in one step: the same scene and words for the whole group."""
        c, seed = self.config, int(self.config.seed)
        # Shifted by one in every round, or an even number of tasks would never change their language.
        turn, place = divmod(step_idx - 1, len(c.tasks))
        plan = {
            "task_id": c.tasks[place],
            "robot_model": c.robots[(step_idx - 1) % len(c.robots)],
            "language": c.languages[(turn + place) % len(c.languages)],
            "variation_index": step_idx,
            "seed": derive_seed(seed, "grpo", step_idx, "scene"),
        }
        return [
            {**plan, "sampling_seed": derive_seed(seed, "grpo", step_idx, "sample", g)}
            for g in range(int(c.group_size))
        ]

    def _weigh(self, rollouts: list[dict[str, Any]]) -> dict[int, Any]:
        """Give every answer its ``advantage``. Returns log-probabilities it already had to compute."""
        for rollout, advantage in zip(rollouts, group_advantages([float(r["reward"]) for r in rollouts])):
            for segment in rollout["segments"]:
                segment["advantage"] = advantage
        return {}

    def _update(
        self,
        rollouts: list[dict[str, Any]],
        collator: Qwen35LossMaskedCollator,
        replay_samples: list[dict[str, Any]],
        step_idx: int,
    ) -> dict[str, Any]:
        import torch

        model = self.loaded.model
        device = next(model.parameters()).device
        all_segments = [seg for r in rollouts for seg in r["segments"] if seg["completion_ids"]]
        if not all_segments:
            return {**EMPTY_UPDATE, "reason": "no_generated_tokens"}
        old = self._weigh(rollouts)
        if not any(segment["advantage"] for segment in all_segments):
            return {**EMPTY_UPDATE, "reason": "no_attempt_was_better"}  # minutes of work that teach nothing
        sequences = _sequences(all_segments)
        ref_logp: list[Any] | None = None
        if self.reference is not None and self.config.kl_coef > 0:
            live = self.reference.swap_in()
            try:
                ref_vals = _recompute_logprobs(
                    self.loaded,
                    all_segments,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    top_k=TOP_K,
                )
                ref_logp = [v["logp"] for v in ref_vals]
            finally:
                self.reference.swap_out(live)
        optim = self._optimizer
        params = trainable_parameters(model)
        n = len(all_segments)
        total_loss = 0.0
        total_kl = 0.0
        total_ent = 0.0
        total_ratio = 0.0
        grad_norm = 0.0
        epochs = max(1, int(self.config.epochs_per_group))
        replay_loss_val = 0.0
        # One optimizer step per epoch: the ratio only moves away from 1, and clipping only
        # matters, once the weights have changed since the rollouts were sampled.
        used = 0
        for epoch in range(epochs):
            optim.zero_grad(set_to_none=True)
            usable = True
            for ids, answers, pixels in sequences:
                values = _forward_logprobs(
                    model,
                    ids,
                    answers,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    top_k=TOP_K,
                    pixels=pixels,
                )
                loss = torch.zeros((), device=device)
                for i, value in values.items():
                    adv, token_lp = float(all_segments[i]["advantage"]), value["logp"]
                    # Until the first update the weights are those that wrote the answer.
                    ratio = (token_lp - old.setdefault(i, token_lp.detach())).clamp(-20.0, 20.0).exp()
                    clipped = ratio.clamp(1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps)
                    pg_loss = -torch.min(ratio * adv, clipped * adv).mean()
                    kl_val = torch.zeros((), device=device)
                    if ref_logp is not None:
                        # k3 unbiased KL estimator (non-negative, low variance)
                        # Clamped before exp(): infinity would turn the gradient into NaN.
                        delta = (ref_logp[i] - token_lp).clamp(-20.0, 2.5)
                        kl_val = (delta.exp() - delta - 1.0).mean()
                    ent_val = value["entropy"].mean()
                    loss = loss + pg_loss + self.config.kl_coef * kl_val - self.config.entropy_coef * ent_val
                    total_kl += float(kl_val.detach())
                    total_ent += float(ent_val.detach())
                    total_ratio += float(ratio.detach().mean())
                usable = self._usable("loss", float(loss.detach()))
                if not usable:
                    break
                self._scaler.scale(loss / n).backward()
                used += len(answers)
                total_loss += float(loss.detach())
            if not usable:
                continue
            if (
                epoch == 0
                and replay_samples
                and self.config.replay_weight > 0
                and (step_idx % max(1, int(self.config.replay_every)) == 0)
            ):
                replay_loss_val = self._add_replay_gradient(collator, replay_samples[step_idx % len(replay_samples)])
            norm = self._clip_gradients(params)
            if norm is not None:
                grad_norm = max(grad_norm, norm)
                self._apply_gradients()
        optim.zero_grad(set_to_none=True)
        n = used
        return {
            "skipped": used == 0,
            "loss": round(total_loss / max(1, n), 5),
            "kl": round(total_kl / max(1, n), 5),
            "entropy": round(total_ent / max(1, n), 5),
            "ratio_mean": round(total_ratio / max(1, n), 5),
            "replay_loss": round(replay_loss_val, 5),
            "grad_norm": grad_norm,
            "segments": len(all_segments),
        }

    def fit(
        self,
        *,
        model_id: str = "Qwen/Qwen3.5-0.8B",
        revision: str | None = None,
        variation_store: PromptVariationStore | None = None,
        replay_samples: list[dict[str, Any]] | None = None,
        existing_adapter_state: dict[str, Any] | None = None,
        local_files_only: bool = False,
    ) -> dict[str, Any]:
        import torch

        if not self.config.tasks:
            raise GRPOTrainingError("no_tasks", "GRPO config has no tasks.")
        seed = int(self.config.seed)
        self.loaded = self.model_loader(
            model_id,
            revision,
            adapter_mode="lora",
            quantization="none",
            # No dropout: it would change the probability ratios between identical weights.
            lora_rank=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=0.0,
            include_vision=self.config.include_vision,
            train_linear_attention=self.config.train_linear_attention,
            dtype=self.config.dtype,
            local_files_only=bool(local_files_only),
            gradient_checkpointing=True,
            lora_seed=derive_seed(seed, "adapter_init"),
            existing_adapter_state=existing_adapter_state,
        )
        seed_torch(seed, self.stage)
        model = self.loaded.model
        model.train()
        params = trainable_parameters(model)
        if not params:
            raise GRPOTrainingError("no_trainable_parameters", "Loaded model has no trainable LoRA parameters.")
        self._optimizer = torch.optim.AdamW(
            params, lr=float(self.config.learning_rate), weight_decay=float(self.config.weight_decay), betas=(0.9, 0.95)
        )
        self._start_loss_scaling()
        self._prepare()
        if self.config.resume_from:
            self._load_checkpoint(self.config.resume_from)
        collator = Qwen35LossMaskedCollator(
            self.loaded.processor,
            tokenizer=self.loaded.tokenizer,
            max_length=self.config.replay_max_length,
            include_images=True,
        )
        self.env = self._make_env(variation_store)
        replay = list(replay_samples or [])
        # The replay sample of each step cycles through this list (step_idx % len), so shuffle it
        # once with the run seed: an unshuffled dataset file would replay the same tasks in the
        # same order every step.
        from ..rng import python_random

        python_random(seed, "grpo", "replay_order").shuffle(replay)
        rewards_hist: list[float] = []
        losses_hist: list[float] = []
        kl_hist: list[float] = []
        entropy_hist: list[float] = []
        grad_hist: list[float] = []
        lr_hist: list[float] = []
        started = time.time()
        try:
            while self.global_step < int(self.config.max_steps) and not self.stopped_early:
                step_idx = self.global_step + 1
                plans = self._attempts(step_idx)
                tasks = list(dict.fromkeys(p["task_id"] for p in plans))
                task_id = tasks[0] if len(tasks) == 1 else tasks
                rollouts = self._collect(
                    variation_store,
                    plans,
                    max_turns=self.config.max_turns,
                    max_new_tokens=self.config.max_new_tokens,
                    max_prompt_tokens=self.config.max_prompt_tokens,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    enable_thinking=True,  # always: the model plans inside <think>, as trained
                    include_images=bool(self.config.include_images),
                    processor=self.loaded.processor,
                    max_images_per_turn=int(self.config.max_images_per_turn),
                    max_repeated_calls=int(self.config.max_repeated_calls),
                    scene_options={
                        "randomize_objects": self.config.randomize_objects,
                        "randomization_m": self.config.randomization_m,
                        **{
                            f.name: getattr(self.config, f.name)
                            for f in fields(VariationSettings)
                            if f.name != "move_m"
                        },
                    },
                    reward_weights=self.config.reward_weights,
                    speed_time_scale_s=self.config.speed_time_scale_s,
                )
                if len(rollouts) < self.min_rollouts:
                    self.global_step = step_idx
                    self.failed_steps += 1
                    self.history.append({"step": step_idx, "task": task_id, "update": {**EMPTY_UPDATE}})
                    self._warn(f"too few attempts at {task_id} could be collected", self.failed_steps)
                    continue
                self.failed_steps = 0
                vals = [float(r["reward"]) for r in rollouts]
                mean_r = sum(vals) / len(vals)
                std_r = math.sqrt(sum((v - mean_r) ** 2 for v in vals) / len(vals))
                update = None
                try:
                    update = self._update(rollouts, collator, replay, step_idx)
                except Exception as exc:
                    if not is_oom_error(exc):
                        raise
                if update is None:
                    self._out_of_memory("the update")
                    update = {**EMPTY_UPDATE, "reason": "out_of_memory"}
                self.global_step = step_idx
                rewards_hist.append(mean_r)
                losses_hist.append(float(update.get("loss", 0.0)))
                kl_hist.append(float(update.get("kl", 0.0)))
                if not update.get("skipped"):  # no tokens means no entropy, not zero entropy
                    entropy_hist.append(float(update.get("entropy", 0.0)))
                grad_hist.append(float(update.get("grad_norm", 0.0)))
                lr_hist.append(float(self.config.learning_rate))
                entry = {
                    "step": step_idx,
                    "task": task_id,
                    "robot": plans[0]["robot_model"],
                    "language": rollouts[0].get("language", plans[0]["language"]),
                    "variation": rollouts[0]["variation"],
                    "mean_reward": round(mean_r, 4),
                    "max_reward": round(max(vals), 4),
                    "min_reward": round(min(vals), 4),
                    "reward_std": round(std_r, 4),
                    "progress": [(r.get("verification_bundle") or {}).get("progress") for r in rollouts],
                    "success_rate": round(
                        sum(1 for r in rollouts if (r.get("verification_bundle") or {}).get("success")) / len(rollouts),
                        4,
                    ),
                    "collapse_rate": round(sum(1 for r in rollouts if r.get("collapsed")) / len(rollouts), 4),
                    "update": update,
                    "elapsed_s": round(time.time() - started, 2),
                }
                self.history.append(entry)
                if step_idx % max(1, int(self.config.log_every)) == 0:
                    print(
                        f"[{self.stage}] step {step_idx}/{self.config.max_steps} task={task_id} "
                        f"reward={mean_r:.3f} solved={entry['success_rate']:.2f} kl={update.get('kl', 0):.4f} ent={update.get('entropy', 0):.3f}"
                    )
                hacking = detect_reward_hacking(rollouts)
                if hacking.get("reward_hacking_detected"):
                    entry["reward_hacking"] = hacking
                if self.eval_cases and step_idx % max(1, int(self.config.eval_every)) == 0:
                    metrics = self._evaluate_text(self.config.max_eval_cases, self.config.eval_max_new_tokens)
                    metrics["training_stability"] = training_stability_metrics(
                        losses=losses_hist,
                        kl_values=kl_hist,
                        entropy_values=entropy_hist,
                        reward_values=rewards_hist,
                        grad_norms=grad_hist,
                        lr_values=lr_hist,
                    )
                    metrics["reward_hacking"] = hacking
                    self._apply_gate(
                        entry, metrics, float(metrics.get("overall_accuracy", 0.0)), kl=float(update.get("kl", 0.0))
                    )
                if step_idx % max(1, int(self.config.save_every)) == 0 and step_idx < int(self.config.max_steps):
                    self._save_on_the_way()
        finally:
            for env in (self.env, *self.other_envs):
                env.close()
        final_ckpt = self._finish()
        out = {
            "schema": f"zion_agent.{self.stage}_result.v1",
            "config": self.config.to_dict(),
            "experiment_fingerprint": experiment_fingerprint(self.config.to_dict()),
            "model": self.loaded.summary(),
            "global_step": self.global_step,
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "best_metric": self.best_metric,
            "final_checkpoint": str(final_ckpt),
            "stability": training_stability_metrics(
                losses=losses_hist,
                kl_values=kl_hist,
                entropy_values=entropy_hist,
                reward_values=rewards_hist,
                grad_norms=grad_hist,
                lr_values=lr_hist,
            ),
            "history": self.history,
            "elapsed_s": round(time.time() - started, 2),
        }
        save_metrics(self.output_dir / f"{self.stage}_metrics.json", out)
        return out
