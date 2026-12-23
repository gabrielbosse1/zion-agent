"""Videos that show how the RL stage got better: the same episodes, played by its checkpoints.

Every checkpoint gets the same start states and always takes its likeliest action, so a difference
between two parts of a video comes from training and from nothing else.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from ..rng import derive_seed
from ..testing.hud import HudState, HudStep, draw_frame, layout
from .stage_rl import (
    GeneralRLTrainer,
    QwenDiscreteActorCritic,
    TokenizedActionCodec,
    _choose,
    build_env,
    env_name,
)

WIDTH, FPS = 1280, 20
TITLES = {
    "reach": "Move the gripper to the green target",
    "metaworld/reach-v3": "Move the hand to the target",
    "metaworld/push-v3": "Push the puck to the target",
    "metaworld/drawer-close-v3": "Close the drawer",
    "metaworld/drawer-open-v3": "Open the drawer",
    "metaworld/window-open-v3": "Slide the window open",
    "metaworld/door-open-v3": "Open the door",
    "metaworld/button-press-topdown-v3": "Press the button from above",
    "dm_control/reacher-easy": "Swing the two-link arm's tip onto the target",
    "dm_control/finger-turn_easy": "Turn the spinner until its tip is in the target",
}


def _pictures(env: Any, wrist: bool) -> tuple[tuple[str, np.ndarray], list[tuple[str, np.ndarray]]]:
    main_size, tiles = layout(WIDTH, 1 if wrist else 0)
    if env.task.startswith("metaworld/"):
        return ("Meta-World", env.render(width=main_size[1] * 4 // 3, height=main_size[1])), []
    if not hasattr(env, "engine"):
        physics, height = env._env.physics, main_size[1]
        width = height * 4 // 3
        screen = getattr(physics.model.vis, "global_")
        screen.offwidth, screen.offheight = max(screen.offwidth, width), max(screen.offheight, height)
        return ("DeepMind Control Suite", physics.render(height=height, width=width, camera_id=0)), []
    # Only this picture shows the target. The policy receives its position as three numbers.
    scene, _ = env.engine.render_observer(
        width=main_size[0],
        height=main_size[1],
        lookat=(0.28, 0.0, 0.22),
        distance=1.25,
        azimuth=130.0,
        elevation=-25.0,
        show_contacts=False,
        markers=[(env._reach_target, env.task_spec.success_tolerance_m, (0.2, 0.9, 0.4, 0.45))],
    )
    cameras = [("Wrist camera", env.render("wrist_rgb", width=tiles[0][0], height=tiles[0][1]))] if wrist else []
    return ("The scene from outside. The green ball is the target.", scene), cameras


def record_progress(
    trainer: GeneralRLTrainer,
    model_source: dict[str, Any],
    checkpoints: list[Path],
    out: Path,
    *,
    episodes: int = 3,
) -> list[dict[str, Any]]:
    """Write one video per evaluation task and return what happened in each episode."""
    import torch

    cfg = trainer.config
    out.mkdir(parents=True, exist_ok=True)
    tasks, _ = trainer._available(cfg.eval_envs or cfg.train_envs)
    states = [json.loads((c / "trainer_state.json").read_text(encoding="utf-8")) for c in checkpoints]
    scores = {e["step"]: e["eval"]["environments"] for e in states[-1]["history"] if "eval" in e}
    heads = torch.load(checkpoints[-1] / "extra.pt", map_location="cpu", weights_only=False)["heads"]
    action_dim = heads["policy_head"]["weight"].shape[0] // cfg.n_bins
    trainer.codec = TokenizedActionCodec(action_dim, n_bins=cfg.n_bins)
    trainer.loaded = trainer.model_loader(
        model_source["model_id"],
        model_source.get("revision"),
        adapter_mode="lora",
        lora_rank=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=0.0,
        include_vision=cfg.include_vision,
        train_linear_attention=cfg.train_linear_attention,
        dtype="auto",
        gradient_checkpointing=False,
    )
    trainer.loaded.model.eval()
    trainer.actor_critic = QwenDiscreteActorCritic(trainer.loaded, action_dim, n_bins=cfg.n_bins)
    rows: list[dict[str, Any]] = []
    for task in tasks:
        name = env_name(task)
        env = build_env(trainer._complete(task), 0)
        env_dim = int(np.prod(env.action_space.shape))
        step_s = env.step_dt if hasattr(env, "step_dt") else env._env.control_timestep() * env.action_repeat
        wrist = hasattr(env, "engine") and "wrist_rgb" in env.engine.camera_names()
        path = out / f"{name.replace('/', '_')}.mp4"
        writer = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
            + ["-s", f"{WIDTH}x{WIDTH * 9 // 16}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "22"]
            + ["-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE,
        )
        assert writer.stdin is not None
        try:
            for checkpoint, state in zip(checkpoints, states, strict=True):
                trainer._load_weights(checkpoint)
                step = int(state["global_step"])
                score = next((t for t in scores.get(step, []) if t["environment"] == name), None)
                said = (
                    f"In the test at this point it succeeded in "
                    f"{round(score['success_rate'] * score['episodes'])} of {score['episodes']} episodes."
                    if score
                    else ""
                )
                done: list[HudStep] = []
                clock = 0.0
                for number in range(episodes):
                    obs, info = env.reset(seed=derive_seed(int(cfg.seed), "rl", "eval", name, number))
                    ended = False
                    while True:
                        hud = HudState(
                            task=TITLES.get(str(task["task"]), name),
                            seconds=clock,
                            steps=[*done, *([] if ended else [HudStep(f"Try {number + 1}")])],
                            said=said,
                            note=f"After {step:,} practice steps" if step else "Before any practice",
                            outcome=("success" if info["success"] else "failure") if ended else "pending",
                        )
                        frame = draw_frame(hud, *_pictures(env, wrist), WIDTH)
                        writer.stdin.write(frame.tobytes() * (FPS if ended else max(1, round(step_s * FPS))))
                        if ended:
                            break
                        with torch.no_grad():
                            logits, _ = trainer._forward(trainer._tokens([task], [obs]))
                        bins = _choose(logits, deterministic=True)[0].tolist()
                        obs, _, term, trunc, info = env.step(trainer.codec.decode_bins(bins, action_dim=env_dim))
                        clock += step_s
                        if term or trunc:
                            ended, ok = True, bool(info["success"])
                            result = "done" if ok else "out of time"
                            done.append(HudStep(f"Try {number + 1}: {result}", ok, info["step"] * step_s))
                            rows.append({"task": name, "step": step, "try": number + 1, "success": ok})
        finally:
            writer.stdin.close()
            writer.wait()
            env.close()
        if writer.returncode:
            raise RuntimeError(f"ffmpeg could not write {path}")
    (out / "episodes.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows
