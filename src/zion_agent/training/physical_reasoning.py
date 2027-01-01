"""Synthetic relational dataset for physical/spatial/kinematic reasoning.

Ordinary language SFT alone rarely teaches a tiny model quantitative physical
relationships.  This module generates deterministic, bilingual (EN / pt-BR)
relational examples from the *actual* robot model parameters and analytic
geometry of our simulation stack:

* gripper gap curve -> required opening percentage for an object width;
* relative TCP displacement -> ``move_relative`` delta;
* mount-frame transforms (world <-> robot base);
* reachability against a robot's reported reach;
* joint-to-TCP forward kinematics (vendored pure-NumPy B601 kinematics);
* force/contact/fragility diagnosis and tool-selection decisions.

Rows are explicitly labelled ``synthetic_relational_supervision``: they are
derived from robot specs/formulas, not fabricated sensor measurements.  The
dataset is split into train and held-out evaluation slices (unseen dimensions,
wording and held-out robot configurations) and is used for auxiliary SFT and
evaluation, never as a substitute for interacting with the simulator in RL.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

from ..agent.prompt_files import load_prompt
from .qwen35_chat import _extract_json_objects

PHYSICAL_SCHEMA = "zion_agent.physical_qa.v1"
# The answer format for these questions. It is the user's text, not a second system prompt: every stage
# shows the model the production system prompt (agent.md) and the deployed tools.
PHYSICAL_TASK_NOTE = load_prompt("physical_reasoning").text


def physical_user_text(question: str) -> str:
    """The user message of an auxiliary physical question: the answer format, then the question."""
    return f"{PHYSICAL_TASK_NOTE}\n\n{question}"


def physical_messages(question: str) -> list[dict[str, str]]:
    """The messages of an auxiliary question, without the answer: production system prompt, then the question."""
    from ..agent.prompts import SYSTEM_PROMPT

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": physical_user_text(question)},
    ]


# Robots with grippers / specs used for relational supervision.  Held-out robot
# configurations are excluded from the training split to measure transfer.
DEFAULT_ROBOTS = [
    "rebot_b601_rs",
    "franka_emika_panda",
    "robotstudio_so101",
    "trs_so_arm100",
    "trossen_wx250s",
    "kinova_gen3",
]
HELDOUT_ROBOTS = {"trs_so_arm100", "trossen_wx250s"}


def _specs(robots: list[str] | None = None) -> dict[str, Any]:
    from ..sim.models import get_robot_model

    out: dict[str, Any] = {}
    for rid in robots or DEFAULT_ROBOTS:
        try:
            out[rid] = get_robot_model(rid)
        except Exception:
            continue
    return out


def _rz(yaw_deg: float) -> np.ndarray:
    a = math.radians(float(yaw_deg))
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _json_answer(obj: dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _is_heldout_index(i: int, n: int) -> bool:
    """Deterministic ~25% held-out slice that still exists for tiny smoke counts."""
    n = max(1, int(n))
    return (int(i) % 4 == 3) or (n <= 3 and int(i) == n - 1)


def _row(
    *,
    pair_id: str,
    task_type: str,
    robot_id: str,
    split: str,
    difficulty: int,
    question_en: str,
    question_pt: str,
    answer_obj: dict[str, Any],
    expected: dict[str, Any],
    language: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    question = question_en if language == "en" else question_pt
    answer = _json_answer(answer_obj)
    return {
        "schema": PHYSICAL_SCHEMA,
        "id": f"{pair_id}__{language}",
        "pair_id": pair_id,
        "task_type": task_type,
        "language": language,
        "split": split,
        "difficulty": int(difficulty),
        "robot_id": robot_id,
        "messages": [
            *physical_messages(question),
            {"role": "assistant", "content": answer},
        ],
        "answer": answer,
        "expected": expected,
        "metadata": {
            "auxiliary_target": True,
            "synthetic_relational_supervision": True,
            "task_type": task_type,
            "language": language,
            "split": split,
            "robot_id": robot_id,
            "difficulty": int(difficulty),
            **(metadata or {}),
        },
    }


def generate_physical_reasoning_rows(
    *,
    seed: int = 3407,
    n_per_type: int = 12,
    robots: list[str] | None = None,
    languages: tuple[str, ...] = ("en", "pt-BR"),
) -> list[dict[str, Any]]:
    """Generate deterministic bilingual relational rows with train/eval splits."""
    rng = random.Random(int(seed))
    specs = _specs(robots)
    robot_ids = sorted(specs)
    rows: list[dict[str, Any]] = []

    def add_pair(
        prefix: str,
        task_type: str,
        rid: str,
        split: str,
        difficulty: int,
        q_en: str,
        q_pt: str,
        ans: dict[str, Any],
        expected: dict[str, Any],
        meta: dict[str, Any] | None = None,
    ) -> None:
        for lang in languages:
            rows.append(
                _row(
                    pair_id=prefix,
                    task_type=task_type,
                    robot_id=rid,
                    split=split,
                    difficulty=difficulty,
                    question_en=q_en,
                    question_pt=q_pt,
                    answer_obj=ans,
                    expected=expected,
                    language=lang,
                    metadata=meta,
                )
            )

    # 1. Gripper width -> opening percent.
    gripper_robots = [r for r in robot_ids if specs[r].gripper_name]
    for i in range(int(n_per_type)):
        rid = gripper_robots[i % len(gripper_robots)] if gripper_robots else "rebot_b601_rs"
        spec = specs.get(rid)
        if spec is None or not spec.gripper_name:
            continue
        closed = float(spec.gripper_gap_closed_m)
        travel = float(spec.gripper_gap_travel_m)
        max_w = closed + travel
        heldout = rid in HELDOUT_ROBOTS
        # Train uses lower 72% of the usable width range; eval uses upper widths + held-out robots.
        if _is_heldout_index(i, n_per_type):
            frac = rng.uniform(0.76, 0.94)
            split = "eval_heldout"
        else:
            frac = rng.uniform(0.10, 0.70)
            split = "eval_heldout" if heldout else "train"
        width = round(closed + travel * frac, 4)
        pct = round(spec.percent_for_gap(width), 2)
        ans = {"tool": "set_gripper", "arguments": {"open_percent": pct}}
        expected = {"open_percent": pct, "width_m": width}
        q_en = (
            f"Robot {rid} has a parallel-jaw gripper with closed gap {closed:.4f} m and travel "
            f"{travel:.4f} m (max width {max_w:.4f} m). To just touch an object of width {width:.4f} m "
            f"without squeezing, what opening percentage should be commanded? Answer JSON "
            f'{{"tool":"set_gripper","arguments":{{"open_percent": number}}}}.'
        )
        q_pt = (
            f"O robô {rid} tem uma garra de duas garras com folga fechada de {closed:.4f} m e curso de "
            f"{travel:.4f} m (largura máxima {max_w:.4f} m). Para apenas tocar um objeto de largura "
            f"{width:.4f} m sem apertar, qual porcentagem de abertura deve ser comandada? Responda em JSON "
            f'{{"tool":"set_gripper","arguments":{{"open_percent": number}}}}.'
        )
        add_pair(
            f"grip_{i:03d}",
            "gripper_width",
            rid,
            split,
            1,
            q_en,
            q_pt,
            ans,
            expected,
            {"closed_gap_m": closed, "travel_m": travel, "width_m": width},
        )

    # 2. Relative position -> move_relative delta.
    for i in range(int(n_per_type)):
        rid = robot_ids[i % len(robot_ids)] if robot_ids else "rebot_b601_rs"
        heldout = rid in HELDOUT_ROBOTS
        if _is_heldout_index(i, n_per_type):
            lo, hi = -0.55, 0.65
            split = "eval_heldout"
        else:
            lo, hi = -0.25, 0.35
            split = "eval_heldout" if heldout else "train"
        cur = [round(rng.uniform(lo, hi), 4), round(rng.uniform(-0.25, 0.25), 4), round(rng.uniform(0.12, 0.55), 4)]
        tgt = [round(rng.uniform(lo, hi), 4), round(rng.uniform(-0.25, 0.25), 4), round(rng.uniform(0.10, 0.55), 4)]
        delta = [round(tgt[k] - cur[k], 4) for k in range(3)]
        dist = round(float(np.linalg.norm(np.asarray(tgt) - np.asarray(cur))), 4)
        ans = {"tool": "move_relative", "arguments": {"dx": delta[0], "dy": delta[1], "dz": delta[2]}}
        expected = {"dx": delta[0], "dy": delta[1], "dz": delta[2], "distance_m": dist}
        q_en = (
            f"Robot {rid}: the TCP is at [x={cur[0]}, y={cur[1]}, z={cur[2]}] m and the target point is "
            f"[x={tgt[0]}, y={tgt[1]}, z={tgt[2]}] m in the same base frame. Compute the relative translation "
            f'and answer JSON {{"tool":"move_relative","arguments":{{"dx":number,"dy":number,"dz":number}}}}.'
        )
        q_pt = (
            f"Robô {rid}: o TCP está em [x={cur[0]}, y={cur[1]}, z={cur[2]}] m e o ponto alvo está em "
            f"[x={tgt[0]}, y={tgt[1]}, z={tgt[2]}] m no mesmo referencial da base. Calcule a translação relativa "
            f'e responda em JSON {{"tool":"move_relative","arguments":{{"dx":number,"dy":number,"dz":number}}}}.'
        )
        add_pair(
            f"rel_{i:03d}",
            "relative_position",
            rid,
            split,
            1,
            q_en,
            q_pt,
            ans,
            expected,
            {"current_tcp_m": cur, "target_tcp_m": tgt, "distance_m": dist},
        )

    # 3. Coordinate transforms world -> base and base -> world.
    for i in range(int(n_per_type)):
        rid = robot_ids[i % len(robot_ids)] if robot_ids else "rebot_b601_rs"
        heldout = rid in HELDOUT_ROBOTS
        mount = [round(rng.uniform(-0.6, 0.6), 4), round(rng.uniform(-0.6, 0.6), 4), round(rng.uniform(0.0, 0.9), 4)]
        yaw = round(
            rng.choice([-90.0, -45.0, 0.0, 45.0, 90.0, 180.0])
            if _is_heldout_index(i, n_per_type)
            else rng.choice([0.0, 90.0]),
            1,
        )
        R = _rz(yaw)
        if i % 2 == 0:
            p_base = np.asarray(
                [
                    round(rng.uniform(-0.35, 0.45), 4),
                    round(rng.uniform(-0.35, 0.35), 4),
                    round(rng.uniform(0.05, 0.65), 4),
                ],
                dtype=float,
            )
            p_world = R @ p_base + np.asarray(mount)
            p_world = [round(float(v), 4) for v in p_world]
            expected = {"point_base_m": [round(float(v), 4) for v in p_base]}
            ans = {"point_base_m": expected["point_base_m"]}
            q_en = (
                f"Robot {rid} is mounted at world position {mount} with yaw {yaw} deg about +Z. "
                f"A world point is [x={p_world[0]}, y={p_world[1]}, z={p_world[2]}] m. "
                f'Transform it into the robot base frame. Answer JSON {{"point_base_m":[x,y,z]}}.'
            )
            q_pt = (
                f"O robô {rid} está montado na posição mundial {mount} com guinada de {yaw} deg em torno de +Z. "
                f"Um ponto no mundo é [x={p_world[0]}, y={p_world[1]}, z={p_world[2]}] m. "
                f'Transforme-o para o referencial da base do robô. Responda em JSON {{"point_base_m":[x,y,z]}}.'
            )
            meta = {"mount_pos_m": mount, "mount_yaw_deg": yaw, "world_point_m": p_world, "direction": "world_to_base"}
        else:
            p_base = [
                round(rng.uniform(-0.35, 0.45), 4),
                round(rng.uniform(-0.35, 0.35), 4),
                round(rng.uniform(0.05, 0.65), 4),
            ]
            p_world = R @ np.asarray(p_base) + np.asarray(mount)
            expected = {"point_world_m": [round(float(v), 4) for v in p_world]}
            ans = {"point_world_m": expected["point_world_m"]}
            q_en = (
                f"Robot {rid} is mounted at world position {mount} with yaw {yaw} deg about +Z. "
                f"A point in the robot base frame is [x={p_base[0]}, y={p_base[1]}, z={p_base[2]}] m. "
                f'Transform it into world coordinates. Answer JSON {{"point_world_m":[x,y,z]}}.'
            )
            q_pt = (
                f"O robô {rid} está montado na posição mundial {mount} com guinada de {yaw} deg em torno de +Z. "
                f"Um ponto no referencial da base do robô é [x={p_base[0]}, y={p_base[1]}, z={p_base[2]}] m. "
                f'Transforme-o para coordenadas mundiais. Responda em JSON {{"point_world_m":[x,y,z]}}.'
            )
            meta = {"mount_pos_m": mount, "mount_yaw_deg": yaw, "base_point_m": p_base, "direction": "base_to_world"}
        split = "eval_heldout" if (heldout or _is_heldout_index(i, n_per_type)) else "train"
        add_pair(f"xf_{i:03d}", "coordinate_transform", rid, split, 2, q_en, q_pt, ans, expected, meta)

    # 4. Reachability decisions.
    for i in range(int(n_per_type)):
        rid = robot_ids[i % len(robot_ids)] if robot_ids else "rebot_b601_rs"
        spec = specs.get(rid)
        reach = float(spec.reach_m) if spec is not None and spec.reach_m else 0.7
        heldout = rid in HELDOUT_ROBOTS
        reachable = i % 2 == 0
        if reachable:
            r = rng.uniform(0.20, 0.82) * reach
            p = [
                round(rng.uniform(0.05, max(0.15, 0.9 * reach)), 4),
                round(rng.uniform(-0.4 * reach, 0.4 * reach), 4),
                round(rng.uniform(0.10, max(0.18, 0.65 * reach)), 4),
            ]
            dist = float(np.linalg.norm(p))
            if dist > 0.90 * reach:
                p = [round(v * 0.75, 4) for v in p]
                dist = float(np.linalg.norm(p))
        else:
            r = rng.uniform(1.18, 1.55) * reach
            p = [
                round(r * rng.uniform(0.75, 0.98), 4),
                round(r * rng.uniform(-0.25, 0.25), 4),
                round(r * rng.uniform(0.20, 0.55), 4),
            ]
            dist = float(np.linalg.norm(p))
        ans = {"reachable": bool(reachable), "suggested_tool": "solve_ik" if reachable else "reposition"}
        expected = {"reachable": bool(reachable), "distance_m": round(dist, 4), "reach_m": round(reach, 4)}
        q_en = (
            f"Robot {rid} reports a reach of {reach:.4f} m from its base and workspace above the table. "
            f"Is TCP target [x={p[0]}, y={p[1]}, z={p[2]}] m reachable? Answer JSON "
            f'{{"reachable":boolean,"suggested_tool":"solve_ik"|"reposition"}}.'
        )
        q_pt = (
            f"O robô {rid} relata alcance de {reach:.4f} m a partir da base e espaço de trabalho acima da mesa. "
            f"O alvo do TCP [x={p[0]}, y={p[1]}, z={p[2]}] m é alcançável? Responda em JSON "
            f'{{"reachable":boolean,"suggested_tool":"solve_ik"|"reposition"}}.'
        )
        split = "eval_heldout" if (heldout or _is_heldout_index(i, n_per_type)) else "train"
        add_pair(
            f"reach_{i:03d}",
            "reachability",
            rid,
            split,
            2,
            q_en,
            q_pt,
            ans,
            expected,
            {"target_m": p, "distance_m": round(dist, 4), "reach_m": round(reach, 4)},
        )

    # 5. Joint-to-TCP forward kinematics (vendored B601 pure-NumPy kinematics).
    try:
        from ..robots.b601_kinematics import B601Kinematics

        kin = B601Kinematics()
        from .contracts import TrainingContractError  # noqa: F401 (keep import light)

        limits = kin.get_joint_limits_deg()
        for i in range(int(n_per_type)):
            q = {}
            for j in limits:
                lo, hi = limits[j]
                if _is_heldout_index(i, n_per_type):
                    q[j] = round(rng.uniform(lo, hi), 2)
                    split = "eval_heldout"
                else:
                    q[j] = round(rng.uniform(lo * 0.7, hi * 0.7), 2)
                    split = "train"
            pos, quat = kin.forward(q)
            expected = {"tcp_position_m": [round(float(v), 4) for v in pos]}
            ans = {"tcp_position_m": expected["tcp_position_m"]}
            q_en = (
                "Robot rebot_b601_rs arm joints in degrees are "
                + json.dumps(q, sort_keys=True)
                + ". Using forward kinematics, what is the TCP position in the base frame? "
                'Answer JSON {"tcp_position_m":[x,y,z]}.'
            )
            q_pt = (
                "As juntas do braço do robô rebot_b601_rs em graus são "
                + json.dumps(q, sort_keys=True)
                + ". Usando cinemática direta, qual é a posição do TCP no referencial da base? "
                'Responda em JSON {"tcp_position_m":[x,y,z]}.'
            )
            add_pair(
                f"fk_{i:03d}",
                "joint_to_tcp",
                "rebot_b601_rs",
                split,
                3,
                q_en,
                q_pt,
                ans,
                expected,
                {"joint_positions_deg": q},
            )
    except Exception:
        pass

    # 6. Action displacement prediction.
    for i in range(int(n_per_type)):
        rid = robot_ids[i % len(robot_ids)] if robot_ids else "rebot_b601_rs"
        heldout = rid in HELDOUT_ROBOTS
        start = [
            round(rng.uniform(0.10, 0.45), 4),
            round(rng.uniform(-0.25, 0.25), 4),
            round(rng.uniform(0.12, 0.45), 4),
        ]
        delta = [
            round(rng.uniform(-0.08, 0.08), 4),
            round(rng.uniform(-0.08, 0.08), 4),
            round(rng.uniform(-0.08, 0.08), 4),
        ]
        result = [round(start[k] + delta[k], 4) for k in range(3)]
        ans = {"result_position_m": result}
        expected = {"result_position_m": result}
        q_en = (
            f"Robot {rid} TCP starts at {start} m in the base frame. A relative move of {delta} m is executed. "
            f'Predict the resulting TCP position. Answer JSON {{"result_position_m":[x,y,z]}}.'
        )
        q_pt = (
            f"O TCP do robô {rid} parte de {start} m no referencial da base. Um movimento relativo de {delta} m é executado. "
            f'Preveja a posição resultante do TCP. Responda em JSON {{"result_position_m":[x,y,z]}}.'
        )
        split = "eval_heldout" if (heldout or _is_heldout_index(i, n_per_type)) else "train"
        add_pair(
            f"disp_{i:03d}",
            "action_displacement",
            rid,
            split,
            1,
            q_en,
            q_pt,
            ans,
            expected,
            {"start_m": start, "delta_m": delta},
        )

    # 7. Force/contact diagnosis.
    for i in range(int(n_per_type)):
        rid = robot_ids[i % len(robot_ids)] if robot_ids else "rebot_b601_rs"
        heldout = rid in HELDOUT_ROBOTS
        limit = round(rng.uniform(1.0, 5.0), 2)
        slip = i % 3 == 0
        force = round(limit * (rng.uniform(1.02, 1.35) if i % 4 == 1 else rng.uniform(0.35, 0.85)), 3)
        if force >= limit * 0.98:
            diagnosis = "over_limit"
            action = "back_off"
        elif slip:
            diagnosis = "slip"
            action = "regrasp_or_increase_force_cautiously"
        elif force < limit * 0.20:
            diagnosis = "no_contact"
            action = "close_further"
        else:
            diagnosis = "stable_contact"
            action = "verify_and_proceed"
        ans = {"diagnosis": diagnosis, "recommended_action": action}
        expected = {"diagnosis": diagnosis, "recommended_action": action}
        q_en = (
            f"Robot {rid}: object force limit is {limit:.2f} N, measured contact force is {force:.2f} N, "
            f"and the camera shows that the object {'moved' if slip else 'did not move'} in the fingers. Classify the grasp and recommend the next action. "
            f'Answer JSON {{"diagnosis":"over_limit|slip|no_contact|stable_contact",'
            f'"recommended_action":"..."}}.'
        )
        q_pt = (
            f"Robô {rid}: o limite de força do objeto é {limit:.2f} N, a força de contato medida é {force:.2f} N "
            f"e a câmera mostra que o objeto {'se moveu' if slip else 'não se moveu'} entre os dedos. Classifique a pegada e recomende a próxima ação. "
            f'Responda em JSON {{"diagnosis":"over_limit|slip|no_contact|stable_contact",'
            f'"recommended_action":"..."}}.'
        )
        split = "eval_heldout" if (heldout or _is_heldout_index(i, n_per_type)) else "train"
        add_pair(
            f"force_{i:03d}",
            "force_contact",
            rid,
            split,
            2,
            q_en,
            q_pt,
            ans,
            expected,
            {"limit_n": limit, "force_n": force, "slip": bool(slip)},
        )

    # 8. Tool-selection decisions.
    tool_cases = [
        (
            "need_robot_limits",
            "get_robot_capabilities",
            {},
            "the task needs the robot's joint limits, gripper curve and TCP axes before planning",
            "a tarefa precisa dos limites das juntas, da curva da garra e dos eixos do TCP antes do planejamento",
        ),
        (
            "need_ik_check",
            "solve_ik",
            {"x": 0.30, "y": 0.0, "z": 0.30},
            "you must test whether target [0.30, 0.0, 0.30] m is reachable without moving the robot",
            "você precisa testar se o alvo [0.30, 0.0, 0.30] m é alcançável sem mover o robô",
        ),
        (
            "need_collision_check",
            "check_collision",
            {"joint_positions_deg": {"shoulder_pan": 0.0}},
            "you have a candidate joint configuration and must verify it is collision-free before moving",
            "você tem uma configuração de juntas candidata e precisa verificar que é livre de colisão antes de mover",
        ),
        (
            "need_grasp",
            "grasp_object",
            {"expected_width_m": 0.04, "target_force_n": 1.5},
            "the gripper is around an object of measured width 0.04 m and must close with force feedback to 1.5 N",
            "a garra está ao redor de um objeto de largura medida 0.04 m e deve fechar com força de 1.5 N",
        ),
        (
            "need_verify_grasp",
            "verify_grasp",
            {"object_prompt": "red cube", "lift_m": 0.04},
            "you closed the gripper on the red cube and must lift slightly and look before confirming the hold",
            "você fechou a garra no cubo vermelho e deve levantar um pouco e observar antes de confirmar a pega",
        ),
        (
            "need_image",
            "get_image",
            {"camera": "overhead"},
            "you need a fresh RGB observation from the overhead camera",
            "você precisa de uma observação RGB nova da câmera superior",
        ),
        (
            "need_force",
            "get_force_telemetry",
            {},
            "you need the measured contact force and joint torques",
            "você precisa da força de contato e dos torques das juntas medidos",
        ),
    ]
    for i in range(int(n_per_type)):
        key, tool, args, desc_en, desc_pt = tool_cases[i % len(tool_cases)]
        rid = robot_ids[i % len(robot_ids)] if robot_ids else "rebot_b601_rs"
        ans = {"tool": tool, "arguments": args}
        expected = {"tool": tool}
        q_en = f'Robot {rid}: {desc_en}. Which single tool should be called and with what arguments? Answer JSON {{"tool":"...","arguments":{{...}}}}.'
        q_pt = f'Robô {rid}: {desc_pt}. Qual ferramenta única deve ser chamada e com quais argumentos? Responda em JSON {{"tool":"...","arguments":{{...}}}}.'
        split = "eval_heldout" if (_is_heldout_index(i, n_per_type) or rid in HELDOUT_ROBOTS) else "train"
        add_pair(
            f"tool_{i:03d}_{key}", "tool_selection", rid, split, 1, q_en, q_pt, ans, expected, {"expected_tool": tool}
        )

    return rows


def write_physical_reasoning_dataset(
    out_dir: str | Path, *, seed: int = 3407, n_per_type: int = 12, robots: list[str] | None = None
) -> dict[str, Any]:
    """Write ``train.jsonl``, ``eval_heldout.jsonl`` and ``manifest.json``."""
    rows = generate_physical_reasoning_rows(seed=seed, n_per_type=n_per_type, robots=robots)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train = [r for r in rows if r["split"] == "train"]
    eval_rows = [r for r in rows if r["split"] == "eval_heldout"]
    for name, subset in (("train.jsonl", train), ("eval_heldout.jsonl", eval_rows)):
        with (out / name).open("w", encoding="utf-8") as fh:
            for r in subset:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {
        "schema": "zion_agent.physical_reasoning_dataset.v1",
        "seed": int(seed),
        "n_per_type": int(n_per_type),
        "robots": list(robots or DEFAULT_ROBOTS),
        "heldout_robots": sorted(HELDOUT_ROBOTS),
        "languages": ["en", "pt-BR"],
        "counts": {
            "total": len(rows),
            "train": len(train),
            "eval_heldout": len(eval_rows),
            "by_task_type": {
                t: sum(1 for r in rows if r["task_type"] == t) for t in sorted({r["task_type"] for r in rows})
            },
        },
        "note": (
            "Synthetic relational supervision generated from robot specs and analytic geometry; "
            "not measured sensor data. Eval split contains held-out robots and unseen dimensions."
        ),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_json_answer(text: str) -> dict[str, Any] | None:
    """Extract the last/only JSON object from a model answer."""
    for obj in reversed(_extract_json_objects(str(text or ""))):
        try:
            parsed = json.loads(obj)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None


def evaluate_physical_answer(row: dict[str, Any], generated_text: str) -> dict[str, Any]:
    """Check a generated answer against the row's structured expected answer."""
    parsed = parse_json_answer(generated_text)
    if parsed is None:
        return {"correct": False, "reason": "no_json", "parsed": None}
    exp = row.get("expected") or {}
    task_type = row.get("task_type")
    ok = False
    reason = ""
    try:
        if task_type == "gripper_width":
            val = (
                parsed.get("arguments", {}).get("open_percent")
                if isinstance(parsed.get("arguments"), dict)
                else parsed.get("open_percent")
            )
            ok = val is not None and abs(float(val) - float(exp["open_percent"])) <= 2.0
        elif task_type == "relative_position":
            args = parsed.get("arguments") if isinstance(parsed.get("arguments"), dict) else parsed
            ok = all(k in args and abs(float(args[k]) - float(exp[k])) <= 0.003 for k in ("dx", "dy", "dz"))
        elif task_type == "coordinate_transform":
            key = "point_base_m" if "point_base_m" in exp else "point_world_m"
            val = parsed.get(key)
            ok = (
                isinstance(val, list)
                and len(val) == 3
                and all(abs(float(val[i]) - float(exp[key][i])) <= 0.004 for i in range(3))
            )
        elif task_type == "reachability":
            ok = bool(parsed.get("reachable")) == bool(exp["reachable"]) and str(
                parsed.get("suggested_tool") or ""
            ) == str("solve_ik" if exp["reachable"] else "reposition")
        elif task_type == "joint_to_tcp":
            val = parsed.get("tcp_position_m")
            ok = (
                isinstance(val, list)
                and len(val) == 3
                and all(abs(float(val[i]) - float(exp["tcp_position_m"][i])) <= 0.005 for i in range(3))
            )
        elif task_type == "action_displacement":
            val = parsed.get("result_position_m")
            ok = (
                isinstance(val, list)
                and len(val) == 3
                and all(abs(float(val[i]) - float(exp["result_position_m"][i])) <= 0.003 for i in range(3))
            )
        elif task_type == "force_contact":
            ok = (
                parsed.get("diagnosis") == exp["diagnosis"]
                and parsed.get("recommended_action") == exp["recommended_action"]
            )
        elif task_type == "tool_selection":
            ok = parsed.get("tool") == exp["tool"]
        else:
            ok = parsed == exp
        reason = "ok" if ok else "mismatch"
    except Exception as exc:
        ok = False
        reason = f"comparison_error:{exc}"
    return {"correct": bool(ok), "reason": reason, "parsed": parsed}
