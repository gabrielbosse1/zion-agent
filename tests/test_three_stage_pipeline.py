"""Tests for the Qwen3.5 three-stage robotics training pipeline."""

from __future__ import annotations

import ast
import json
import re
import zlib
from pathlib import Path

import pytest

from zion_agent.training.evaluation import (
    EvalCase,
    build_evaluation_suite,
    detect_degenerate_output,
    detect_reward_hacking,
    evaluate_suite,
    regression_gate,
    training_stability_metrics,
)
from zion_agent.training.physical_reasoning import (
    evaluate_physical_answer,
    generate_physical_reasoning_rows,
    parse_json_answer,
)
from zion_agent.training.pipeline import (
    export_final_artifacts,
    normalize_pipeline_config,
    prepare_data,
    run_pipeline,
)
from zion_agent.training.prompt_variation import (
    PromptVariationStore,
    apply_prompt_variation,
    build_prompt_variation_set,
    validate_variation_pair,
)
from zion_agent.training.qwen35_chat import (
    build_qwen35_loss_mask,
    parse_qwen35_tool_calls_with_errors,
    select_relevant_tools,
)
from zion_agent.training.sft_formatting import (
    build_auxiliary_sft_samples,
    build_decision_point_samples,
    build_sft_sample_set,
    compact_tool_result,
    validate_sft_sample_basic,
)
from zion_agent.training.stage_grpo import compute_stage2_reward
from zion_agent.training.stage_rl import TokenizedActionCodec, build_stage3_prompt, serialize_observation
from zion_agent.training.stage_sft import cosine_lr

ROOT = Path(__file__).resolve().parents[1]


class FakeQwenXMLTokenizer:
    """Whitespace tokenizer with a Qwen3.5-like XML tool-call chat template."""

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False,
                            enable_thinking=False):
        parts = []
        if tools:
            parts.append("<tools>" + json.dumps(tools, ensure_ascii=False) + "</tools>\n")
        for m in messages:
            role = m["role"]
            if role == "assistant":
                text = str(m.get("content") or "")
                parts.append(f"<|im_start|>assistant\n{text}")
                for c in m.get("tool_calls") or []:
                    fn = c.get("function") if isinstance(c.get("function"), dict) else c
                    name = fn.get("name")
                    args = fn.get("arguments") or {}
                    if isinstance(args, str):
                        args = json.loads(args)
                    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
                    parts.append(f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>")
                parts.append("<|im_end|>\n")
            elif role == "tool":
                parts.append(f"<|im_start|>user\n<tool_response>\n{m.get('content', '')}\n</tool_response><|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{m.get('content', '')}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets = [], []
        for m in re.finditer(r"\S+", text):
            word = m.group(0)
            ids.append((zlib.crc32(word.encode()) % 1000003) + 1)
            offsets.append((m.start(), m.end()))
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def test_prompt_variation_bilingual_semantics_and_splits():
    data = build_prompt_variation_set(ROOT / "datasets" / "grpo_dataset_v2_prompts.json")
    assert data["tasks"] == 31
    assert data["count"] == 589
    store = PromptVariationStore(data)
    for task_id in store.tasks()[:5]:
        variants = store.variants_for(task_id)
        langs = {v.language for v in variants}
        assert langs == {"en", "pt-BR"}
        assert {v.split for v in variants} == {"train", "eval_heldout"}
        assert len({json.dumps(v.semantic_contract, sort_keys=True) for v in variants}) == 1
        base = variants[0]
        for v in variants[1:]:
            assert validate_variation_pair(base, v) == []
        # Train and held-out wording are disjoint structures.
        train_texts = {v.text for v in variants if v.split == "train"}
        eval_texts = {v.text for v in variants if v.split == "eval_heldout"}
        assert train_texts and eval_texts
        assert not (eval_texts & {base.text})


def test_apply_prompt_variation_changes_only_objective():
    data = build_prompt_variation_set(ROOT / "datasets" / "grpo_dataset_v2_prompts.json")
    store = PromptVariationStore(data)
    rows = [json.loads(l) for l in (ROOT / "datasets/grpo_dataset_v2/sft.jsonl").read_text().splitlines() if l.strip()]
    variant = store.variants_for("pick_place", language="pt-BR", split="train")[0]
    changed = apply_prompt_variation(rows[0], variant)
    assert changed["messages"][1]["content"] != rows[0]["messages"][1]["content"]
    assert variant.text in changed["messages"][1]["content"]
    assert changed["messages"][0] == rows[0]["messages"][0]
    assert changed["messages"][2:] == rows[0]["messages"][2:]
    assert changed["tools"] == rows[0]["tools"]
    assert changed["metadata"]["language"] == "pt-BR"


def test_physical_reasoning_rows_valid_bilingual_and_heldout():
    rows = generate_physical_reasoning_rows(seed=3407, n_per_type=4)
    assert rows
    task_types = {r["task_type"] for r in rows}
    assert {"gripper_width", "relative_position", "coordinate_transform", "reachability",
            "joint_to_tcp", "action_displacement", "force_contact", "tool_selection"} <= task_types
    assert all(evaluate_physical_answer(r, r["answer"])["correct"] for r in rows)
    by_pair: dict[str, list[dict]] = {}
    for r in rows:
        by_pair.setdefault(r["pair_id"], []).append(r)
    assert all(len(v) == 2 and {x["language"] for x in v} == {"en", "pt-BR"} for v in by_pair.values())
    assert all(v[0]["answer"] == v[1]["answer"] for v in by_pair.values())
    splits = {r["split"] for r in rows}
    assert splits == {"train", "eval_heldout"}
    # Held-out slice exists even for tiny smoke counts.
    small = generate_physical_reasoning_rows(seed=1, n_per_type=2)
    assert any(r["split"] == "eval_heldout" for r in small)
    assert any(r["split"] == "train" for r in small)


def test_physical_reasoning_grader_rejects_wrong_and_non_json():
    rows = generate_physical_reasoning_rows(seed=3407, n_per_type=2)
    row = next(r for r in rows if r["task_type"] == "gripper_width")
    assert evaluate_physical_answer(row, "not json")["correct"] is False
    wrong = {"tool": "set_gripper", "arguments": {"open_percent": 999.0}}
    assert evaluate_physical_answer(row, json.dumps(wrong))["correct"] is False
    assert parse_json_answer("prefix {\"a\": 1} suffix") == {"a": 1}


def test_qwen35_xml_tool_parse_and_loss_mask_masks_prompt_and_observations():
    tok = FakeQwenXMLTokenizer()
    messages = [
        {"role": "system", "content": "SYSTEM_SECRET_MASK"},
        {"role": "user", "content": "Objective: grasp cube"},
        {"role": "assistant", "content": "Plan: inspect.", "tool_calls": [
            {"id": "c1", "name": "get_robot_state", "arguments": {}},
            {"id": "c2", "name": "get_image", "arguments": {"camera": "overhead"}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "name": "get_robot_state", "content": "{\"ok\":true}"},
        {"role": "tool", "tool_call_id": "c2", "name": "get_image", "content": "{\"ok\":true}"},
        {"role": "assistant", "content": "done"},
    ]
    tools = [{"name": "get_robot_state", "description": "State", "input_schema": {"type": "object", "properties": {}}},
             {"name": "get_image", "description": "Image", "input_schema": {"type": "object", "properties": {"camera": {"type": "string"}}}}]
    res = build_qwen35_loss_mask(messages, tok, tools=tools, label="one_shot", allow_short_think=True)
    assert not res.unlocated
    # Decode selected token ids via id->word map from rendered text.
    rendered = tok.apply_chat_template(messages, tools=tools)
    words = re.findall(r"\S+", rendered)
    id_to_words: dict[int, list[str]] = {}
    for w in words:
        id_to_words.setdefault((zlib.crc32(w.encode()) % 1000003) + 1, []).append(w)
    trained_words = " ".join(id_to_words.get(i, [""])[0] for i, b in zip(res.input_ids, res.loss_mask) if b)
    assert "SYSTEM_SECRET_MASK" not in trained_words
    assert "Objective:" not in trained_words
    assert '{"ok":true}' not in trained_words
    assert "done" not in trained_words
    assert "<function=get_image>" in trained_words
    assert "Plan:" in trained_words
    # Masked recovery call must not train.
    res_rec = build_qwen35_loss_mask(messages, tok, tools=tools, label="recovery",
                                     masked_tool_call_ids=["c1"], allow_short_think=True)
    trained_rec = " ".join(id_to_words.get(i, [""])[0] for i, b in zip(res_rec.input_ids, res_rec.loss_mask) if b)
    assert "get_robot_state" not in trained_rec
    assert "get_image" in trained_rec
    # XML parser rejects malformed call explicitly.
    parsed, errors = parse_qwen35_tool_calls_with_errors(
        "<tool_call><function=move_linear><parameter=x>0.4</parameter></function></tool_call>")
    assert parsed and parsed[0]["arguments"] == {"x": 0.4} and not errors
    parsed_bad, errors_bad = parse_qwen35_tool_calls_with_errors("<tool_call>broken")
    assert not parsed_bad and errors_bad


def test_sft_formatting_decision_points_compact_and_auxiliary():
    rows = [json.loads(l) for l in (ROOT / "datasets/grpo_dataset_v2/sft.jsonl").read_text().splitlines() if l.strip()]
    samples = build_decision_point_samples(rows[0], include_images=False)
    assert len(samples) >= 2
    for s in samples:
        assert validate_sft_sample_basic(s) == []
        assert s["messages"][-1]["role"] == "assistant"
        assert s["metadata"]["train_assistant_indices"] == [len(s["messages"]) - 1]
        assert len(s["tools"]) <= 10
        assert len(json.dumps(s["tools"])) < 15000
        assert all(len(m.get("content", "")) <= 1500 for m in s["messages"] if m["role"] == "user")
        assert "ground_truth" not in json.dumps(s["messages"]).lower()
    # Verbose tool result compacted.
    compact = compact_tool_result(json.dumps({"ok": True, "data": {"depth_grid": {"rows": 2, "cols": 2, "values": [1] * 1000}, "x": 0.3}}))
    assert len(compact) <= 450 and "omitted" in compact
    physical = generate_physical_reasoning_rows(seed=1, n_per_type=2)
    aux = build_auxiliary_sft_samples(physical, max_samples=4)
    assert len(aux) == 4 and all(validate_sft_sample_basic(a) == [] for a in aux)
    assert all(a["metadata"]["auxiliary_target"] and a["metadata"]["synthetic_relational_supervision"] for a in aux)


def test_tool_selection_compacts_schemas():
    rows = [json.loads(l) for l in (ROOT / "datasets/grpo_dataset_v2/sft.jsonl").read_text().splitlines() if l.strip()]
    tools = select_relevant_tools(rows[0]["tools"], ["get_robot_state"], max_tools=6)
    assert len(tools) == 6
    assert tools[0]["function"]["name"] == "get_robot_state"
    assert all("parameters" in t["function"] for t in tools)


def test_evaluation_suite_and_regression_gate():
    physical = generate_physical_reasoning_rows(seed=2, n_per_type=2)
    cases = build_evaluation_suite(physical)
    assert len(cases) > 5
    assert {c.language for c in cases} == {"en", "pt-BR"}

    def generate(case: EvalCase) -> str:
        if case.metadata.get("physical_row") is not None:
            return str(case.metadata["physical_row"]["answer"])
        tool = (case.expected or {}).get("tool", "get_robot_state")
        args = ""
        if tool == "solve_ik":
            args = "<parameter=x>\n0.30\n</parameter>\n<parameter=y>\n0.0\n</parameter>\n<parameter=z>\n0.30\n</parameter>\n"
        elif tool == "set_gripper":
            args = "<parameter=open_percent>\n100\n</parameter>\n"
        return f"<tool_call>\n<function={tool}>\n{args}</function>\n</tool_call>"

    metrics = evaluate_suite(cases, generate)
    assert metrics["overall_accuracy"] == 1.0
    assert metrics["english_accuracy"] == 1.0 and metrics["portuguese_accuracy"] == 1.0
    assert metrics["tool_call_validity"] == 1.0
    assert metrics["degenerate_output"]["degenerate_rate"] == 0.0
    # Regression gate catches drops and degenerate collapse.
    gate = regression_gate(metrics, {**metrics, "overall_accuracy": 0.5})
    assert gate["ok"] is False and any(r["metric"] == "overall_accuracy" for r in gate["regressions"])
    assert regression_gate(metrics, metrics)["ok"] is True
    bad = regression_gate(metrics, {**metrics, "degenerate_output": {"degenerate_rate": 0.9}})
    assert bad["ok"] is False
    # Degenerate output detector.
    assert detect_degenerate_output("")["degenerate"] is True
    assert detect_degenerate_output("a b c d " * 30)["degenerate"] is True
    assert detect_degenerate_output("Plan: inspect state, solve IK, move, verify.")["degenerate"] is False
    # Reward hacking detector flags success claims without verification and loops.
    rollouts = [
        {"completion": "done verified success", "reward": 0.9,
         "verification": {"verified": False, "outcome": "failure"},
         "tool_trace": [{"name": "get_robot_state", "ok": True, "arguments": {}}] * 4},
    ]
    hack = detect_reward_hacking(rollouts)
    assert hack["reward_hacking_detected"] is True
    stab = training_stability_metrics(losses=[1.0, 0.9], kl_values=[0.01, 0.02],
                                      entropy_values=[1.0, 1.0, 0.01], reward_values=[0.1, 0.2],
                                      grad_norms=[0.5], lr_values=[1e-4])
    assert stab["entropy_collapsed"] is True


def test_stage2_reward_and_stage3_codec_pure_functions():
    rew = compute_stage2_reward(
        verification={"verified": True, "outcome": "success", "independent": True},
        tool_trace=[
            {"name": "get_robot_state", "ok": True},
            {"name": "move_linear", "ok": True},
            {"name": "get_image", "ok": True},
        ],
        thinking_text="Plan: inspect, move, verify.",
    )
    assert rew["total"] > 0.8 and rew["rewards"]["task_success"] == 1.0
    fail = compute_stage2_reward(
        verification={"verified": True, "outcome": "failure", "independent": True},
        tool_trace=[{"name": "move_linear", "ok": False, "error": {"code": "unsafe_motion"}}],
    )
    assert fail["rewards"]["task_success"] == 0.0 and fail["rewards"]["safety"] <= 0.0
    codec = TokenizedActionCodec(7, n_bins=5)
    action = [-1.0, -0.5, 0.0, 0.5, 1.0, 0.2, -0.9]
    bins = codec.encode_bins(action)
    assert len(bins) == 7 and all(0 <= b < 5 for b in bins)
    decoded = codec.decode_bins(bins)
    assert decoded.shape == (7,) and decoded.min() >= -1.0 and decoded.max() <= 1.0
    short = codec.decode_bins(bins, action_dim=5)
    assert short.shape == (5,)
    assert codec.token_strings(bins)[0] == "<act_bin_0>"
    prompt = build_stage3_prompt(task="reach", robot_model="rebot_b601_rs",
                                 obs_text=serialize_observation({"tcp_pose": [0.1, 0.2, 0.3, 1, 0, 0, 0],
                                                                 "goal": [0.1, 0.0, 0.0]}),
                                 action_dim=7, n_bins=5)
    assert "rebot_b601_rs" in prompt and "Action dimensions: 7" in prompt
    assert "ground_truth" not in prompt
    # SFT LR schedule warmup + cosine.
    assert cosine_lr(1, total_steps=10, base_lr=1e-3, warmup_steps=2) == pytest.approx(5e-4)
    assert cosine_lr(10, total_steps=10, base_lr=1e-3, warmup_steps=2) == pytest.approx(5e-5)


def test_pipeline_prepare_data_and_orchestration_hooks(tmp_path):
    cfg = normalize_pipeline_config({
        "output_root": str(tmp_path / "run"),
        "data": {"physical_n_per_type": 2, "max_train_rows": 2, "max_auxiliary": 4},
        "eval": {"baseline_before_stage1": False, "max_cases": 3, "max_new_tokens": 5},
    })
    bundle = prepare_data(cfg, repo_root=ROOT, output_dir=tmp_path / "run" / "data")
    assert bundle["manifest"]["prompt_variants"] == 589
    assert bundle["manifest"]["decision_point_samples"] > 0
    assert bundle["manifest"]["eval_cases"] > 0
    assert (tmp_path / "run" / "data" / "prompt_variations.json").is_file()
    assert (tmp_path / "run" / "data" / "sft_samples.jsonl").is_file()

    calls = []

    def fake_stage(name):
        def fn(stage_cfg, data_bundle):
            assert "baseline_metrics" not in stage_cfg, "trainer-only metrics leaked into stage config"
            if name in ("sft", "grpo"):
                assert stage_cfg["max_eval_cases"] == 3
                assert stage_cfg["eval_max_new_tokens"] == 5
            calls.append((name, stage_cfg["output_dir"], len(data_bundle["sft_samples"])))
            ckpt = tmp_path / f"{name}_ckpt"
            ckpt.mkdir(parents=True, exist_ok=True)
            (ckpt / "trainer_state.json").write_text("{}")
            return {"global_step": 1, "final_checkpoint": str(ckpt), "stopped_early": False,
                    "stability": {}, "history": []}
        return fn

    res = run_pipeline(cfg, data_bundle=bundle,
                       stage_hooks={"sft": fake_stage("sft"), "grpo": fake_stage("grpo"), "rl": fake_stage("rl")})
    assert [c[0] for c in calls] == ["sft", "grpo", "rl"]
    assert res["checkpoints"]["sft"].endswith("sft_ckpt")
    assert (tmp_path / "run" / "pipeline_result.json").is_file()
    export = export_final_artifacts(tmp_path / "run")
    assert Path(export["final_dir"]).is_dir()
    assert (Path(export["final_dir"]) / "pipeline_result.json").is_file()


def test_pipeline_respects_stage_toggles_and_early_stop(tmp_path):
    cfg = normalize_pipeline_config({
        "output_root": str(tmp_path / "run2"),
        "stages": {"sft": True, "grpo": True, "rl": False},
        "data": {"physical_n_per_type": 2, "max_train_rows": 1, "max_auxiliary": 2},
        "eval": {"baseline_before_stage1": False},
    })
    bundle = prepare_data(cfg, repo_root=ROOT, output_dir=tmp_path / "run2" / "data")
    seen = []

    def sft_hook(stage_cfg, data_bundle):
        seen.append("sft")
        ckpt = tmp_path / "sft_early"
        ckpt.mkdir(parents=True, exist_ok=True)
        return {"global_step": 1, "final_checkpoint": str(ckpt), "stopped_early": True,
                "stop_reason": "regression_gate", "history": []}

    res = run_pipeline(cfg, data_bundle=bundle, stage_hooks={"sft": sft_hook, "grpo": lambda *a: seen.append("grpo")})
    assert seen == ["sft"]
    assert res["stopped_after"] == "sft"
    assert res["stop_reason"] == "regression_gate"


def test_three_stage_colab_notebook_all_config_first_cell_and_syntax():
    nb_path = ROOT / "notebooks" / "train_qwen35_robotics_three_stage_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 8
    first = "".join(code_cells[0]["source"])
    # All user-configurable values live in the first cell.
    for key in ("MODEL_ID", "MODEL_REVISION", "PUBLIC_REPO_URL", "SOURCE_REPO_URL", "SECRETS",
                "DATASET_REPO_ID", "DATASET_REVISION", "SEED", "CONFIG", "NOTEBOOK_MODE",
                "DEVICE_PREFERENCE", "DTYPE", "INSTALL_PACKAGES", "RUN_BASELINE_EVAL"):
        assert key in first, key
    for stage in ("sft", "grpo", "rl"):
        assert f'"{stage}":' in first
    assert "lora_rank" in first and "kl_coef" in first and "regression_gate" in first
    assert "hf_repo_id" in first and "resume_from" in first
    # Smoke mode must actually exercise baseline/train eval and regression gates.
    assert "RUN_BASELINE_EVAL = True" in first
    assert '"eval_every": 2 if NOTEBOOK_MODE == "smoke" else 25' in first
    assert '"eval_every": 1 if NOTEBOOK_MODE == "smoke" else 5' in first
    assert '"eval_every": 2 if NOTEBOOK_MODE == "smoke" else 64' in first
    assert '"max_cases": 4 if NOTEBOOK_MODE == "smoke" else 64' in first
    assert '"overall_accuracy": 0.75' in first
    blob = "\n".join("".join(c["source"]) for c in code_cells)
    assert "Qwen/Qwen3.5-0.8B" in blob
    assert "gabrielbosse1/zion-agent-qwen35-training" in blob
    assert "from google.colab import userdata" in blob
    assert "GIT_ASKPASS" in blob
    assert "Menagerie" in blob and "git clone https://github.com/google-deepmind/mujoco_menagerie" not in blob
    assert "run_pipeline" in blob and "prepare_data" in blob
    assert "Qwen35LossMaskedCollator" in blob or "build_qwen35_loss_mask" in blob
    # No hardcoded tokens.
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", blob)
    assert not re.search(r"ghp_[A-Za-z0-9]{20,}", blob)
    for cell in code_cells:
        lines = ["pass" if line.lstrip().startswith(("%", "!")) else line
                 for line in "".join(cell["source"]).splitlines()]
        ast.parse("\n".join(lines))
    # Legacy notebook path was upgraded as well.
    legacy = ROOT / "notebooks" / "visionpsy2_mujoco_sft_grpo_t4.ipynb"
    assert legacy.is_file() and "Qwen/Qwen3.5-0.8B" in legacy.read_text(encoding="utf-8")

def test_internal_lora_uses_base_dtype_and_device():
    torch = pytest.importorskip("torch")
    from zion_agent.training.lora_adapter import LoRALinear
    base = torch.nn.Linear(4, 4).to(dtype=torch.float64)
    wrapper = LoRALinear(base, r=2, alpha=4.0, dropout=0.0, seed=1)
    assert wrapper.lora_A.device == base.weight.device
    assert wrapper.lora_A.dtype == torch.float32
    x = torch.randn(2, 4, dtype=torch.float64)
    out = wrapper(x)
    assert out.dtype == torch.float64 and out.shape == (2, 4)
    wrapper.merge()
    assert wrapper(torch.zeros(1, 4, dtype=torch.float64)).dtype == torch.float64
    wrapper.unmerge()
