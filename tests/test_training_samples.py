"""What reaches the trainer: balanced wordings, exact labels beside pictures, and no stale rows."""

from __future__ import annotations

import json
import re
import time
import zlib
from types import SimpleNamespace

import pytest

from test_three_stage_pipeline import FakeQwenXMLTokenizer
from zion_agent.robots import base as robot_base
from zion_agent.tools import recovery
from zion_agent.training import trajectories as store
from zion_agent.training.dataset_v2 import replay_turns
from zion_agent.training.physical_reasoning import generate_physical_reasoning_rows
from zion_agent.training.prompt_variation import PromptVariationStore, build_prompt_variation_set
from zion_agent.training.qwen35_chat import (
    build_qwen35_labels_for_processor_ids,
    build_qwen35_loss_mask,
    default_full_tools,
)
from zion_agent.training.recording import task_runner
from zion_agent.training.sft_formatting import build_sft_sample_set, build_trajectory_samples

PRODUCTION_TOOL_NAMES = [t["function"]["name"] for t in default_full_tools()]


def _row(task_id: str, **extra):
    call = {"id": "c0", "name": "get_image", "arguments": {}}
    messages = [
        {"role": "system", "content": "prompt"},
        {"role": "user", "content": "Objective: x"},
        {"role": "assistant", "content": "Plan: look.", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c0", "name": "get_image", "content": '{"ok": true}'},
        {"role": "assistant", "content": "Plan: look.", "tool_calls": [{**call, "id": "c1"}]},
    ]
    tools = [
        {"name": n, "description": n, "input_schema": {"type": "object", "properties": {}}}
        for n in PRODUCTION_TOOL_NAMES
    ]
    return {"sample_id": task_id, "messages": messages, "tools": tools, "metadata": {"task_id": task_id}, **extra}


def test_every_task_is_taught_in_every_language():
    variations = PromptVariationStore(build_prompt_variation_set())
    tasks = [r["task_id"] for r in store.load_all()]
    built = build_sft_sample_set([_row(t) for t in tasks], variation_store=variations)
    heard: dict[str, set[str]] = {t: set() for t in tasks}
    for sample in built["samples"]:
        heard[sample["metadata"]["task_id"]].add(sample["metadata"]["language"])
    assert all(languages == {"en", "pt-BR"} for languages in heard.values())
    one = build_sft_sample_set([_row(t) for t in tasks], variation_store=variations, languages=("pt-BR",))
    assert {s["metadata"]["language"] for s in one["samples"]} == {"pt-BR"}


def test_few_auxiliary_samples_still_cover_every_kind_of_question():
    physical = generate_physical_reasoning_rows(seed=3407, n_per_type=12)
    kinds = {r["task_type"] for r in physical}
    built = build_sft_sample_set([_row(f"t{i}") for i in range(8)], physical_rows=physical, auxiliary_ratio=0.5)
    auxiliary = [s for s in built["samples"] if s["metadata"]["auxiliary_target"]]
    assert len(auxiliary) >= len(kinds)
    assert {s["metadata"]["task_type"] for s in auxiliary} == kinds


def test_sft_samples_balance_outcome_target_mass():
    rows = []
    for category, count in (("success", 2), ("recovery", 3), ("truthful_failure", 4)):
        for index in range(count):
            row = _row(f"targeted_{category}_{index:05d}")
            row["metadata"] = {"task_id": f"targeted_{category}", "category": category, "outcome": "success"}
            rows.append(row)
    built = build_sft_sample_set(rows)["samples"]
    mass: dict[str, float] = {}
    for sample in built:
        meta = sample["metadata"]
        weight = float(meta["outcome_weight"])
        assert weight > 0
        mass[meta["category"]] = mass.get(meta["category"], 0.0) + weight * len(meta["train_assistant_indices"])
    assert len(mass) == 3 and max(mass.values()) - min(mass.values()) < 1e-6


def test_a_missing_picture_is_an_error(tmp_path):
    row = _row("t", images=[{"message_index": 3, "path": "media/gone.jpg"}])
    with pytest.raises(FileNotFoundError):
        build_sft_sample_set([row], include_images=True, base_dir=tmp_path)


class MergingTokenizer:
    """Like Qwen's: a full stop and the blank line after it are one token."""

    def apply_chat_template(self, messages, tools=None, enable_thinking=True, **_):
        out = []
        for m in messages:
            calls = "".join(f"<tool_call>{c['function']['name']}</tool_call>" for c in m.get("tool_calls") or [])
            think = f"<think>\n{m['reasoning_content']}\n</think>\n\n" if m.get("reasoning_content") else ""
            out.append(
                f"<|im_start|>{m['role']}\n{think}{m['content']}" + (f"\n\n{calls}" if calls else "") + "<|im_end|>\n"
            )
        return "".join(out)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        found = list(re.finditer(r"<[^>]+>|\.?\n+|\w+|.", text))
        out = {"input_ids": [zlib.crc32(m.group().encode()) for m in found]}
        if return_offsets_mapping:
            out["offset_mapping"] = [m.span() for m in found]
        return out


def test_labels_beside_pictures_are_those_of_the_plain_text():
    tok, messages = MergingTokenizer(), _row("t")["messages"]
    # Only the second of two identical turns is a target.
    plain = build_qwen35_loss_mask(messages, tok, train_assistant_indices=[4])
    picture, padding = [1, 2, 2, 2, 3], [0, 0]
    at = plain.input_ids.index(zlib.crc32(b"tool")) + 2
    ids = plain.input_ids[:at] + picture + plain.input_ids[at:] + padding
    got = build_qwen35_labels_for_processor_ids(ids, messages, tok, train_assistant_indices=[4])
    assert not got["unlocated"]
    assert got["loss_mask"] == plain.loss_mask[:at] + [0] * 5 + plain.loss_mask[at:] + [0, 0]
    assert sum(plain.loss_mask) > 4


def test_the_model_learns_to_end_its_turns_and_to_stop():
    row = _row("t")
    row["messages"] += [
        {"role": "tool", "tool_call_id": "c1", "name": "get_image", "content": '{"ok": true}'},
        {"role": "assistant", "content": "Plan: verified."},
    ]
    (sample,) = build_sft_sample_set([row])["samples"]
    targets = sample["metadata"]["train_assistant_indices"]
    mask = build_qwen35_loss_mask(sample["messages"], MergingTokenizer(), train_assistant_indices=targets)
    # The plan trains inside <think>; the span runs to the tool call, so it also teaches
    # closing the think block and the separator the template puts before the call.
    turn = "Plan: look.\n</think>\n\n\n\n<tool_call>get_image</tool_call><|im_end|>"
    assert [s.text for s in mask.spans if s.kind == "short_plan"] == ["Plan: look.\n</think>\n\n\n\n"] * 2
    assert "".join(s.text for s in mask.spans) == turn * 2 + "Plan: verified.<|im_end|>"
    assert mask.loss_mask.count(1) == sum(len(MergingTokenizer()(s.text)["input_ids"]) for s in mask.spans)


@pytest.mark.integration
def test_new_perception_code_makes_rebuilt_rows_stale(tmp_path, monkeypatch):
    with task_runner("table_button_press", tmp_path) as runner:
        tools = runner.tool_definitions()

        def fingerprints():
            return store.current_fingerprints(runner.app, runner.task, tools, ["localize_object"])

        before = fingerprints()
        real = store._code_digest

        def edited(paths):
            paths = list(paths)
            return real(paths) + ("edited" if any(p.name == "spatial.py" for p in paths) else "")

        monkeypatch.setattr(store, "_code_digest", edited)
        verdict = store.assess(before, fingerprints())
    assert (verdict.trajectory, verdict.observation, verdict.sample) == (store.VALID, store.STALE, store.STALE)


@pytest.mark.integration
def test_a_slow_computer_replays_a_guarded_push_the_same_way(tmp_path, monkeypatch):
    clock = iter(range(0, 10**9, 5))  # every look at the clock finds five seconds gone
    slow = type("Slow", (), {"monotonic": staticmethod(lambda: float(next(clock))), "time": time.time})
    monkeypatch.setattr(robot_base, "time", slow)
    monkeypatch.setattr(recovery, "time", slow, raising=False)  # the skill itself must not look at a clock either
    record = store.load("table_button_press")
    with task_runner(record["task_id"], tmp_path) as runner:
        replay = replay_turns(runner, record["turns"], record["seeds"], final_text=record["final_text"])
    assert replay.success, replay.failure_reason


class _PlainChat:
    """Keeps a chat as JSON, so that two prompts can be compared piece by piece."""

    def apply_chat_template(self, messages, tools=None, **_):
        for m in messages:
            for c in m.get("tool_calls") or []:
                c.pop("id")
            m.pop("tool_call_id", None)
        text = json.dumps([tools, messages])
        # Wall-clock tracker telemetry jitters between any two runs (the targeted
        # cases scrub the same CLOCK_FIELDS); it is not part of prompt parity.
        text = re.sub(r'\\?"track_velocity_m_s\\?": \[[^\]]*\]', r"\"track_velocity_m_s\": [0, 0, 0]", text)
        text = re.sub(r'\\?"last_seen_ts\\?": [0-9.]+', r"\"last_seen_ts\": 0", text)
        return text

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [0]}


def _as_qwen_writes(message) -> str:
    """The text that the chat template of Qwen3.5 makes of an answer, and that training therefore teaches."""
    text = message["content"]
    if message.get("reasoning_content"):
        text = f"<think>\n{message['reasoning_content']}\n</think>\n\n{text}"
    for call in message.get("tool_calls") or []:
        text += f"\n\n<tool_call>\n<function={call['name']}>\n"
        for name, value in call["arguments"].items():
            shown = json.dumps(value) if isinstance(value, (dict, list)) else str(value)
            text += f"<parameter={name}>\n{shown}\n</parameter>\n"
        text += "</function>\n</tool_call>"
    return text.strip()


# One arm; two arms and a mistake about their names; a mistake in the first of the tool's arguments.
@pytest.mark.parametrize("task_id", ["bench_stop_button", "dual_hub_usb", "bench_knob_2"])
def test_a_rollout_reads_what_training_taught(task_id, tmp_path, monkeypatch):
    """The same episode, once as a training sample and once played: every prompt has to be the same."""
    from zion_agent.training import reconstruct, stage_grpo
    from zion_agent.training.tool_env import ToolTaskEnvironment

    monkeypatch.setattr(reconstruct, "TARGET_TOLERANCE_M", 1.0)  # the colour segmenter finds other parts than SAM 3.1
    record = store.load(task_id)
    reconstruct.rebuild_task(record, tmp_path / "parts", allow_non_sam=True)
    row = json.loads(next((tmp_path / "parts").rglob("sft.jsonl")).read_text(encoding="utf-8").splitlines()[0])
    [sample] = build_trajectory_samples(row)
    answers = [_as_qwen_writes(m) for m in sample["messages"] if m["role"] == "assistant"]
    assert any("\nTrue\n" in a for a in answers)
    playing = iter(answers)
    monkeypatch.setattr(stage_grpo, "_generate_text", lambda *_, **__: (next(playing), [0], [0]))
    env = ToolTaskEnvironment(record["task_id"], data_dir=tmp_path / "env", allow_test_provider=True)
    try:
        rollout = stage_grpo.collect_grpo_rollout(
            env,
            SimpleNamespace(tokenizer=_PlainChat(), model=None),
            task_id=record["task_id"],
            seed=record["seeds"]["scene_seed"],
            max_turns=len(answers),
            scene_options={"objective": record["objective"]},
        )
    finally:
        env.close()
    assert rollout["verification"]["outcome"] == "success"
    taught = sample["messages"][:-1]
    read = json.loads(rollout["segments"][-1]["prompt_text"])
    same = json.loads(stage_grpo.render_qwen35_chat(taught, _PlainChat(), tools=sample["tools"])[0])
    assert read[0] == same[0] and json.dumps(read[0]) == json.dumps(same[0])  # the order of the keys counts too
    assert len(read[1]) == len(same[1])
    for index, (one, other) in enumerate(zip(read[1], same[1], strict=True)):
        played, taught = json.dumps(one), json.dumps(other)
        if played != taught:
            at = next(i for i, (x, y) in enumerate(zip(played, taught)) if x != y)
            window = slice(max(0, at - 120), at + 200)
            raise AssertionError(
                f"message {index} differs at character {at}: played {played[window]!r} != taught {taught[window]!r}"
            )


def test_a_refused_call_is_shown_but_not_taught(tmp_path, monkeypatch):
    """The model has to see a mistake and its error, and learn only the call that corrects it."""
    from zion_agent.training import reconstruct

    monkeypatch.setattr(reconstruct, "TARGET_TOLERANCE_M", 1.0)
    record = store.load("bench_drawer_3")
    reconstruct.rebuild_task(record, tmp_path / "parts", allow_non_sam=True)
    row = json.loads(next((tmp_path / "parts").rglob("sft.jsonl")).read_text(encoding="utf-8"))
    [sample] = build_trajectory_samples(row)
    calls = [c for m in sample["messages"] for c in m.get("tool_calls") or []]
    [wrong] = [c for c in calls if c["arguments"].get("robot") == 0]
    answer = next(m["content"] for m in sample["messages"] if m.get("tool_call_id") == wrong["id"])
    assert json.loads(answer)["error"]["code"] == "unknown_arm" and "main" in answer
    result = build_qwen35_loss_mask(
        sample["messages"],
        FakeQwenXMLTokenizer(),
        tools=sample["tools"],
        label=sample["metadata"]["label"],
        masked_tool_call_ids=sample["metadata"]["masked_tool_call_ids"],
        train_assistant_indices=sample["metadata"]["train_assistant_indices"],
    )
    taught = [s.call_id for s in result.spans if s.kind == "tool_call"]
    assert not result.unlocated and taught == [c["id"] for c in calls if c is not wrong]


@pytest.mark.parametrize("change", ["accepted", "other error", "unmarked"])
def test_a_recorded_mistake_must_be_refused_again(change, tmp_path):
    record = store.load("bench_drawer_3")
    [wrong] = [c for t in record["turns"] for c in t["calls"] if "refused" in c]
    if change == "accepted":
        wrong["arguments"] = {}
    elif change == "other error":
        wrong["refused"] = "unknown_camera"
    else:
        del wrong["refused"]
        assert store.validate(record), "the label no longer fits"
    with task_runner(record["task_id"], tmp_path) as runner:
        replay = replay_turns(runner, record["turns"], record["seeds"])
    assert not replay.success and "get_robot_state" in replay.failure_reason


def test_all_visible_images_are_kept_without_a_cap_or_duplicates(tmp_path):
    from PIL import Image

    media = tmp_path / "media"
    media.mkdir()
    refs = []
    for index in range(3):
        name = f"img{index}.jpeg"
        Image.new("RGB", (8, 6), (index * 40, 20, 30)).save(media / name)
        refs.append({"message_index": 3 if index < 2 else 4, "path": f"media/{name}", "kind": "tool_result_image"})
    row = _row("t", images=refs)
    # The row index and message attachments describe the same pictures.
    row["messages"][3]["images"] = [{"path": refs[0]["path"], "kind": "tool_result_image"}]
    row["messages"].insert(
        4,
        {
            "role": "user",
            "content": "Images returned",
            "images": [{"path": refs[2]["path"], "kind": "tool_result_image"}],
        },
    )
    samples = build_trajectory_samples(row, variations=[None], include_images=True, base_dir=tmp_path)
    assert len(samples) == 1
    sample = samples[0]
    assert len(sample["images"]) == 3
    assert len(sample["images_by_message"][3]) == 2
    assert len(sample["images_by_message"][4]) == 1
    from zion_agent.training.qwen35_collator import _load_images_for_sample

    loaded = _load_images_for_sample(sample, tmp_path)
    assert {k: len(v) for k, v in loaded.items()} == {3: 2, 4: 1}


def test_model_facing_messages_preserve_production_content(tmp_path):
    from PIL import Image

    media = tmp_path / "media"
    media.mkdir()
    Image.new("RGB", (8, 6), (10, 20, 30)).save(media / "targeted_one_bin_00003__one_shot_001.jpg")
    row = _row("targeted_one_bin_00003__one_shot")
    # Production writes the "Images returned" notice with the picture's meaning, not its local file
    # path. SFT shows the model the same scrubbed words, so training and deployment match.
    notice_content = "Images returned by the tool call(s) above: get_image: [image]"
    row["messages"].insert(
        3,
        {
            "role": "user",
            "content": notice_content,
            "images": [{"path": "media/targeted_one_bin_00003__one_shot_001.jpg"}],
        },
    )
    row["images"] = [
        {"message_index": 3, "path": "media/targeted_one_bin_00003__one_shot_001.jpg", "kind": "tool_result_image"}
    ]
    (sample,) = build_trajectory_samples(row, variations=[None], include_images=True, base_dir=tmp_path)
    # The notice is the production wording with the file path scrubbed; no path reaches the model.
    assert any(m.get("content") == notice_content for m in sample["messages"])
    assert not any("media/" in str(m.get("content") or "") for m in sample["messages"])
    # With images kept, the image is still collected and attached.
    (with_images,) = build_trajectory_samples(row, variations=[None], include_images=True, base_dir=tmp_path)
    assert len(with_images["images_by_message"][3]) == 1
    notices = [
        m["content"] for m in with_images["messages"] if m["role"] == "user" and "Images returned" in m["content"]
    ]
    assert notices == [notice_content]


def test_collator_image_loading_fails_closed_for_missing_or_broken_images(tmp_path):
    from zion_agent.training.qwen35_collator import _load_images_for_sample

    sample = {"sample_id": "s1", "images": [{"message_index": 2, "path": "media/gone.jpg"}]}
    with pytest.raises(FileNotFoundError, match="gone.jpg"):
        _load_images_for_sample(sample, tmp_path)
    media = tmp_path / "media"
    media.mkdir()
    (media / "broken.jpg").write_bytes(b"not an image")
    broken = {"sample_id": "s2", "images": [{"message_index": 2, "path": "media/broken.jpg"}]}
    with pytest.raises(ValueError, match="could not be read"):
        _load_images_for_sample(broken, tmp_path)


def test_processor_failure_does_not_drop_loaded_images(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from PIL import Image

    from zion_agent.training.qwen35_collator import Qwen35LossMaskedCollator

    media = tmp_path / "media"
    media.mkdir()
    Image.new("RGB", (8, 6), (10, 20, 30)).save(media / "ok.jpg")

    class Tok:
        def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **_):
            return "<|im_start|>user\nhello<|im_end|>\n"

        def __call__(self, *args, **options):
            return {"input_ids": [[1]]}

    class Processor:
        def __call__(self, **kwargs):
            raise RuntimeError("bad images")

    collator = Qwen35LossMaskedCollator(
        Processor(), tokenizer=Tok(), base_dir=tmp_path, include_images=True, max_length=None
    )
    sample = {
        "sample_id": "s",
        "messages": [{"role": "user", "content": "Objective: x"}],
        "tools": [],
        "images": [{"message_index": 0, "path": "media/ok.jpg"}],
        "images_by_message": {},
        "metadata": {"label": "one_shot", "train_assistant_indices": [0]},
    }
    with pytest.raises(RuntimeError, match="refusing to drop pictures"):
        collator([sample])


def test_a_long_sample_is_left_out_not_stopped_and_documented(tmp_path):
    from pathlib import Path

    docs = (Path(__file__).resolve().parents[1] / "docs" / "training.md").read_text(encoding="utf-8")
    assert "left out" in docs and "stops the run instead of losing its beginning" not in docs


def test_built_sft_tools_match_full_registry_and_eval_tools():
    import json

    from zion_agent.training.evaluation import make_tool_selection_cases
    from zion_agent.training.qwen35_chat import default_full_tools

    full = default_full_tools()
    row = _row("tools_match")
    row["tools"] = full
    (sample,) = build_trajectory_samples(row)
    evaluation = make_tool_selection_cases()[0].tools
    assert json.dumps(sample["tools"], sort_keys=True) == json.dumps(full, sort_keys=True)
    assert json.dumps(full, sort_keys=True) == json.dumps(evaluation, sort_keys=True)


def test_auxiliary_rows_are_not_duplicated_and_samples_record_language():
    physical = generate_physical_reasoning_rows(seed=3407, n_per_type=12)
    train_rows = [r for r in physical if r["split"] == "train"]
    assert len(train_rows) == 102
    rows = [_row(f"t{i}") for i in range(60)]
    built = build_sft_sample_set(rows, physical_rows=physical, auxiliary_ratio=0.9, max_auxiliary=400)["samples"]
    auxiliary = [s for s in built if s["metadata"].get("auxiliary_target")]
    assert len(auxiliary) == len(train_rows), "auxiliary mixing must cap at available train rows"
    assert len({s["sample_id"] for s in auxiliary}) == len(auxiliary)
    assert all(s["metadata"].get("language") in ("en", "pt-BR") for s in built)


def test_image_metadata_captions_are_generic_and_production_notice_is_preserved(tmp_path):
    from PIL import Image

    media = tmp_path / "media"
    media.mkdir()
    path = "media/targeted_one_bin_00003__one_shot_001.jpg"
    Image.new("RGB", (8, 6), (10, 20, 30)).save(tmp_path / path)
    row = _row("targeted_one_bin_00003__one_shot")
    notice = f"Images returned by the tool call(s) above: get_image: {path}"
    row["messages"].insert(
        3,
        {
            "role": "user",
            "content": notice,
            "images": [{"path": path, "caption": f"get_image: {path}"}],
        },
    )
    row["images"] = [
        {
            "message_index": 3,
            "path": path,
            "caption": f"get_image: {path}",
            "kind": "tool_result_image",
        }
    ]
    (sample,) = build_trajectory_samples(row, variations=[None], include_images=True, base_dir=tmp_path)
    ref = sample["images"][0]
    # The dataset-metadata caption stays generic (not model-facing).
    assert ref["caption"] == "image"
    assert ref["kind"] == "tool_result_image"
    assert "targeted_" not in ref["caption"] and "one_shot" not in ref["caption"]
    # The path must remain loadable.
    assert (tmp_path / ref["path"]).is_file()
    # The model sees the production "Images returned" notice with the file path scrubbed out.
    scrubbed = "Images returned by the tool call(s) above: get_image: [image]"
    assert any(m.get("content") == scrubbed for m in sample["messages"])
    assert not any("media/" in str(m.get("content") or "") for m in sample["messages"])


def test_validate_organized_dataset_checks_every_row(tmp_path):
    from zion_agent.training import notebook_validation

    root = tmp_path / "datasets"
    (root / "sft").mkdir(parents=True)
    valid = []
    for index in range(5):
        row = _row(f"targeted_one_bin_{index:05d}")
        row["metadata"] = {
            "task_id": "targeted_one_bin",
            "category": "success",
            "verified": True,
            "dataset_split": "train",
        }
        valid.append(row)
    bad = _row("targeted_one_bin_00005")
    bad["messages"][2]["tool_calls"][0]["name"] = "teleport_robot"  # not in the deployed registry
    bad["metadata"] = {
        "task_id": "targeted_one_bin",
        "category": "success",
        "verified": True,
        "dataset_split": "train",
    }
    rows = [*valid, bad]
    (root / "sft" / "sft.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    (root / "sft" / "provenance.json").write_text(
        json.dumps({"all_sam31": True, "dataset_revision": "test"}), encoding="utf-8"
    )
    (root / "manifest.json").write_text(json.dumps({"counts": {"total": len(rows)}}), encoding="utf-8")
    report = notebook_validation.validate_organized_dataset(root)
    assert not report["ok"] and any("SFT sample formatting failed" in e for e in report["errors"])
