"""Checkpoint store: atomic writes, verified uploads, discovery and recovery."""

import json
import shutil
from pathlib import Path

import pytest

from zion_agent.training.checkpointing import MANIFEST, CheckpointError, CheckpointStore, verify

IDENTITY = {"model_id": "m", "model_revision": "r", "adapter": {"rank": 16}, "config": "a"}


class FolderHub:
    """Test double of the Hub: a folder, with switchable failures."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.failures = 0
        self.truncate = False

    def files(self):
        import hashlib

        return {
            p.relative_to(self.root).as_posix(): {
                "size": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in self.root.rglob("*")
            if p.is_file()
        }

    def read(self, path):
        return (self.root / path).read_bytes()

    def upload(self, folder, ref):
        if self.failures:
            self.failures -= 1
            raise ConnectionError("network down")
        shutil.copytree(folder, self.root / ref, dirs_exist_ok=True)
        if self.truncate:
            self.truncate = False
            (self.root / ref / "weights.bin").write_bytes(b"x")

    def download(self, ref, target):
        shutil.copytree(self.root / ref, target, dirs_exist_ok=True)

    def delete(self, refs):
        for ref in refs:
            shutil.rmtree(self.root / ref)


def writer(text):
    return lambda folder: (folder / "weights.bin").write_text(text)


@pytest.fixture
def hub(tmp_path):
    return FolderHub(tmp_path / "hub")


def make(root, hub=None, **options):
    return CheckpointStore(root, options.pop("identity", IDENTITY), hub=hub, sleep=lambda s: None, **options)


def test_failed_write_leaves_previous_checkpoint_in_charge(tmp_path):
    store = make(tmp_path / "run")
    store.save("sft", 1, writer("one"))

    def crash(folder):
        (folder / "weights.bin").write_text("half")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        store.save("sft", 2, crash)
    assert store.available() == ["sft/step_000001"]


def test_corrupted_newest_is_skipped_and_explicit_choice_works(tmp_path):
    store = make(tmp_path / "run")
    store.save("sft", 1, writer("one"))
    newest = store.save("sft", 2, writer("two"))
    (newest / "weights.bin").write_text("TWO")
    with pytest.raises(CheckpointError, match="corrupted"):
        verify(newest)
    assert store.resolve("auto").ref == "sft/step_000001"
    assert store.resolve("sft/step_000001").step == 1
    assert store.resolve("none") is None
    with pytest.raises(CheckpointError, match="corrupted"):
        store.resolve("sft/step_000002")


def test_new_machine_resumes_from_hub(tmp_path, hub):
    make(tmp_path / "a", hub).save("grpo", 5, writer("five"))
    found = make(tmp_path / "b", hub).resolve("auto")
    assert (found.ref, (found.path / "weights.bin").read_text()) == ("grpo/step_000005", "five")


def test_upload_is_retried_verified_and_queued(tmp_path, hub):
    store = make(tmp_path / "a", hub, upload_attempts=2)
    hub.failures = 1
    store.save("sft", 1, writer("one"))
    assert not store.pending
    hub.truncate = True  # the first attempt arrives damaged; verification must notice
    store.save("sft", 2, writer("two"))
    assert not store.pending and hub.read("sft/step_000002/weights.bin") == b"two"
    hub.failures = 2
    store.save("sft", 3, writer("three"))  # training continues without the network
    assert store.pending == ["sft/step_000003"]
    hub.failures = 2
    with pytest.raises(CheckpointError, match="not uploaded"):
        store.flush()
    store.flush()
    assert "sft/step_000003/" + MANIFEST in hub.files()


def test_partial_upload_is_not_a_checkpoint(tmp_path, hub):
    make(tmp_path / "a", hub).save("sft", 1, writer("one"))
    (hub.root / "sft/step_000002").mkdir()
    (hub.root / "sft/step_000002/weights.bin").write_text("partial")
    assert make(tmp_path / "b", hub).resolve("auto").ref == "sft/step_000001"


def test_incompatible_model_is_refused_and_other_changes_warn(tmp_path):
    make(tmp_path / "run").save("sft", 1, writer("one"))
    with pytest.raises(CheckpointError, match="incompatible"):
        make(tmp_path / "run", identity={**IDENTITY, "adapter": {"rank": 8}}).resolve("auto")
    store = make(tmp_path / "run", identity={**IDENTITY, "config": "b"})
    assert store.resolve("auto").step == 1 and "config" in store.warnings[0]


def test_going_back_makes_the_new_line_the_newest(tmp_path, hub):
    store = make(tmp_path / "a", hub)
    for step in (1, 2, 3):
        store.save("sft", step, writer(f"old {step}"))
    store.resolve("sft/step_000001")
    store.save("sft", 2, writer("new 2"))
    found = make(tmp_path / "b", hub).resolve("auto")
    assert found.ref == "sft/step_000002" and (found.path / "weights.bin").read_text() == "new 2"


def test_pruning_keeps_the_newest_and_the_best(tmp_path, hub):
    store = make(tmp_path / "a", hub, keep_last=2)
    for step in range(1, 6):
        store.save("sft", step, writer(str(step)), best="sft/step_000001")
    expected = {"sft/step_000001", "sft/step_000004", "sft/step_000005"}
    assert set(store.available()) == expected
    assert {p.rsplit("/", 1)[0] for p in hub.files()} == expected


def test_manifest_records_identity(tmp_path):
    path = make(tmp_path / "run").save("grpo", 32, writer("x"), complete=True)
    manifest = json.loads((path / MANIFEST).read_text())
    assert manifest["identity"] == IDENTITY and manifest["complete"] and "weights.bin" in manifest["files"]


def test_tool_rl_checkpoint_is_tool_use_but_action_rl_is_not(tmp_path):
    from zion_agent.training.checkpointing import verify_tool_user

    def write(folder):
        (folder / "adapter_state.pt").write_bytes(b"x")

    store = CheckpointStore(tmp_path, {})
    assert verify_tool_user(store.save("tool_rl", 1, write))["stage"] == "tool_rl"
    old = store.save("rl", 1, write)
    with pytest.raises(CheckpointError, match="did not teach tool use"):
        verify_tool_user(old)


def test_running_one_stage_at_a_time_keeps_the_same_run_identity():
    from zion_agent.training.pipeline import run_identity
    from zion_agent.training.settings import TrainingConfig

    rtpo = TrainingConfig(stages=["rtpo"])
    rl = TrainingConfig(stages=["rl"])
    assert run_identity(rtpo, "d")["config"] == run_identity(rl, "d")["config"]
    changed = TrainingConfig(stages=["rl"])
    changed.rtpo.max_steps += 1
    assert run_identity(rl, "d")["config"] != run_identity(changed, "d")["config"]
