"""Dataset freshness gate: the stamp forces rebuilds after dataset-affecting commits."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from zion_agent.training import dataset_stamp

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_dataset_freshness.py"


@pytest.fixture(scope="module")
def fingerprints():
    return dataset_stamp.dataset_code_fingerprints()


def test_fingerprints_are_deterministic_and_cover_rebuild_inputs(fingerprints):
    assert dataset_stamp.dataset_code_fingerprints() == fingerprints
    assert set(fingerprints) == {
        "control",
        "observation",
        "verifier",
        "sample_format",
        "prompt",
        "tool_text",
        "tool_schema",
        "harness",
    }
    assert all(fingerprints.values())


def test_code_digest_is_python_version_stable(tmp_path):
    """CI runs 3.12, contributors may run 3.11: 3.12's ast.dump includes
    ``type_params`` on every def/class, which must not change the digest."""
    import ast

    probe = tmp_path / "probe.py"
    probe.write_text("def f(x):\n    '''doc'''\n    return x + 1\n\n\nclass C:\n    pass\n")
    before = dataset_stamp._stable_code_digest([probe])
    patched = []
    try:
        for cls in (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef):
            patched.append((cls, cls._fields))
            cls._fields = cls._fields + tuple(
                name for name in ("type_params", "type_comment") if name not in cls._fields
            )
        # Sanity: the simulation really exposed the volatile fields (on
        # Python >= 3.12 they are already there, which is the point).
        assert all("type_params" in cls._fields for cls, _ in patched)
        after = dataset_stamp._stable_code_digest([probe])
    finally:
        for cls, fields in patched:
            cls._fields = fields
    assert before == after


def test_write_then_check_is_fresh(tmp_path, fingerprints):
    stamp_path = tmp_path / "configs" / "dataset_stamp.json"
    stamp = dataset_stamp.write_stamp(stamp_path)
    assert stamp["schema"] == dataset_stamp.STAMP_SCHEMA
    assert stamp["trajectory_count"] >= 1
    report = dataset_stamp.check_stamp(stamp_path)
    assert report.fresh and report.changed == []
    assert report.current == fingerprints


def test_drifted_stamp_is_stale_with_changed_keys(tmp_path):
    stamp_path = tmp_path / "dataset_stamp.json"
    dataset_stamp.write_stamp(stamp_path)
    stamp = json.loads(stamp_path.read_text())
    stamp["fingerprints"]["control"] = "0" * 20
    stamp_path.write_text(json.dumps(stamp))
    report = dataset_stamp.check_stamp(stamp_path)
    assert not report.fresh and report.changed == ["control"]
    instructions = dataset_stamp.rebuild_instructions(report)
    assert "rebuild" in instructions and "--write-stamp" in instructions


def test_missing_and_malformed_stamp_are_stale(tmp_path):
    assert dataset_stamp.check_stamp(tmp_path / "nope.json").missing
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    report = dataset_stamp.check_stamp(bad)
    assert not report.fresh and report.malformed


def _run_gate(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def test_gate_script_exit_codes(tmp_path):
    stamp_path = tmp_path / "dataset_stamp.json"
    assert _run_gate("--stamp", str(stamp_path)).returncode == 1  # missing
    dataset_stamp.write_stamp(stamp_path)
    fresh = _run_gate("--stamp", str(stamp_path), "--json")
    assert fresh.returncode == 0, fresh.stderr
    assert json.loads(fresh.stdout)["fresh"] is True
    stamp = json.loads(stamp_path.read_text())
    stamp["fingerprints"]["prompt"] = "f" * 20
    stamp_path.write_text(json.dumps(stamp))
    stale = _run_gate("--stamp", str(stamp_path), "--json")
    assert stale.returncode == 1
    assert json.loads(stale.stdout)["changed"] == ["prompt"]
    assert "rebuild" in stale.stderr.lower()


def test_committed_stamp_matches_tree():
    assert dataset_stamp.DEFAULT_STAMP_PATH.is_file()
    report = dataset_stamp.check_stamp()
    assert report.fresh, dataset_stamp.rebuild_instructions(report)


def test_gate_wiring_exists():
    assert (ROOT / ".githooks" / "pre-push").is_file()
    assert "check_dataset_freshness" in (ROOT / ".githooks" / "pre-push").read_text()
    basic = (ROOT / ".github" / "workflows" / "basic.yml").read_text()
    assert "check_dataset_freshness.py" in basic
    workflow = ROOT / ".github" / "workflows" / "dataset-freshness.yml"
    assert workflow.is_file()
    assert "branches: [main]" in workflow.read_text()
    paths = dataset_stamp.dataset_affecting_paths()
    assert "src/zion_agent/tools/control.py" in paths
    assert "src/zion_agent/harness/**" in paths
    assert "configs/dataset_stamp.json" in paths


def test_current_fingerprints_requires_a_started_simulation():
    """Regression (rebuild crash): a missing engine must say so, not 'NoneType' has no attribute 'model'."""
    from types import SimpleNamespace

    from zion_agent.training.trajectories import current_fingerprints

    app = SimpleNamespace(engine=None, robot_error="probe: no engine")
    with pytest.raises(RuntimeError, match="simulation did not start: probe: no engine"):
        current_fingerprints(app, {"task_id": "x"}, [], [])
