"""The one training notebook must stay valid against the code it drives."""

import ast
import json
from pathlib import Path

from zion_agent.config import AppConfig
from zion_agent.training import pipeline, reconstruct

ROOT = Path(__file__).resolve().parents[1]


def test_training_notebook():
    notebooks = list((ROOT / "notebooks").glob("*.ipynb"))
    assert [n.name for n in notebooks] == ["train_zion_agent.ipynb"]
    cells = json.loads(notebooks[0].read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    trees = [ast.parse(source) for source in code]

    # The first code cell holds every setting, and all of them exist.
    assert all(isinstance(node, ast.Assign) for node in trees[0].body)
    values = {node.targets[0].id: ast.literal_eval(node.value) for node in trees[0].body}
    cfg = AppConfig.from_dict({"training": values["TRAINING"]}).training
    assert cfg.checkpoint.resume == "auto" and cfg.checkpoint.hf_repo_id == "gabrielbosse9/zion-agent-checkpoints"

    # Every project name the notebook imports exists.
    modules = {"zion_agent.training.pipeline": pipeline, "zion_agent.training.reconstruct": reconstruct}
    for node in (n for tree in trees for n in ast.walk(tree)):
        if isinstance(node, ast.ImportFrom) and node.module in modules:
            assert all(hasattr(modules[node.module], alias.name) for alias in node.names)
    text = "\n".join(code)
    for path in ("scripts/setup_training.sh", "scripts/trajectories.py", "configs/training_smoke.yaml"):
        assert path in text and (ROOT / path).is_file()
