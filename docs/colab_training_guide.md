# Colab dataset and training guide

Build the verified dataset, update the existing Hugging Face dataset repo in place, then start
training from `notebooks/train_zion_agent.ipynb`. See [datasets.md](datasets.md) for the
trajectory provenance rules and [training.md](training.md) for the three training stages.

## 1. Build the dataset

Install the training environment (`bash scripts/setup_training.sh`) and have the pinned SAM 3.1
weights (`unsloth/sam3.1` at `cd3538905f98152ba184d2791fc5aa5d06e2ae45`) available under
`models/sam3.1`. Rebuild observations from the committed trajectories if you do not already have
verified SAM 3.1 parts:

```bash
python scripts/trajectories.py rebuild --out runtime/dataset
python scripts/trajectories.py vary --count 200 --out runtime/dataset
python scripts/trajectories.py target --count 200 --out runtime/targeted/dataset
```

`vary` adds the short-skill cases in changed scenes (places, colours, layouts, starting poses,
cameras, wording and language) beside the rebuilt trajectory parts; `target` adds whole targeted
tasks. Together with the 55 committed trajectories they are the expanded run-3 dataset. The
notebook's rebuild path runs the same three commands when `EXPAND_WITH_VARIATIONS` is on.

Organize the verified parts into the layout that Colab downloads, build the RTPO preferences and
evaluation cases, and validate everything:

```bash
python scripts/datasets.py organize \
  --parts runtime/dataset/parts --parts runtime/targeted/dataset/parts \
  --out runtime/datasets
python scripts/datasets.py rtpo --rows runtime/datasets/sft/sft.jsonl --out runtime/datasets/rtpo
python scripts/datasets.py evaluation --out runtime/datasets/evaluation
python scripts/datasets.py validate --datasets runtime/datasets
```

Pass several part folders to `--parts` when combining rebuilt trajectories and targeted cases.
Seeds from 10000 up are reserved for evaluation: `organize` puts those rows in
`sft/eval_heldout.jsonl`, not in `sft/sft.jsonl`, and `validate` rejects them in training rows.
Verified successes, recovery demonstrations (a refused or missed call followed by its correction),
and truthful failure/clarification answers (honest refusal of an ambiguous, impossible, unsafe or
unreachable request) stay in separate files and all appear in `sft/sft.jsonl`. Failed and
unverified attempts never enter SFT or RTPO.

The result under `runtime/datasets/` is:

```
manifest.json                       # revision and counts; must be at the repo root
answer_sheets/{category}/*.json     # 16-field verified answer sheets
scenario_configs/*.json             # reproducible scenario and seed
sft/sft.jsonl                       # verified training rows
sft/{success,recovery,truthful_failure}.jsonl
sft/provenance.json                 # confirms all_sam31
sft/media/img_<sha24>.jpg           # opaque content-addressed camera frames
rtpo/preferences.jsonl              # plus train/eval_heldout/chosen/rejected/manifest.json
evaluation/scenarios.jsonl          # held-out cases
rl/trajectory.schema.json           # schema for future RL trajectories
```

Media filenames are content hashes, so model-facing tool results and the production
"Images returned" notice never carry a scenario id, seed or label.

## 2. Update the existing Hugging Face dataset repo

The notebook downloads `HF_DATASET_REPO = "gabrielbosse9/zion-agent-datasets"`, a **private
dataset repo**. Update that repo in place: keep its name, privacy and commit history. Do not
delete and recreate it, so pinned revisions and existing checkpoints keep working.

`snapshot_download(..., local_dir="runtime/datasets")` maps the **repo root** to
`runtime/datasets`. Upload the contents of `runtime/datasets` at the root, not inside a nested
folder. `snapshot_download` merges with files already on disk and never deletes files removed
upstream, so delete stale remote paths before uploading the new tree.

Use a token with write access to the dataset repo from the environment or Colab Secrets. Never
write it to a file, log or notebook.

```bash
python - <<'PY'
import json
import os
import tempfile
from pathlib import Path
from huggingface_hub import CommitOperationDelete, HfApi, snapshot_download

REPO = "gabrielbosse9/zion-agent-datasets"
folder = Path("runtime/datasets")
token = os.environ["HF_TOKEN"]
api = HfApi(token=token)
assert api.dataset_info(REPO).private, "refusing to publish simulator truth to a public repo"

local = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
remote = {s.rfilename for s in api.dataset_info(REPO, files_metadata=True).siblings}
stale = sorted(remote - local - {".gitattributes"})
for start in range(0, len(stale), 500):
    api.create_commit(
        repo_id=REPO,
        operations=[CommitOperationDelete(path_in_repo=p) for p in stale[start : start + 500]],
        repo_type="dataset",
        commit_message="Remove stale dataset files",
    )
revision = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["dataset_revision"]
api.upload_folder(
    repo_id=REPO,
    folder_path=str(folder),
    repo_type="dataset",
    commit_message=f"Update dataset to {revision}",
)
got = {s.rfilename for s in api.dataset_info(REPO, files_metadata=True).siblings}
assert got - local <= {".gitattributes"} and not (local - got), "upload mismatch"
with tempfile.TemporaryDirectory() as tmp:
    snapshot_download(REPO, repo_type="dataset", local_dir=tmp, token=token)
print("updated", REPO, revision)
PY
```

Check the dataset revision printed at the end against `runtime/datasets/manifest.json`.

## 3. Start training in the Colab notebook

1. Open [`notebooks/train_zion_agent.ipynb`](../notebooks/train_zion_agent.ipynb) in Google
   Colab with a GPU.
2. Add `HF_TOKEN` to Colab *Secrets* and enable notebook access. It needs read access to the
   dataset repo and write access to `checkpoint.hf_repo_id`
   (`gabrielbosse9/zion-agent-checkpoints`) so checkpoints survive a disconnect.
3. In the first cell set `DATA_SOURCE = "hf"` (or `"auto"`), keep
   `HF_DATASET_REPO = "gabrielbosse9/zion-agent-datasets"`, and choose `STAGE` (`"sft"`,
   `"rtpo"`, `"rl"` or `"all"`). Set `SMOKE_TEST = True` for a first short check.
4. Run all cells. `ensure_datasets()` downloads the updated dataset into `runtime/datasets`,
   checks `manifest.json`, rebuilds `rtpo/preferences.jsonl` from `sft/sft.jsonl` on every run,
   and validates the tree before any training starts. Checkpoints upload as they are saved;
   rerunning the notebook continues from the newest valid checkpoint.

## Problems

| Symptom | Cause and fix |
|---|---|
| `hf_token_present: False` | Add `HF_TOKEN` to Colab Secrets or the first cell. |
| `No dataset at runtime/datasets` with `DATA_SOURCE="hf"` | `manifest.json` is missing at the repo root, or the token cannot read the private repo. |
| Old rows still appear after an update | Stale remote paths were not deleted, or the Colab runtime still has `runtime/datasets` from an earlier session; remove that local folder and rerun. |
| `SAM 3.1 is required` | The parts were built with the colour segmenter; rebuild with SAM 3.1. Never train on colour-segmented data. |
| `calls [...] which are not in the tool registry` | Tool-name extraction must accept both harness `name` and OpenAI `function.name` schemas (`sft_formatting.py`, `stage_grpo.py`). |
