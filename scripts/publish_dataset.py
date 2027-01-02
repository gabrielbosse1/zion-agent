#!/usr/bin/env python3
"""Publish the organized dataset tree to the private Hugging Face dataset repo.

    python scripts/publish_dataset.py                 # delete stale files, upload, verify
    python scripts/publish_dataset.py --dry-run       # show the plan, change nothing
    python scripts/publish_dataset.py --folder runtime/datasets --repo gabrielbosse9/zion-agent-datasets

The folder contents map to the repo root (the Colab notebook downloads the repo root into
``runtime/datasets``), so the folder is uploaded as-is, never nested. Files that exist remotely
but not locally are deleted first, because ``snapshot_download`` merges and never removes stale
files on its own. The repo must stay private (it contains simulator truth); pass ``--allow-public``
only for a deliberate public release.

Authentication: set ``HF_TOKEN`` in the environment, or run ``hf auth login`` once. The token is
never printed, logged or written to disk. Requires the ``ai`` extra
(``uv sync --locked --extra ai``) for ``huggingface_hub``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

DEFAULT_REPO = "gabrielbosse9/zion-agent-datasets"
KEEP_REMOTE = {".gitattributes"}


def _fail(message: str) -> int:
    print(f"publish_dataset: {message}", file=sys.stderr)
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", default="runtime/datasets", help="organized dataset tree to upload")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face dataset repo id")
    parser.add_argument(
        "--dry-run", action="store_true", help="print the plan (stale deletions, upload size) and change nothing"
    )
    parser.add_argument(
        "--allow-public", action="store_true", help="publish even if the repo is public (overrides the privacy guard)"
    )
    args = parser.parse_args()

    folder = Path(args.folder)
    manifest_path = folder / "manifest.json"
    if not folder.is_dir():
        return _fail(f"dataset folder {folder} does not exist; build it first (see docs/colab_training_guide.md)")
    if not manifest_path.is_file():
        return _fail(f"{manifest_path} is missing; run scripts/datasets.py organize/validate first")
    try:
        revision = str(json.loads(manifest_path.read_text(encoding="utf-8"))["dataset_revision"])
    except (KeyError, TypeError, ValueError) as exc:
        return _fail(f"cannot read dataset_revision from {manifest_path}: {exc}")

    try:
        from huggingface_hub import CommitOperationDelete, HfApi, snapshot_download
    except ImportError:
        return _fail(
            "huggingface_hub is not installed; run `uv sync --locked --extra ai` (or pip install huggingface-hub)"
        )

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    try:
        info = api.dataset_info(args.repo, files_metadata=True)
    except Exception as exc:  # network, auth or repo problems: report, never guess
        return _fail(
            f"cannot read dataset repo {args.repo} ({type(exc).__name__}: {exc}); check HF_TOKEN / hf auth login"
        )

    if not info.private and not args.allow_public:
        return _fail(
            f"refusing to publish simulator truth to public repo {args.repo}; make it private or pass --allow-public"
        )
    if not info.private:
        print(f"warning: {args.repo} is PUBLIC and --allow-public was given", file=sys.stderr)

    local = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    remote = {s.rfilename for s in info.siblings or []}
    stale = sorted(remote - local - KEEP_REMOTE)
    total_bytes = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    print(
        f"repo {args.repo}  revision {revision}  local files {len(local)} ({total_bytes / 1e6:.1f} MB)  stale {len(stale)}"
    )

    if args.dry_run:
        for path in stale[:20]:
            print(f"  would delete stale: {path}")
        if len(stale) > 20:
            print(f"  ... and {len(stale) - 20} more stale files")
        print("dry-run: nothing was changed")
        return 0

    for start in range(0, len(stale), 500):
        chunk = stale[start : start + 500]
        api.create_commit(
            repo_id=args.repo,
            operations=[CommitOperationDelete(path_in_repo=p) for p in chunk],
            repo_type="dataset",
            commit_message="Remove stale dataset files",
        )
        print(f"deleted stale files {start + 1}..{start + len(chunk)}")

    api.upload_folder(
        repo_id=args.repo,
        folder_path=str(folder),
        repo_type="dataset",
        commit_message=f"Update dataset to {revision}",
    )

    got = {s.rfilename for s in api.dataset_info(args.repo, files_metadata=True).siblings or []}
    if got - local - KEEP_REMOTE or local - got:
        return _fail(
            f"upload mismatch: missing={sorted(local - got)[:5]} extra={sorted(got - local - KEEP_REMOTE)[:5]}"
        )

    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(args.repo, repo_type="dataset", local_dir=tmp, token=token)
        downloaded = json.loads((Path(tmp) / "manifest.json").read_text(encoding="utf-8"))["dataset_revision"]
    if str(downloaded) != revision:
        return _fail(f"downloaded revision {downloaded} != local {revision}")
    print(
        f"updated {args.repo} to {revision} ({len(local)} files, {total_bytes / 1e6:.1f} MB; {len(stale)} stale deleted)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
