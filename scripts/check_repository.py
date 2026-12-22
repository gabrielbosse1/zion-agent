#!/usr/bin/env python3
"""Refuse generated artifacts, secrets and stale references in tracked files.

Runs in CI and takes about a second locally:

    python scripts/check_repository.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 30_000_000

IMAGES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg"}
# Images are allowed only as textures of simulation assets.
TEXTURE_FOLDERS = ("library/textures/", "library/external/", "src/zion_agent/sim/assets/")
OBJECT_TEXTURE = re.compile(r"library/objects/[^/]+/textures/")
PREVIEW = re.compile(r"(preview|render|screenshot|thumbnail|contact_sheet)", re.IGNORECASE)
NEVER = {
    ".mp4", ".webm", ".avi", ".mov", ".npy", ".npz", ".db", ".sqlite", ".pt", ".pth", ".ckpt",
    ".safetensors", ".gguf", ".onnx", ".log", ".whl", ".pyc", ".blend1", ".jsonl",
}  # fmt: skip
GENERATED_FOLDERS = ("data/", "datasets/", "runtime/", "outputs/", "models/")
SECRETS = re.compile(
    r"hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{50,}|sk-[A-Za-z0-9_-]{32,}"
    r"|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
THIRD_PARTY = ("src/zion_agent/sim/assets/", "library/external/")  # documents kept as published
TEXT = {".py", ".md", ".yaml", ".yml", ".toml", ".sh", ".bat", ".json", ".ipynb", ".xml", ".txt"}
LINK = re.compile(r"\]\((?!https?:|mailto:|#)([^)\s#]+)(?:#[^)]*)?\)")


def tracked() -> list[str]:
    """Paths known to Git, plus new files that are not ignored."""
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout  # fmt: skip
    return sorted(p for p in out.split("\0") if p and (ROOT / p).is_file())


def check_artifact(path: str) -> str | None:
    """Explain why a file must not be committed, or return None."""
    suffix = Path(path).suffix.lower()
    if path.startswith(GENERATED_FOLDERS) and not path.endswith(".gitkeep"):
        return "generated data belongs in runtime storage"
    if suffix in NEVER:
        return f"{suffix} files are generated or downloaded"
    texture = path.startswith(TEXTURE_FOLDERS) or OBJECT_TEXTURE.match(path)
    if suffix in IMAGES and (not texture or PREVIEW.search(path)):
        return "only textures of simulation assets may be images"
    if (ROOT / path).stat().st_size > MAX_BYTES:
        return f"larger than {MAX_BYTES // 1_000_000} MB"
    return None


def check_text(path: str, text: str) -> list[str]:
    """Secrets anywhere, notebook outputs, and broken relative links in Markdown."""
    problems = ["contains something that looks like a credential"] if SECRETS.search(text) else []
    if path.endswith(".ipynb"):
        cells = json.loads(text)["cells"]
        if any(c.get("outputs") or c.get("execution_count") for c in cells if c["cell_type"] == "code"):
            problems.append("notebook has saved outputs")
    if path.endswith(".md") and not path.startswith(THIRD_PARTY):
        for target in LINK.findall(text):
            if not ((ROOT / path).parent / target).exists():
                problems.append(f"broken link: {target}")
    return problems


def main() -> int:
    """Print every problem and return a non-zero status when there is one."""
    problems = []
    for path in tracked():
        reason = check_artifact(path)
        if reason:
            problems.append(f"{path}: {reason}")
        elif Path(path).suffix.lower() in TEXT:
            found = check_text(path, (ROOT / path).read_text(encoding="utf-8", errors="replace"))
            problems += [f"{path}: {p}" for p in found]
    print("\n".join(problems) or "Repository is clean.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
