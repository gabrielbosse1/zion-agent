"""Load the versioned system prompts in ``configs/prompts/*.md``.

Each file starts with a small header (``name``, ``version``, ``purpose``) followed by the
exact prompt text. ``version`` is bumped by hand for a meaningful change; ``digest``
identifies the exact text and is stored with every dataset and checkpoint, so data made
with another prompt can always be recognised.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

PROMPT_DIR = Path(os.environ.get("ZION_PROMPT_DIR") or Path(__file__).resolve().parents[3] / "configs" / "prompts")


class PromptError(Exception):
    """A prompt file is missing or malformed."""


@dataclass(frozen=True)
class Prompt:
    """One system prompt and its identity."""

    name: str
    version: int
    purpose: str
    text: str

    @property
    def digest(self) -> str:
        """Short SHA-256 of the exact text sent to the model."""
        return hashlib.sha256(self.text.encode()).hexdigest()[:12]

    @property
    def revision(self) -> str:
        """Identifier recorded in provenance, for example ``qwen35@2:1f0c...``."""
        return f"{self.name}@{self.version}:{self.digest}"


def available_prompts() -> list[str]:
    """Names of all prompt files."""
    return sorted(p.stem for p in PROMPT_DIR.glob("*.md") if p.stem != "README")


@lru_cache
def load_prompt(name: str) -> Prompt:
    """Read one prompt file.

    Raises:
        PromptError: the file is missing, has no header, or its name does not match.
    """
    path = PROMPT_DIR / f"{name}.md"
    if not path.is_file():
        raise PromptError(f"Unknown prompt {name!r}; available: {available_prompts()}")
    parts = path.read_text(encoding="utf-8").split("---\n", 2)
    if len(parts) != 3 or parts[0]:
        raise PromptError(f"{path} must start with a '---' header block")
    header = yaml.safe_load(parts[1]) or {}
    text = parts[2].strip()
    if header.get("name") != name or not isinstance(header.get("version"), int) or not text:
        raise PromptError(f"{path}: header needs name: {name}, an integer version, and prompt text")
    return Prompt(name, header["version"], str(header.get("purpose") or ""), text)
