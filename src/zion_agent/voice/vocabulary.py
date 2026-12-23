"""Wake-word vocabulary, pronunciation hints and fuzzy transcript matching.

The wake word may be an unusual name such as **"Dum-E"** that a speech
recogniser transcribes as "dummy", "dum e", "dumme", ...  This module keeps
wake-word detection and speech transcription separate, and bridges them with:

* a configurable alias list per wake word (``VoiceConfig.wake_aliases``),
* a transcription prompt (:func:`build_initial_prompt`) that biases Whisper-like
  models towards the custom vocabulary,
* fuzzy matching (:func:`match_wake_word`) tolerant of recognition variants,
  controlled by a sensitivity threshold (0..1, higher = stricter).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable


def normalize_text(text: str) -> str:
    """Lowercase, strip accents and punctuation, collapse whitespace."""
    s = unicodedata.normalize("NFKD", str(text or ""))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def levenshtein(a: str, b: str) -> int:
    """Classic Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similarity(a: str, b: str) -> float:
    """Normalised similarity in ``[0, 1]`` (1 = identical)."""
    a, b = normalize_text(a), normalize_text(b)
    if not a and not b:
        return 1.0
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    return 1.0 - levenshtein(a, b) / float(longest)


@dataclass
class WakeMatch:
    """Result of matching a transcript against the wake word."""

    matched: bool
    score: float
    remainder: str
    matched_text: str = ""
    via: str = "fuzzy"  # exact | alias | fuzzy | none


@dataclass
class PronunciationNormalizer:
    """Canonicalises custom vocabulary (e.g. ``dummy -> Dum-E``) in transcripts.

    Args:
        wake_word: Canonical wake word.
        wake_aliases: Known recogniser variants of the wake word.
        vocabulary: Extra canonical term -> list of variants (domain terms,
            robot names, object names).
    """

    wake_word: str = "Dum-E"
    wake_aliases: list[str] = field(default_factory=list)
    vocabulary: dict[str, list[str]] = field(default_factory=dict)

    def variants(self, term: str | None = None) -> list[str]:
        """All known variants for ``term`` (default: the wake word), longest first."""
        if term is None or normalize_text(term) == normalize_text(self.wake_word):
            vs = [self.wake_word, *self.wake_aliases]
        else:
            vs = [term, *self.vocabulary.get(term, [])]
        # Deduplicate by surface form (not normalised form): "Dum-E" and its
        # alias "dum e" normalise identically but match different spellings.
        seen: set[str] = set()
        out: list[str] = []
        for v in sorted(vs, key=lambda x: -len(normalize_text(x))):
            key = str(v).strip().lower()
            if normalize_text(v) and key not in seen:
                seen.add(key)
                out.append(v)
        return out

    def canonicalize(self, text: str) -> str:
        """Replace known variants with their canonical spelling (case-insensitive, word boundaries)."""
        out = str(text or "")
        pairs: list[tuple[str, str]] = []
        for term, variants in [(self.wake_word, self.variants())] + [(k, self.vocabulary[k]) for k in self.vocabulary]:
            for v in variants:
                pairs.append((v, term))
        for variant, term in sorted(pairs, key=lambda p: -len(p[0])):
            pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(variant) + r"(?![A-Za-z0-9])", re.IGNORECASE)
            out = pattern.sub(term, out)
        return out

    def initial_prompt(self, language: str = "en") -> str:
        """Prompt text that biases speech recognition towards the custom vocabulary."""
        terms = [self.wake_word] + list(self.vocabulary.keys())
        if language.lower().startswith("pt"):
            return "Comandos de robótica em português. Palavras-chave: " + ", ".join(terms) + "."
        return "Robotics commands. Keywords: " + ", ".join(terms) + "."

    def match(self, transcript: str, *, sensitivity: float = 0.6) -> WakeMatch:
        """Find the wake word at the start of a transcript.

        Matching order:
            1. exact / alias occurrence in the normalised first words (score 1.0),
            2. fuzzy comparison of the leading 1..N+2 words against the wake
               word and each alias (Levenshtein similarity ≥ ``sensitivity``).

        Args:
            transcript: Raw or partially recognised text.
            sensitivity: Minimum similarity in ``[0, 1]`` (higher = stricter).

        Returns:
            :class:`WakeMatch` with ``remainder`` = the command after the wake word.
        """
        raw_tokens = re.findall(r"[A-Za-zÀ-ÿ0-9'\-]+", str(transcript or ""))
        for i, tok in enumerate(raw_tokens):
            if tok.strip(".").lower() in ("hey", "oi", "ok", "okay") and i == 0 and len(raw_tokens) > 1:
                raw_tokens = raw_tokens[1:]
                break
        norm_tokens = [normalize_text(t) for t in raw_tokens if normalize_text(t)]
        if not norm_tokens:
            return WakeMatch(False, 0.0, "", "", "none")
        variants = self.variants()
        # 1. Exact or alias prefix match.
        for var in variants:
            v_tokens = [normalize_text(t) for t in re.findall(r"[A-Za-zÀ-ÿ0-9'\-]+", var) if normalize_text(t)]
            if v_tokens and norm_tokens[: len(v_tokens)] == v_tokens:
                remainder = " ".join(raw_tokens[len(v_tokens) :]).strip(" ,.!?")
                via = "exact" if normalize_text(var) == normalize_text(self.wake_word) else "alias"
                return WakeMatch(True, 1.0, remainder, " ".join(raw_tokens[: len(v_tokens)]), via)
        # 2. Fuzzy prefix match over short windows.
        max_len = max(len(normalize_text(v).split()) for v in variants) + 2
        best_score, best_k, best_text = 0.0, 0, ""
        for k in range(1, min(len(norm_tokens), max_len) + 1):
            window = " ".join(norm_tokens[:k])
            for var in variants:
                sc = similarity(window, normalize_text(var))
                if sc > best_score:
                    best_score, best_k, best_text = sc, k, " ".join(raw_tokens[:k])
        if best_score >= float(sensitivity):
            remainder = " ".join(raw_tokens[best_k:]).strip(" ,.!?")
            return WakeMatch(True, round(best_score, 4), remainder, best_text, "fuzzy")
        return WakeMatch(False, round(best_score, 4), "", "", "none")


def match_wake_word(
    transcript: str, wake_word: str, aliases: Iterable[str] = (), *, sensitivity: float = 0.6
) -> WakeMatch:
    """Match a transcript against ``wake_word``/``aliases`` (convenience wrapper)."""
    return PronunciationNormalizer(wake_word, list(aliases)).match(transcript, sensitivity=sensitivity)


def build_initial_prompt(
    wake_word: str, aliases: Iterable[str] = (), extra_terms: Iterable[str] = (), language: str = "en"
) -> str:
    """Convenience wrapper building an STT initial prompt from raw lists."""
    vocab = {t: [] for t in extra_terms if t}
    return PronunciationNormalizer(wake_word, list(aliases), vocab).initial_prompt(language)
