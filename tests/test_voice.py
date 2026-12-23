"""Voice subsystem tests (no audio hardware): vocabulary, fuzzy wake matching, controller, optional backends."""

from __future__ import annotations

import numpy as np
import pytest

from zion_agent.config import VoiceConfig
from zion_agent.events import EventBus
from zion_agent.voice import (
    FasterWhisperBackend,
    NullTranscriber,
    PronunciationNormalizer,
    SpeechToTextBackend,
    Transcript,
    VoiceController,
    VoiceError,
    WakeWordBackend,
    build_initial_prompt,
    create_stt_backend,
    create_wakeword_backend,
    normalize_text,
    similarity,
)
from zion_agent.voice.vocabulary import levenshtein, match_wake_word


@pytest.mark.parametrize(
    "text,expected",
    [
        ("  Dum-E, PICK up the RED cube! ", "dum e pick up the red cube"),
        ("Ação, coração!", "acao coracao"),
        ("", ""),
    ],
)
def test_normalize_text(text, expected):
    assert normalize_text(text) == expected


def test_levenshtein_and_similarity():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3 and levenshtein("abc", "") == 3 and levenshtein("abc", "abc") == 0
    assert similarity("dummy", "dum e") > 0.5
    assert similarity("dummy", "dummy") == 1.0 and similarity("abc", "xyz") == 0.0


def make_normalizer(**kw):
    return PronunciationNormalizer("Dum-E", ["dummy", "dum e", "dumme", "dum ee", "dumie"], kw.get("vocabulary", {}))


def test_pronunciation_normalizer_canonicalizes_custom_wake_word():
    n = make_normalizer()
    assert n.canonicalize("Dummy, pick up the red cube") == "Dum-E, pick up the red cube"
    assert n.canonicalize("dum e move home") == "Dum-E move home"
    assert n.canonicalize("Dum-E pick it up") == "Dum-E pick it up"
    # Word boundaries: 'dummyish' or 'dum' must not be replaced.
    assert n.canonicalize("dummyish dum") == "dummyish dum"
    prompt = n.initial_prompt("en")
    assert "Dum-E" in prompt and "Keywords" in prompt
    assert "Dum-E" in n.initial_prompt("pt-BR") and "português" in n.initial_prompt("pt-BR")
    assert "Dum-E" in build_initial_prompt("Dum-E", ["dummy"], ["ReBot", "red cube"])


def test_wake_word_matching_exact_alias_fuzzy_and_thresholds():
    n = make_normalizer()
    m1 = n.match("Dum-E pick up the red cube", sensitivity=0.6)
    assert m1.matched and m1.via == "exact" and m1.remainder == "pick up the red cube" and m1.score == 1.0
    m2 = n.match("Dummy, pick up the red cube.", sensitivity=0.6)
    assert m2.matched and m2.via == "alias" and m2.remainder == "pick up the red cube"
    m3 = n.match("Hey Dum-E, move home", sensitivity=0.6)
    assert m3.matched and m3.via == "exact" and m3.remainder == "move home"
    # Unusual pronunciation not in the alias list -> fuzzy match with a tolerant threshold.
    m4 = n.match("Damie go to the bin", sensitivity=0.5)
    assert m4.matched and m4.via == "fuzzy" and m4.remainder == "go to the bin"
    assert 0.5 <= m4.score < 1.0
    # Same transcript rejected with a stricter sensitivity.
    assert not n.match("Damie go to the bin", sensitivity=0.95).matched
    # No wake word at all.
    m5 = n.match("pick up the red cube and place it in the bin", sensitivity=0.5)
    assert not m5.matched and m5.remainder == ""
    assert not n.match("", sensitivity=0.1).matched
    # Wake word only -> matched with empty command (follow-up turn expected).
    m6 = n.match("Dum-E", sensitivity=0.6)
    assert m6.matched and m6.remainder == ""
    # Canonicalisation + matching compose.
    assert n.match(n.canonicalize("dumme move ready"), sensitivity=0.8).via == "exact"


def test_match_wake_word_function_is_consistent_with_normalizer():
    m = match_wake_word("Dum-E go home", "Dum-E", ["dummy"], sensitivity=0.6)
    assert m.matched and m.remainder == "go home"


class StubWake(WakeWordBackend):
    name = "stub_wake"
    available = True

    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class StubSTT(SpeechToTextBackend):
    name = "stub_stt"
    available = True

    def __init__(self, text="Dummy pick up the red cube"):
        self.text = text
        self.calls = []
        self.closed = False

    def transcribe(self, audio, sample_rate=16000, *, language="en", initial_prompt=""):
        self.calls.append(
            {
                "n_samples": len(audio),
                "sample_rate": sample_rate,
                "language": language,
                "initial_prompt": initial_prompt,
            }
        )
        return Transcript(text=self.text, language=language, confidence=0.9, latency_ms=1.0, provider=self.name)

    def close(self):
        self.closed = True


def test_controller_transcript_pipeline_invokes_callback_and_emits_events():
    bus = EventBus()
    commands = []
    cfg = VoiceConfig(enabled=True, wake_word="Dum-E", wake_aliases=["dummy", "dum e"], sensitivity=0.6, language="en")
    vc = VoiceController(
        cfg,
        on_command=lambda cmd, meta: commands.append((cmd, meta)),
        event_bus=bus,
        wake_backend=StubWake(),
        stt_backend=StubSTT(),
    )
    r = vc.process_transcript("Dummy, pick up the red cube and place it in the green bin.")
    assert r["wake"] is True and r["wake_via"] in ("exact", "alias") and r["canonical"].startswith("Dum-E")
    assert r["command"] == "pick up the red cube and place it in the green bin"
    assert len(commands) == 1 and commands[0][0] == r["command"] and commands[0][1]["language"] == "en"
    kinds = [e.kind for e in bus.history()]
    assert kinds == ["voice.wake", "voice.command"]
    assert bus.history()[1].data["command"] == r["command"]
    # Wake word only: wakes up but does not issue a command.
    r2 = vc.process_transcript("Dum-E")
    assert r2["wake"] is True and r2["command"] == "" and len(commands) == 1
    # No wake word: ignored.
    r3 = vc.process_transcript("pick up the cube")
    assert r3["wake"] is False and len(commands) == 1
    # Brazilian Portuguese language tag is carried through.
    r4 = vc.process_transcript("Dummy pegue o cubo vermelho", language="pt")
    assert r4["wake"] and r4["language"] == "pt" and commands[-1][1]["language"] == "pt"


def test_controller_status_and_optional_backends_are_graceful():
    cfg = VoiceConfig()  # disabled by default
    vc = VoiceController(cfg)
    st = vc.status()
    assert st["enabled"] is False and st["available"] is False and st["listening"] is False
    assert st["wake_word"] == "Dum-E" and "dummy" in st["wake_aliases"] and "Dum-E" in st["initial_prompt"]
    assert "disabled" in st["reason"]
    with pytest.raises(VoiceError) as exc:
        vc.start_listening()
    assert exc.value.code == "unavailable"
    # Enabled but without optional packages: reports each missing piece, never raises.
    cfg2 = VoiceConfig(enabled=True, backend="openwakeword", stt_backend="faster_whisper")
    st2 = VoiceController(cfg2).status()
    assert st2["enabled"] is True and st2["available"] is False
    assert "openwakeword" in st2["reason"].lower() or "sounddevice" in st2["reason"].lower()
    # Backend factories
    assert create_wakeword_backend(VoiceConfig(backend="none")).available is False
    nw = create_wakeword_backend(VoiceConfig(backend="unknown-engine"))
    assert nw.available is False and "No wake-word engine" in nw.reason
    assert create_stt_backend(VoiceConfig(stt_backend="none")).available is False
    assert isinstance(create_stt_backend(VoiceConfig(stt_backend="auto")), (FasterWhisperBackend, NullTranscriber))
    if not create_stt_backend(VoiceConfig(stt_backend="auto")).available:
        assert "faster-whisper" in create_stt_backend(VoiceConfig(stt_backend="auto")).reason
    fw = FasterWhisperBackend("base")
    if not fw.available:
        with pytest.raises(VoiceError) as exc:
            fw.transcribe(np.zeros(1600, dtype=np.float32))
        assert "faster-whisper" in exc.value.message


def test_injected_backends_status_and_stop():
    cfg = VoiceConfig(enabled=True, wake_word="Dum-E", wake_aliases=["dummy"], sensitivity=0.6)
    wake, stt = StubWake(), StubSTT()
    vc = VoiceController(cfg, wake_backend=wake, stt_backend=stt)
    st = vc.status()
    assert st["wake_backend"]["available"] and st["stt_backend"]["available"] and st["initial_prompt"]
    # sounddevice is not installed in the base environment, so live microphone capture is unavailable.
    if not st["audio_input"]:
        assert "sounddevice" in st["reason"] and st["available"] is False
    vc.stop_listening()
    assert wake.closed and stt.closed

    # on_command failures never propagate into the voice pipeline.
    def bad_callback(cmd, meta):
        raise RuntimeError("downstream failure")

    vc2 = VoiceController(cfg, on_command=bad_callback, wake_backend=StubWake(), stt_backend=StubSTT())
    assert vc2.process_transcript("Dum-E move home")["command"] == "move home"
