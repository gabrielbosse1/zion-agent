"""Optional voice interaction: wake-word detection + speech transcription.

Pipeline (all backends optional and lazily loaded)::

    microphone frames (optional sounddevice)
        -> WakeWordBackend  (openWakeWord / Porcupine / custom)
        -> audio capture until silence
        -> SpeechToTextBackend (faster-whisper, CPU int8, or remote later)
        -> PronunciationNormalizer + wake-word fuzzy match
        -> command text -> on_command callback

Requirements: English (``en``) and Brazilian Portuguese (``pt``), custom wake
words, adjustable sensitivity, unusual pronunciations ("Dum-E" vs "dummy"),
and low-latency local inference where practical.

Voice is **never required**: text input always works.  If optional packages or
a microphone are missing, :meth:`VoiceController.status` reports the reason
and the rest of the harness is unaffected.  Wake-word detection
(``openwakeword`` / ``pvporcupine``) and transcription (``faster-whisper``)
are separate backends with separate models; tests use fakes and mocks only
(no audio hardware in the development environment).
"""

from __future__ import annotations

import importlib.util
import logging
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np

from ..config import VoiceConfig
from ..events import Event, EventBus
from .vocabulary import PronunciationNormalizer, WakeMatch

logger = logging.getLogger(__name__)


class VoiceError(Exception):
    """Voice subsystem error (``unavailable``, ``invalid_state``)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _pkg(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@dataclass
class Transcript:
    """Result of speech transcription."""

    text: str
    language: str = "en"
    confidence: float | None = None
    latency_ms: float = 0.0
    provider: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Wake-word backends
# --------------------------------------------------------------------------- #


class WakeWordBackend:
    """Abstract wake-word detector operating on 16 kHz mono int16 frames."""

    name = "none"
    available = False
    reason = ""

    def process(self, frame_int16: np.ndarray, sample_rate: int = 16000) -> float:
        """Return a detection score in ``[0, 1]`` (or 0) for one audio frame."""
        return 0.0

    def reset(self) -> None:
        """Reset internal state between utterances."""

    def close(self) -> None:
        """Release model resources."""


class NullWakeWordBackend(WakeWordBackend):
    """Placeholder used when no wake-word engine is installed."""

    def __init__(self, reason: str):
        self.reason = reason


class OpenWakeWordBackend(WakeWordBackend):
    """openWakeWord detector (Apache-2.0, ONNX on CPU). Bundled models: alexa, hey_jarvis,
    hey_mycroft, hey_rhasspy; custom wake words use a trained ``.onnx`` model file
    (``VoiceConfig.openwakeword_model_path``)."""

    name = "openwakeword"

    def __init__(self, model_path: str = "", threshold: float = 0.5):
        self.reason = ""
        self.threshold = float(threshold)
        self._model: Any = None
        self._last_score = 0.0
        try:
            from openwakeword.model import Model  # type: ignore

            models = [model_path] if model_path else None
            self._model = (
                Model(wakeword_models=models, inference_framework="onnx")
                if models
                else Model(inference_framework="onnx")
            )
            self.available = True
        except Exception as exc:
            self.reason = (
                f"openWakeWord unavailable ({type(exc).__name__}: {exc}). Install with 'pip install openwakeword' "
                "and provide a custom .onnx wake-word model for 'Dum-E'."
            )
            self.available = False

    def process(self, frame_int16: np.ndarray, sample_rate: int = 16000) -> float:
        if not self.available or self._model is None:
            return 0.0
        try:
            preds = self._model.predict(np.asarray(frame_int16, dtype=np.int16))
            self._last_score = float(max(preds.values())) if preds else 0.0
            return self._last_score
        except Exception as exc:  # pragma: no cover - runtime model error
            self.reason = f"openWakeWord inference failed: {exc}"
            return 0.0

    def close(self) -> None:
        self._model = None


class PorcupineBackend(WakeWordBackend):
    """Picovoice Porcupine wake-word engine (optional; needs an access key and
    a custom keyword file ``.ppn`` for unusual names such as "Dum-E")."""

    name = "porcupine"

    def __init__(
        self, access_key: str = "", keyword_paths: list[str] | None = None, sensitivities: list[float] | None = None
    ):
        self.reason = ""
        self._porcupine: Any = None
        try:
            import pvporcupine  # type: ignore

            if not access_key:
                raise ValueError("missing access key (set PICOVOICE_ACCESS_KEY)")
            self._pv = pvporcupine
            self._porcupine = pvporcupine.create(
                access_key=access_key,
                keyword_paths=keyword_paths or None,
                keywords=None if keyword_paths else ["jarvis"],
                sensitivities=sensitivities or [0.6],
            )
            self.available = True
        except Exception as exc:
            self.reason = f"Porcupine unavailable ({type(exc).__name__}: {exc})."
            self.available = False

    def process(self, frame_int16: np.ndarray, sample_rate: int = 16000) -> float:
        if not self.available or self._porcupine is None:
            return 0.0
        try:
            frame = np.asarray(frame_int16, dtype=np.int16)
            n = self._porcupine.frame_length
            score = 0.0
            for i in range(0, len(frame) - n + 1, n):
                idx = self._porcupine.process(frame[i : i + n])
                if idx >= 0:
                    score = 1.0
            return score
        except Exception as exc:  # pragma: no cover
            self.reason = f"Porcupine inference failed: {exc}"
            return 0.0

    def close(self) -> None:
        try:
            if self._porcupine is not None:
                self._porcupine.delete()
        except Exception:  # pragma: no cover
            pass
        self._porcupine = None


def create_wakeword_backend(cfg: VoiceConfig) -> WakeWordBackend:
    """Create the configured wake-word backend, or a Null backend with a reason."""
    name = (cfg.backend or "auto").lower()
    keyword_paths = (
        [p for p in str(cfg.openwakeword_model_path or "").split(",") if p.strip()]
        if cfg.openwakeword_model_path
        else None
    )
    if name in ("auto", "openwakeword"):
        import os

        if _pkg("openwakeword"):
            backend = OpenWakeWordBackend(cfg.openwakeword_model_path)
            if backend.available or name == "openwakeword":
                return backend
        elif name == "openwakeword":
            return NullWakeWordBackend("openwakeword is not installed (pip install openwakeword).")
    if name in ("auto", "porcupine"):
        import os

        if _pkg("pvporcupine"):
            backend = PorcupineBackend(
                os.environ.get(cfg.porcupine_access_key_env, ""), keyword_paths, [float(cfg.sensitivity)]
            )
            if backend.available or name == "porcupine":
                return backend
        elif name == "porcupine":
            return NullWakeWordBackend("pvporcupine is not installed (pip install pvporcupine).")
    if name != "none":
        return NullWakeWordBackend(
            f"No wake-word engine available for backend={name!r}. Install 'openwakeword' (custom 'Dum-E' model) "
            "or 'pvporcupine' with a custom keyword file; text input and push-to-talk transcripts still work."
        )
    return NullWakeWordBackend("Wake-word backend disabled (backend='none').")


# --------------------------------------------------------------------------- #
# Speech-to-text backends
# --------------------------------------------------------------------------- #


class SpeechToTextBackend:
    """Abstract speech transcriber."""

    name = "none"
    available = False
    reason = ""

    def transcribe(
        self, audio: np.ndarray, sample_rate: int = 16000, *, language: str = "en", initial_prompt: str = ""
    ) -> Transcript:
        raise VoiceError("unavailable", self.reason or "Speech-to-text backend unavailable.")

    def close(self) -> None:
        """Release model resources."""


class NullTranscriber(SpeechToTextBackend):
    def __init__(self, reason: str):
        self.reason = reason


class FasterWhisperBackend(SpeechToTextBackend):
    """faster-whisper (CTranslate2, CPU int8) transcriber, lazily loaded.

    ``tiny``/``base`` models are a few tens to ~150 MB in int8 and run on CPU;
    ``language`` accepts ``en`` or ``pt``.  ``initial_prompt`` carries the
    custom vocabulary (e.g. "Dum-E") to bias recognition.
    """

    name = "faster_whisper"

    def __init__(self, model_name: str = "base", device: str = "cpu", compute_type: str = "int8"):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self._model: Any = None
        self.reason = ""
        self.available = _pkg("faster_whisper")
        if not self.available:
            self.reason = "faster-whisper is not installed (pip install faster-whisper)."

    def _load(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel  # type: ignore

            self._model = WhisperModel(self.model_name, device=self.device, compute_type=self.compute_type)
        return self._model

    def transcribe(
        self, audio: np.ndarray, sample_rate: int = 16000, *, language: str = "en", initial_prompt: str = ""
    ) -> Transcript:
        if not self.available:
            raise VoiceError("unavailable", self.reason)
        t0 = time.perf_counter()
        try:
            model = self._load()
            arr = np.asarray(audio, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if sample_rate != 16000:
                # Linear resampling; adequate for speech features and dependency-free.
                n = int(round(len(arr) * 16000 / float(sample_rate)))
                arr = np.interp(np.linspace(0, len(arr) - 1, n), np.arange(len(arr)), arr).astype(np.float32)
            segments, info = model.transcribe(
                arr, language=language or None, initial_prompt=initial_prompt or None, beam_size=1, vad_filter=True
            )
            text = " ".join(seg.text.strip() for seg in segments).strip()
            return Transcript(
                text=text,
                language=getattr(info, "language", language) or language,
                confidence=getattr(info, "language_probability", None),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                provider=self.name,
            )
        except VoiceError:
            raise
        except Exception as exc:
            raise VoiceError("unavailable", f"faster-whisper transcription failed: {exc}") from exc

    def close(self) -> None:
        self._model = None


def create_stt_backend(cfg: VoiceConfig) -> SpeechToTextBackend:
    """Create the configured speech-to-text backend (or a Null backend with a reason)."""
    name = (cfg.stt_backend or "auto").lower()
    if name in ("auto", "faster_whisper"):
        if _pkg("faster_whisper"):
            return FasterWhisperBackend(cfg.stt_model, device="cpu", compute_type="int8")
        if name == "faster_whisper":
            return NullTranscriber("faster-whisper is not installed (pip install faster-whisper).")
        return NullTranscriber("No local STT engine installed (pip install faster-whisper).")
    return NullTranscriber(f"Speech-to-text backend {name!r} is not available.")


# --------------------------------------------------------------------------- #
# Controller
# --------------------------------------------------------------------------- #


class VoiceController:
    """Coordinates wake-word detection, transcription and command dispatch.

    Args:
        config: Voice settings.
        on_command: Callback invoked with the recognised command text (wake word stripped).
        event_bus: Optional bus for ``voice.*`` events.
        session_id: Session id stamped on events.
        wake_backend: Optional injected wake-word backend (tests).
        stt_backend: Optional injected STT backend (tests).
    """

    def __init__(
        self,
        config: VoiceConfig,
        on_command: Callable[[str, dict[str, Any]], None] | None = None,
        event_bus: EventBus | None = None,
        session_id: str = "",
        *,
        wake_backend: WakeWordBackend | None = None,
        stt_backend: SpeechToTextBackend | None = None,
    ):
        self.config = config
        self.on_command = on_command
        self.events = event_bus
        self.session_id = session_id
        self.normalizer = PronunciationNormalizer(_cfg_wake := config.wake_word, list(config.wake_aliases))
        self._wake: WakeWordBackend | None = wake_backend
        self._stt: SpeechToTextBackend | None = stt_backend
        self._listening = False
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_match: WakeMatch | None = None
        self._last_transcript: Transcript | None = None

    def _emit(self, kind: str, data: dict[str, Any]) -> None:
        if self.events is not None:
            self.events.publish(Event(kind=kind, data=data, source="voice", session_id=self.session_id))

    def _ensure_backends(self) -> None:
        if self._wake is None:
            self._wake = create_wakeword_backend(self.config)
        if self._stt is None:
            self._stt = create_stt_backend(self.config)

    def status(self) -> dict[str, Any]:
        """Availability report for the configuration view."""
        self._ensure_backends()
        assert self._wake is not None and self._stt is not None
        has_audio = _pkg("sounddevice")
        reasons = []
        if not self.config.enabled:
            reasons.append("voice input disabled (enable it in Configuration)")
        if not self._wake.available:
            reasons.append(self._wake.reason or "wake-word engine unavailable")
        if not self._stt.available:
            reasons.append(self._stt.reason or "speech-to-text engine unavailable")
        if not has_audio:
            reasons.append("sounddevice not installed (pip install sounddevice) for microphone capture")
        return {
            "enabled": bool(self.config.enabled),
            "available": bool(self.config.enabled and self._wake.available and self._stt.available and has_audio),
            "listening": self._listening,
            "wake_word": self.config.wake_word,
            "wake_aliases": list(self.config.wake_aliases),
            "sensitivity": float(self.config.sensitivity),
            "wake_backend": {"name": self._wake.name, "available": self._wake.available, "reason": self._wake.reason},
            "stt_backend": {"name": self._stt.name, "available": self._stt.available, "reason": self._stt.reason},
            "audio_input": has_audio,
            "language": self.config.language,
            "initial_prompt": self.normalizer.initial_prompt(self.config.language),
            "reason": "; ".join(reasons) if reasons else "ready",
            "note": "Voice is optional; text input always works.",
        }

    # -- transcript processing (works without any audio backend) ------------ #

    def process_transcript(self, transcript: str, *, language: str | None = None) -> dict[str, Any]:
        """Apply vocabulary canonicalisation and wake-word matching to a transcript.

        If the wake word is present, returns the command after it and invokes
        ``on_command`` (if set) with a non-empty command.  Emits ``voice.wake``
        and ``voice.command`` events.
        """
        canonical = self.normalizer.canonicalize(transcript)
        match = self.normalizer.match(canonical, sensitivity=float(self.config.sensitivity))
        self._last_match = match
        result = {
            "transcript": transcript,
            "canonical": canonical,
            "wake": match.matched,
            "wake_score": match.score,
            "wake_via": match.via,
            "command": match.remainder if match.matched else "",
            "language": language or self.config.language,
        }
        if match.matched:
            self._emit(
                "voice.wake",
                {"wake_word": self.config.wake_word, "score": match.score, "via": match.via, "transcript": transcript},
            )
            if match.remainder:
                self._emit(
                    "voice.command",
                    {"command": match.remainder, "language": result["language"], "transcript": transcript},
                )
                if self.on_command is not None:
                    try:
                        self.on_command(match.remainder, result)
                    except Exception:  # pragma: no cover
                        logger.exception("on_command callback failed")
        return result

    # -- microphone loop (optional) ----------------------------------------- #

    def start_listening(self) -> None:
        """Start the audio loop (requires sounddevice, wake engine and STT)."""
        self._ensure_backends()
        st = self.status()
        if not st["available"]:
            raise VoiceError("unavailable", f"Voice input unavailable: {st['reason']}")
        if self._listening:
            return
        self._stop_evt.clear()
        self._listening = True
        self._thread = threading.Thread(target=self._loop, name="voice-input", daemon=True)
        self._thread.start()
        self._emit("voice.listening", {"wake_word": self.config.wake_word})

    def stop_listening(self) -> None:
        """Stop the audio loop and release audio/model resources."""
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._listening = False
        if self._wake is not None:
            self._wake.close()
        if self._stt is not None:
            self._stt.close()

    def _loop(self) -> None:  # pragma: no cover - requires audio hardware
        import sounddevice as sd  # type: ignore

        assert self._wake is not None and self._stt is not None
        sr = 16000
        frame_len = 1280  # 80 ms
        threshold = float(self.config.sensitivity)
        try:
            with sd.InputStream(
                samplerate=sr, channels=1, dtype="int16", blocksize=frame_len, device=self.config.input_device or None
            ) as stream:
                pre_roll: list[np.ndarray] = []
                while not self._stop_evt.is_set():
                    frame, _ = stream.read(frame_len)
                    mono = frame.reshape(-1)
                    pre_roll = (pre_roll + [mono.copy()])[-8:]
                    score = self._wake.process(mono, sr)
                    if score >= threshold:
                        self._emit("voice.wakeword_detected", {"score": score, "backend": self._wake.name})
                        audio = list(pre_roll)
                        silence_frames = 0
                        max_frames = int(8.0 * sr / frame_len)
                        for _ in range(max_frames):
                            if self._stop_evt.is_set():
                                break
                            f2, _ = stream.read(frame_len)
                            m2 = f2.reshape(-1)
                            audio.append(m2.copy())
                            rms = float(np.sqrt(np.mean((m2.astype(np.float32) / 32768.0) ** 2)))
                            silence_frames = silence_frames + 1 if rms < 0.01 else 0
                            if silence_frames >= 10 and len(audio) > 15:
                                break
                        pcm = np.concatenate(audio).astype(np.float32) / 32768.0
                        try:
                            tr = self._stt.transcribe(
                                pcm,
                                sr,
                                language=self.config.language,
                                initial_prompt=self.normalizer.initial_prompt(self.config.language),
                            )
                        except VoiceError as exc:
                            self._emit("voice.error", {"error": exc.message})
                            continue
                        self._last_transcript = tr
                        self._emit("voice.transcript", tr.to_dict())
                        self.process_transcript(tr.text, language=tr.language)
                        self._wake.reset()
        except Exception as exc:
            self._emit("voice.error", {"error": str(exc)})
            self._listening = False
