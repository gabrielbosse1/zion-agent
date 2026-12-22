"""Optional voice interaction: wake word + speech-to-text (never required)."""

from .controller import (  # noqa: F401
    FasterWhisperBackend,
    NullTranscriber,
    NullWakeWordBackend,
    OpenWakeWordBackend,
    PorcupineBackend,
    SpeechToTextBackend,
    Transcript,
    VoiceController,
    VoiceError,
    WakeWordBackend,
    create_stt_backend,
    create_wakeword_backend,
)
from .vocabulary import PronunciationNormalizer, WakeMatch, build_initial_prompt, normalize_text, similarity  # noqa: F401
