# Voice Interaction Design (optional; never required)

Text input is always available; voice is an optional add-on that is disabled by default
(`voice.enabled = false`). The layer is implemented and unit-tested, but live audio was not
exercised on the development machine (no microphone, no optional packages installed).

## Pipeline

```
microphone (sounddevice, 16 kHz mono int16, 80 ms frames)      [optional, not installed]
   → WakeWordBackend.process(frame) → score ≥ sensitivity
        openWakeWord (ONNX, CPU; custom model file for "Dum-E")
        Picovoice Porcupine (access key + custom keyword .ppn)
        Null backend (reports why it is unavailable)
   → record audio until ~0.8 s of silence (energy threshold), max 8 s
   → SpeechToTextBackend.transcribe(pcm, language, initial_prompt)   [faster-whisper int8 CPU]
   → PronunciationNormalizer.canonicalize(transcript)  ("Dummy, pick up…" → "Dum-E, pick up…")
   → fuzzy wake-word match at the start of the transcript
   → command text (wake word removed) → events voice.wake / voice.command → on_command callback
```

Wake-word detection and transcription are deliberately separate backends with separate
configuration, so the wake word can be detected acoustically (custom model) *or* recovered
from the transcript using pronunciation hints and fuzzy matching.

## Unusual pronunciations and custom vocabulary

`VoiceConfig`: `wake_word = "Dum-E"`, `wake_aliases = ["dummy", "dum e", "dumme", "dum ee",
"dumie", "dum-e"]`, `sensitivity = 0.6` (Levenshtein similarity threshold, lower = more
tolerant). `PronunciationNormalizer`:

* canonicalises known variants (word-boundary, case-insensitive, longest first),
* fuzzily matches the first 1..N+2 words of the transcript against the wake word and all
  aliases (handles "Damie go to the bin" at a tolerant threshold),
* builds an STT `initial_prompt` biased toward the vocabulary (`en` and `pt-BR` variants),
* strips an optional leading "hey/oi/ok" before matching.

## Configuration

Voice section of the Configuration view: enable, wake word, recognised variants
(comma-separated), sensitivity, wake-word engine (`auto`/`openwakeword`/`porcupine`/`none`),
custom openWakeWord model path, STT engine (`auto`/`faster_whisper`/`none`), STT model
(`tiny`/`base`/…), language (`en`/`pt`), input device. `VoiceController.status()` reports
availability and the exact missing pieces (engine, STT, sounddevice, disabled).

## Installing the optional pieces (not done here)

```bash
.venv/bin/pip install sounddevice           # microphone capture (PortAudio)
.venv/bin/pip install faster-whisper         # local STT (CTranslate2 int8, CPU)
.venv/bin/pip install openwakeword           # wake word; train or supply a custom "Dum-E" .onnx model
# or: .venv/bin/pip install pvporcupine + Picovoice access key + custom .ppn keyword file
```

`VoiceController.process_transcript()` and `status()` work without any of these and are
covered by tests (`tests/test_voice.py`), including Portuguese language tags and callback
exception isolation. Voice commands are published as `voice.command_received` events for the
operator/future agent.
