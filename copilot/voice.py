"""Optional, local-first audio adapters for the RetailIQ Copilot.

Audio is decoded in memory. Speech recognition requires an explicitly downloaded
local MLX Whisper model; this module never resolves a remote model identifier.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Protocol

import numpy as np


MAX_AUDIO_BYTES = 2 * 1024 * 1024
MAX_AUDIO_SECONDS = 30
MAX_TRANSCRIPT_CHARS = 1000
MAX_SPEECH_CHARS = 1200
TARGET_SAMPLE_RATE = 16_000
VOICE_DOMAIN_PROMPT = (
    "RetailIQ, retail analytics, KPI, revenue, sales, units sold, products, categories, "
    "forecast, forecasting readiness, MAE, RMSE, Random Forest, KNN, model evaluation."
)


class VoiceUnavailable(RuntimeError):
    """A safe, user-displayable voice capability error."""


class SpeechToTextProvider(Protocol):
    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str: ...


class TextToSpeechProvider(Protocol):
    def synthesize(self, text: str) -> bytes: ...


def decode_wav(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """Validate a short PCM WAV and return normalized mono 16 kHz float audio."""
    if not isinstance(audio_bytes, bytes) or not audio_bytes:
        raise VoiceUnavailable("No audio was received. Record a short clip and try again.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise VoiceUnavailable("Audio is over the 2 MiB limit. Record a shorter clip.")
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wav:
            channels, width, rate, count, compression = (
                wav.getnchannels(), wav.getsampwidth(), wav.getframerate(),
                wav.getnframes(), wav.getcomptype(),
            )
            if compression != "NONE" or channels not in (1, 2) or width not in (1, 2, 3, 4):
                raise VoiceUnavailable("Use an uncompressed mono or stereo PCM WAV recording.")
            if rate < 8_000 or rate > 96_000 or count <= 0:
                raise VoiceUnavailable("The audio sample format is not supported.")
            if count / rate > MAX_AUDIO_SECONDS:
                raise VoiceUnavailable("Audio is over the 30 second limit. Record a shorter clip.")
            raw = wav.readframes(count)
    except VoiceUnavailable:
        raise
    except (wave.Error, EOFError, OSError):
        raise VoiceUnavailable("The audio could not be read. Record a new clip and try again.") from None
    if len(raw) != count * channels * width:
        raise VoiceUnavailable("The audio recording is incomplete. Record a new clip and try again.")

    if width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        values = packed[:, 0].astype(np.int32) | (packed[:, 1].astype(np.int32) << 8) | (packed[:, 2].astype(np.int32) << 16)
        values = (values ^ 0x800000) - 0x800000
        samples = values.astype(np.float32) / 8388608.0
    else:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    if channels == 2:
        samples = samples.reshape(-1, 2).mean(axis=1)
    if rate != TARGET_SAMPLE_RATE:
        length = max(1, round(len(samples) * TARGET_SAMPLE_RATE / rate))
        old_positions = np.arange(len(samples), dtype=np.float32)
        new_positions = np.linspace(0, len(samples) - 1, length, dtype=np.float32)
        samples = np.interp(new_positions, old_positions, samples).astype(np.float32)
    return np.ascontiguousarray(np.clip(samples, -1.0, 1.0), dtype=np.float32), TARGET_SAMPLE_RATE


class MlxWhisperProvider:
    """Lazy MLX Whisper adapter that only loads a configured local model folder."""

    def __init__(self, model_path: str | Path | None = None):
        configured_path = model_path or os.getenv("RETAILIQ_VOICE_MODEL_PATH")
        self.model_path = Path(configured_path).expanduser() if configured_path else None

    def transcribe(self, audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> str:
        if self.model_path is None or not self.model_path.is_dir():
            raise VoiceUnavailable(
                "Local speech recognition is not set up. Install the optional voice requirements and configure a local Whisper model path."
            )
        try:
            import mlx_whisper

            response = mlx_whisper.transcribe(
                audio, path_or_hf_repo=str(self.model_path), language="en",
                temperature=0, condition_on_previous_text=False, verbose=None,
                initial_prompt=VOICE_DOMAIN_PROMPT,
            )
            transcript = response.get("text", "") if isinstance(response, dict) else ""
        except ImportError:
            raise VoiceUnavailable("Local speech recognition is unavailable. Install requirements-voice-macos.txt.") from None
        except Exception:
            raise VoiceUnavailable("Local speech recognition could not process this clip. Try a clearer, shorter recording.") from None
        transcript = " ".join(str(transcript).split())
        if not transcript:
            raise VoiceUnavailable("No speech was detected. Try speaking closer to the microphone.")
        return transcript[:MAX_TRANSCRIPT_CHARS]


def transcribe_wav(audio_bytes: bytes, provider: SpeechToTextProvider | None = None) -> str:
    audio, rate = decode_wav(audio_bytes)
    try:
        transcript = (provider or MlxWhisperProvider()).transcribe(audio, rate)
    except VoiceUnavailable:
        raise
    except Exception:
        raise VoiceUnavailable("Speech recognition could not process this clip. Try again with a shorter recording.") from None
    if not isinstance(transcript, str) or not transcript.strip():
        raise VoiceUnavailable("No speech was detected. Try speaking closer to the microphone.")
    return " ".join(transcript.split())[:MAX_TRANSCRIPT_CHARS]


class MacSayProvider:
    """Local macOS speech synthesis through the built-in `say` command."""

    def synthesize(self, text: str) -> bytes:
        executable = shutil.which("say")
        converter = shutil.which("afconvert")
        clean = " ".join(str(text).split())[:MAX_SPEECH_CHARS]
        if not executable or not converter:
            raise VoiceUnavailable("Local speech playback is unavailable on this system. You can still read the written answer.")
        if not clean:
            raise VoiceUnavailable("There is no answer text to speak yet.")
        try:
            with tempfile.TemporaryDirectory(prefix="retailiq-voice-") as folder:
                source = Path(folder) / "answer.aiff"
                output = Path(folder) / "answer.wav"
                completed = subprocess.run(
                    [executable, "-o", str(source), "-f", "-"], input=clean,
                    capture_output=True, text=True, timeout=20, check=False,
                )
                if completed.returncode != 0 or not source.is_file():
                    raise VoiceUnavailable("Local speech playback could not prepare audio. The written answer is still available.")
                converted = subprocess.run(
                    [converter, "-f", "WAVE", "-d", "LEI16@22050", str(source), str(output)],
                    capture_output=True, text=True, timeout=20, check=False,
                )
                if converted.returncode != 0 or not output.is_file():
                    raise VoiceUnavailable("Local speech playback could not prepare browser audio. The written answer is still available.")
                audio = output.read_bytes()
                try:
                    with wave.open(io.BytesIO(audio), "rb") as wav:
                        valid_wav = wav.getnframes() > 0 and wav.getnchannels() in (1, 2)
                except (wave.Error, EOFError):
                    valid_wav = False
                if not audio or len(audio) > 5 * 1024 * 1024 or not valid_wav:
                    raise VoiceUnavailable("The spoken answer is unavailable. The written answer is still available.")
                return audio
        except (OSError, subprocess.TimeoutExpired):
            raise VoiceUnavailable("Local speech playback is unavailable right now. The written answer is still available.") from None


def synthesize_speech(text: str, provider: TextToSpeechProvider | None = None) -> bytes:
    return (provider or MacSayProvider()).synthesize(text)
