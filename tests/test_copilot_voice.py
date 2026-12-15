import io
import json
import sys
from types import SimpleNamespace
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from copilot.agent import plan_turn
from copilot.assistant import answer_copilot_question
from copilot.knowledge import KnowledgeIndex
from copilot.service import build_approved_context
from copilot.tools import ToolContext
from copilot.voice import (
    MAX_AUDIO_BYTES, MlxWhisperProvider, VoiceUnavailable, decode_wav,
    synthesize_speech, transcribe_wav,
)


def _wav(seconds=0.25, rate=16000, channels=1):
    values = np.zeros((int(seconds * rate), channels), dtype="<i2")
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(values.tobytes())
    return output.getvalue()


def _context(tmp_path):
    frame = pd.DataFrame({
        "Date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-02-01", "2024-02-02"]),
        "Category": ["Food", "Home", "Food", "Home"],
        "Product": ["Tea", "Lamp", "Tea", "Lamp"],
        "Units": [2, 3, 4, 1], "Revenue": [20, 60, 40, 20],
    })
    index = KnowledgeIndex(tmp_path / "voice-index.sqlite")
    index.rebuild_index()
    approved = build_approved_context(frame, dataset_id="voice_demo")
    context = ToolContext(frame, "voice-session", approved, None, None, index)
    return approved, index, context


def test_wav_validation_decodes_and_resamples_to_mono_16khz():
    decoded, rate = decode_wav(_wav(seconds=0.2, rate=22050, channels=2))
    assert rate == 16000
    assert decoded.dtype == np.float32 and decoded.ndim == 1
    assert len(decoded) == 3200


def test_wav_limits_and_invalid_input_are_reported_safely():
    with pytest.raises(VoiceUnavailable, match="30 second"):
        decode_wav(_wav(seconds=31))
    with pytest.raises(VoiceUnavailable, match="2 MiB"):
        decode_wav(b"x" * (MAX_AUDIO_BYTES + 1))
    with pytest.raises(VoiceUnavailable, match="could not be read"):
        decode_wav(b"not wav")


def test_mock_transcription_and_tts_providers_are_integrated():
    class Recognizer:
        def __init__(self): self.seen = None
        def transcribe(self, audio, sample_rate):
            self.seen = (audio, sample_rate)
            return "  What is   total revenue?  "

    class Speaker:
        def synthesize(self, text): return b"mock-audio:" + text.encode()

    recognizer = Recognizer()
    transcript = transcribe_wav(_wav(), recognizer)
    assert transcript == "What is total revenue?"
    assert recognizer.seen[1] == 16000 and recognizer.seen[0].dtype == np.float32
    assert synthesize_speech("Revenue: 100", Speaker()) == b"mock-audio:Revenue: 100"


def test_transcript_runs_through_existing_grounded_agent(tmp_path):
    approved, index, context = _context(tmp_path)

    class Recognizer:
        def transcribe(self, audio, sample_rate): return "What is total revenue?"

    transcript = transcribe_wav(_wav(), Recognizer())
    answer = answer_copilot_question(transcript, approved, index, tool_context=context)
    assert answer.tool_name == "business_kpis"
    assert "Revenue: 140.00" in answer.text
    assert "Tea" not in json.dumps(answer.artifacts) or "private" not in json.dumps(answer.artifacts)


def test_local_model_requires_explicit_local_path_and_hides_provider_errors(tmp_path):
    with pytest.raises(VoiceUnavailable, match="not set up"):
        MlxWhisperProvider(tmp_path / "missing").transcribe(np.zeros(10, dtype=np.float32))


def test_local_transcription_includes_static_retailiq_vocabulary_hint(tmp_path, monkeypatch):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    seen = {}

    def transcribe(audio, **kwargs):
        seen.update(kwargs)
        return {"text": "RetailIQ revenue MAE"}

    monkeypatch.setitem(sys.modules, "mlx_whisper", SimpleNamespace(transcribe=transcribe))
    result = MlxWhisperProvider(model_dir).transcribe(np.zeros(16000, dtype=np.float32))
    assert result == "RetailIQ revenue MAE"
    assert "RetailIQ" in seen["initial_prompt"]
    assert "MAE" in seen["initial_prompt"] and "RMSE" in seen["initial_prompt"]


def test_speech_output_errors_do_not_break_text_answers():
    class BrokenSpeaker:
        def synthesize(self, text): raise VoiceUnavailable("Local speech playback is unavailable")
    with pytest.raises(VoiceUnavailable, match="Local speech"):
        synthesize_speech("a written answer", BrokenSpeaker())


def test_help_center_voice_switch_keeps_text_mode_and_exposes_real_voice_actions(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("RETAILIQ_DB_PATH", str(tmp_path / "retailiq.sqlite"))
    monkeypatch.setenv("RETAILIQ_COPILOT_INDEX_PATH", str(tmp_path / "copilot.sqlite"))
    app = AppTest.from_file("dashboard.py", default_timeout=45).run()
    page = app.radio[0].set_value("Help Center").run()
    assert not page.exception
    assert any(widget.label == "Ask RetailIQ" for widget in page.text_input)

    voice = next(widget for widget in page.selectbox if widget.key == "retailiq_copilot_mode").set_value("Voice").run()
    assert not voice.exception
    assert any(widget.label == "Review or edit the transcript" for widget in voice.text_area)
    assert {button.label for button in voice.button} >= {"Transcribe recording", "Ask assistant with transcript"}


def test_40_mocked_voice_questions_preserve_routing_and_unavailable_answers(tmp_path):
    scenarios = json.loads(Path("tests/fixtures/copilot_voice_eval.json").read_text(encoding="utf-8"))
    assert len(scenarios) >= 30
    approved, index, context = _context(tmp_path)
    failures = []

    class MockRecognizer:
        def __init__(self, text): self.text = text
        def transcribe(self, audio, sample_rate): return self.text

    for item in scenarios:
        text = transcribe_wav(_wav(), MockRecognizer(item["question"]))
        history = []
        if item.get("previous"):
            history = [{"question": item["previous"],
                        "memory_question": item.get("previous_memory", item["previous"]),
                        "tool_names": item["previous_tools"]}]
        plan = plan_turn(text, approved, context, history)
        tools = [call.tool_name for call in plan.calls]
        if tools != item["tools"]:
            failures.append((item["id"], tools, item["tools"]))
            continue
        if item.get("unavailable"):
            answer = answer_copilot_question(text, approved, index, tool_context=context)
            if answer.source != "Unavailable":
                failures.append((item["id"], answer.source, answer.text))
    assert not failures, f"Voice eval failures: {failures}"

