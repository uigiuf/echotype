from types import SimpleNamespace

import pytest

from echotype.asr.openai_asr import OpenAIASR


def test_openai_asr_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAIASR(model="gpt-4o-mini-transcribe")


def test_openai_asr_transcribes_audio_path(tmp_path) -> None:
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"fake wav")

    class FakeTranscriptions:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def create(self, **kwargs: object) -> SimpleNamespace:
            self.calls.append(kwargs)
            return SimpleNamespace(text="识别结果")

    transcriptions = FakeTranscriptions()
    fake_client = SimpleNamespace(audio=SimpleNamespace(transcriptions=transcriptions))
    asr = OpenAIASR(api_key="sk-test", model="gpt-4o-mini-transcribe", client=fake_client)

    result = asr.transcribe(audio_path, language="zh")

    assert result == "识别结果"
    call = transcriptions.calls[0]
    assert call["model"] == "gpt-4o-mini-transcribe"
    assert call["language"] == "zh"
    assert call["file"].name == str(audio_path)
