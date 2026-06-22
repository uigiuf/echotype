"""Local ASR extension point."""

from __future__ import annotations

from pathlib import Path

from echotype.asr.base import ASREngine


class LocalASR(ASREngine):
    """Placeholder for the optional sherpa-onnx local ASR engine."""

    def __init__(self, model_dir: str | Path, model_type: str = "paraformer") -> None:
        self.model_dir = Path(model_dir)
        self.model_type = model_type

    def transcribe(self, audio_path: str | Path, language: str = "zh") -> str:
        """Transcribe audio locally once the optional local engine is configured."""
        raise NotImplementedError(
            "本地 ASR 引擎将在任务8实现；当前请将 config.yaml 中 asr.engine 设为 openai。"
        )
