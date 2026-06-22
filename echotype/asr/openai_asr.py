"""OpenAI cloud ASR implementation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from echotype.asr.base import ASREngine


class OpenAIASR(ASREngine):
    """Speech-to-text engine backed by OpenAI's transcription API."""

    def __init__(
        self,
        model: str = "gpt-4o-mini-transcribe",
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        load_dotenv()
        key = api_key or os.getenv("OPENAI_API_KEY")
        if client is None and not key:
            raise RuntimeError("缺少 OPENAI_API_KEY，请在 .env 中配置后重试。")

        self.model = model
        self.client = client or OpenAI(api_key=key)

    def transcribe(self, audio_path: str | Path, language: str = "zh") -> str:
        """Transcribe an audio file and return the raw ASR text."""
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"音频文件不存在: {path}")

        try:
            with path.open("rb") as audio_file:
                response = self.client.audio.transcriptions.create(
                    model=self.model,
                    file=audio_file,
                    language=language,
                )
        except Exception as exc:
            raise RuntimeError(f"OpenAI ASR 调用失败: {exc}") from exc

        text = getattr(response, "text", None)
        if not isinstance(text, str):
            raise RuntimeError("OpenAI ASR 返回格式异常：缺少 text 字段。")
        return text
