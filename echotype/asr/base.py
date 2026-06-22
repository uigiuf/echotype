"""Abstract ASR engine interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ASRResult:
    """One streaming ASR result event."""

    text: str
    is_final: bool = False
    definite: bool = False


class ASREngine(ABC):
    """Common interface for speech-to-text engines."""

    @abstractmethod
    def transcribe(self, audio_path: str | Path, language: str = "zh") -> str:
        """Transcribe an audio file into raw text."""

    async def transcribe_stream(
        self,
        audio_chunks: AsyncIterator[bytes],
    ) -> AsyncGenerator[ASRResult, None]:
        """Transcribe realtime audio chunks into streaming result events."""
        raise NotImplementedError("该 ASR 引擎暂不支持流式识别。")
