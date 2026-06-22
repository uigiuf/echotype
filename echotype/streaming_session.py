"""Realtime ASR session state management."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, Literal

from echotype.asr.base import ASRResult
from echotype.postprocess.scenes import Scene


SentenceStatus = Literal["interim", "definite", "polished"]
RenderCallback = Callable[[list["StreamingSentence"]], None]


@dataclass(slots=True)
class StreamingSentence:
    """One sentence tracked across ASR and post-processing states."""

    index: int
    raw_text: str
    text: str
    status: SentenceStatus = "interim"


def render_sentences(sentences: list[StreamingSentence]) -> None:
    """Render the whole streaming sentence list in a readable terminal format."""
    print("\033[2J\033[H", end="")
    print("EchoType 实时流式输入")
    print("-" * 40)
    if not sentences:
        print("等待语音输入...")
    for sentence in sentences:
        marker = {
            "interim": "原始",
            "definite": "确定",
            "polished": "润色",
        }[sentence.status]
        print(f"[{marker}] {sentence.text}")
    print("-" * 40)
    print("按回车或 Ctrl+C 停止录音。", flush=True)


async def run_streaming_session(
    results: AsyncIterator[ASRResult],
    *,
    postprocessor: Any,
    scene: Scene,
    render: RenderCallback = render_sentences,
) -> str:
    """Run ASR result handling, concurrent polishing, and ordered final assembly."""
    sentences: list[StreamingSentence] = []
    current_sentence: StreamingSentence | None = None
    polish_tasks: dict[int, asyncio.Task[None]] = {}

    async def polish_sentence(sentence: StreamingSentence) -> None:
        try:
            polished = await asyncio.to_thread(postprocessor.process, sentence.raw_text, scene)
        except Exception as exc:
            print(
                f"警告：第 {sentence.index + 1} 句后处理失败，保留原始文本。原因: {exc}",
                file=sys.stderr,
            )
            polished = sentence.raw_text
        sentence.text = polished
        sentence.status = "polished"
        render(sentences)

    def ensure_current_sentence() -> StreamingSentence:
        nonlocal current_sentence
        if current_sentence is None:
            current_sentence = StreamingSentence(
                index=len(sentences),
                raw_text="",
                text="",
                status="interim",
            )
            sentences.append(current_sentence)
        return current_sentence

    def lock_current_sentence(raw_text: str) -> None:
        nonlocal current_sentence
        sentence = ensure_current_sentence()
        sentence.raw_text = raw_text
        sentence.text = raw_text
        sentence.status = "definite"
        render(sentences)
        polish_tasks[sentence.index] = asyncio.create_task(polish_sentence(sentence))
        current_sentence = None

    def strip_committed_prefix(text: str) -> str:
        committed_prefix = "".join(
            sentence.raw_text
            for sentence in sentences
            if sentence is not current_sentence and sentence.status in {"definite", "polished"}
        )
        if committed_prefix and text.startswith(committed_prefix):
            return text[len(committed_prefix) :]
        return text

    async for result in results:
        text = strip_committed_prefix(result.text)
        if not text:
            continue

        if result.definite:
            lock_current_sentence(text)
            continue

        sentence = ensure_current_sentence()
        sentence.raw_text = text
        sentence.text = text
        sentence.status = "interim"
        render(sentences)

    if current_sentence is not None and current_sentence.text:
        lock_current_sentence(current_sentence.text)

    if polish_tasks:
        await asyncio.gather(*polish_tasks.values())

    return "".join(sentence.text for sentence in sorted(sentences, key=lambda item: item.index))
