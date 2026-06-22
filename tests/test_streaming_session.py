from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

from echotype.asr.base import ASRResult
from echotype.postprocess.scenes import Scene
from echotype.streaming_session import StreamingSentence, run_streaming_session


async def _results(items: list[ASRResult]) -> AsyncIterator[ASRResult]:
    for item in items:
        yield item
        await asyncio.sleep(0)


def _snapshot(sentences: list[StreamingSentence]) -> list[tuple[int, str, str]]:
    return [(sentence.index, sentence.status, sentence.text) for sentence in sentences]


def test_streaming_session_polishes_definite_sentences_concurrently_in_order() -> None:
    class FakePostProcessor:
        def process(self, raw_text: str, scene: Scene) -> str:
            if raw_text == "服务接口认证信息":
                time.sleep(0.05)
                return "服务接口认证信息。"
            if raw_text == "第二句话":
                return "第二句话。"
            raise AssertionError(f"unexpected raw text: {raw_text}")

    snapshots: list[list[tuple[int, str, str]]] = []

    final_text = asyncio.run(
        run_streaming_session(
            _results(
                [
                    ASRResult("服务接口", definite=False),
                    ASRResult("服务接口认证信息", definite=True),
                    ASRResult("第二句", definite=False),
                    ASRResult("第二句话", definite=True),
                ]
            ),
            postprocessor=FakePostProcessor(),
            scene=Scene.GENERAL,
            render=lambda sentences: snapshots.append(_snapshot(sentences)),
        )
    )

    assert final_text == "服务接口认证信息。第二句话。"
    assert [(0, "interim", "服务接口")] in snapshots
    assert any((0, "definite", "服务接口认证信息") in snapshot for snapshot in snapshots)
    assert any((1, "polished", "第二句话。") in snapshot for snapshot in snapshots)
    assert snapshots[-1] == [
        (0, "polished", "服务接口认证信息。"),
        (1, "polished", "第二句话。"),
    ]


def test_streaming_session_falls_back_to_raw_text_when_polishing_raises() -> None:
    class FailingPostProcessor:
        def process(self, raw_text: str, scene: Scene) -> str:
            raise RuntimeError("deepseek failed")

    final_text = asyncio.run(
        run_streaming_session(
            _results([ASRResult("原始句子", definite=True, is_final=True)]),
            postprocessor=FailingPostProcessor(),
            scene=Scene.CHAT,
            render=lambda sentences: None,
        )
    )

    assert final_text == "原始句子"


def test_streaming_session_processes_unfinished_interim_when_stream_ends() -> None:
    class FakePostProcessor:
        def process(self, raw_text: str, scene: Scene) -> str:
            return f"{raw_text}。"

    final_text = asyncio.run(
        run_streaming_session(
            _results([ASRResult("最后一句还没 definite", definite=False)]),
            postprocessor=FakePostProcessor(),
            scene=Scene.EMAIL,
            render=lambda sentences: None,
        )
    )

    assert final_text == "最后一句还没 definite。"


def test_streaming_session_strips_committed_prefix_from_cumulative_asr_text() -> None:
    class FakePostProcessor:
        def process(self, raw_text: str, scene: Scene) -> str:
            return raw_text

    final_text = asyncio.run(
        run_streaming_session(
            _results(
                [
                    ASRResult("第一句", definite=False),
                    ASRResult("第一句。", definite=True),
                    ASRResult("第一句。第二", definite=False),
                    ASRResult("第一句。第二句。", definite=True, is_final=True),
                ]
            ),
            postprocessor=FakePostProcessor(),
            scene=Scene.GENERAL,
            render=lambda sentences: None,
        )
    )

    assert final_text == "第一句。第二句。"
