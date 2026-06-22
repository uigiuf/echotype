from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np

from echotype.recorder import AudioRecorder


class FakeInputStream:
    instances: list["FakeInputStream"] = []

    def __init__(
        self,
        *,
        samplerate: int,
        channels: int,
        dtype: str,
        blocksize: int,
        device: int | str | None,
        callback,
    ) -> None:
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.blocksize = blocksize
        self.device = device
        self.callback = callback
        self.started = False
        self.stopped = False
        FakeInputStream.instances.append(self)

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        pass

    def push(self, value: int = 1) -> None:
        data = np.full((self.blocksize, self.channels), value, dtype=np.int16)
        self.callback(data, self.blocksize, None, None)


def test_stream_config_uses_200ms_int16_pcm_blocks(monkeypatch) -> None:
    FakeInputStream.instances.clear()
    monkeypatch.setattr(
        "echotype.recorder._load_sounddevice",
        lambda: SimpleNamespace(InputStream=FakeInputStream),
    )

    async def collect_one_chunk() -> bytes:
        recorder = AudioRecorder(sample_rate=16000, channels=1)
        stream = recorder.stream_chunks()
        try:
            next_chunk = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            instance = FakeInputStream.instances[0]
            instance.push(value=7)
            chunk = await asyncio.wait_for(next_chunk, timeout=1)
            recorder.stop_stream()
            return chunk
        finally:
            await stream.aclose()

    chunk = asyncio.run(collect_one_chunk())
    instance = FakeInputStream.instances[0]

    assert instance.samplerate == 16000
    assert instance.channels == 1
    assert instance.dtype == "int16"
    assert instance.blocksize == 3200
    assert len(chunk) == 6400
    assert chunk == np.full((3200, 1), 7, dtype=np.int16).tobytes()


def test_stop_stream_ends_generator_and_stops_stream(monkeypatch) -> None:
    FakeInputStream.instances.clear()
    monkeypatch.setattr(
        "echotype.recorder._load_sounddevice",
        lambda: SimpleNamespace(InputStream=FakeInputStream),
    )

    async def collect_until_stop() -> list[bytes]:
        recorder = AudioRecorder(sample_rate=16000, channels=1)
        chunks: list[bytes] = []
        async for chunk in recorder.stream_chunks():
            chunks.append(chunk)
            recorder.stop_stream()
        return chunks

    async def run_case() -> list[bytes]:
        task = asyncio.create_task(collect_until_stop())
        await asyncio.sleep(0)
        FakeInputStream.instances[0].push()
        return await asyncio.wait_for(task, timeout=1)

    chunks = asyncio.run(run_case())

    assert len(chunks) == 1
    assert FakeInputStream.instances[0].stopped is True
