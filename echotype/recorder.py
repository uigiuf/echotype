"""Audio recording support."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncGenerator

import numpy as np
from scipy.io.wavfile import write as write_wav


DEFAULT_STREAM_CHUNK_MS = 200


def _load_sounddevice() -> Any:
    """Import sounddevice lazily so tests can replace it."""
    import sounddevice as sd

    return sd


@dataclass(slots=True)
class AudioRecorder:
    """Record microphone audio to a mono WAV file."""

    sample_rate: int = 16000
    channels: int = 1
    duration: float = 6
    device: int | str | None = None
    chunk_duration_ms: int = DEFAULT_STREAM_CHUNK_MS
    _stream_should_stop: bool = False

    def record(self, output_path: str | Path = "test.wav", duration: float | None = None) -> Path:
        """Record audio for a fixed duration and write it to a WAV file."""
        sd = _load_sounddevice()

        seconds = self.duration if duration is None else duration
        if seconds <= 0:
            raise ValueError("录音时长必须大于 0")

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        frames = int(seconds * self.sample_rate)
        print(f"正在录音 {seconds:g} 秒...")
        audio = sd.rec(
            frames,
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            device=self.device,
        )
        sd.wait()

        normalized = np.clip(audio, -1.0, 1.0)
        pcm_audio = (normalized * np.iinfo(np.int16).max).astype(np.int16)
        write_wav(path, self.sample_rate, pcm_audio)
        print(f"录音已保存: {path}")
        return path

    async def stream_chunks(self) -> AsyncGenerator[bytes, None]:
        """Yield realtime 16k/mono/int16 PCM chunks without a WAV header."""
        if self.sample_rate != 16000:
            raise ValueError("流式录音仅支持 16000Hz 采样率")
        if self.channels != 1:
            raise ValueError("流式录音仅支持单声道")
        if self.chunk_duration_ms <= 0:
            raise ValueError("chunk_duration_ms 必须大于 0")

        sd = _load_sounddevice()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[bytes] = asyncio.Queue()
        blocksize = self.chunk_frame_count
        self._stream_should_stop = False

        def callback(indata: np.ndarray, frames: int, time: object, status: object) -> None:
            if self._stream_should_stop:
                return
            chunk = np.ascontiguousarray(indata[:frames], dtype=np.int16).tobytes()
            loop.call_soon_threadsafe(queue.put_nowait, chunk)

        stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="int16",
            blocksize=blocksize,
            device=self.device,
            callback=callback,
        )

        stream.start()
        try:
            while not self._stream_should_stop:
                try:
                    chunk = await asyncio.wait_for(queue.get(), timeout=0.1)
                except TimeoutError:
                    continue
                yield chunk
        finally:
            self._stream_should_stop = True
            stream.stop()
            stream.close()

    def stop_stream(self) -> None:
        """Request the active stream_chunks generator to stop."""
        self._stream_should_stop = True

    @property
    def chunk_frame_count(self) -> int:
        """Number of audio frames in one realtime PCM chunk."""
        return self.sample_rate * self.chunk_duration_ms // 1000


async def _run_stream_demo(duration: float) -> None:
    recorder = AudioRecorder()
    total = 0
    chunk_count = 0

    async def stopper() -> None:
        await asyncio.sleep(duration)
        recorder.stop_stream()

    stop_task = asyncio.create_task(stopper())
    try:
        async for chunk in recorder.stream_chunks():
            chunk_count += 1
            total += len(chunk)
            print(f"chunk {chunk_count}: {len(chunk)} bytes")
    finally:
        stop_task.cancel()
        try:
            await stop_task
        except asyncio.CancelledError:
            pass

    print(f"stream stopped: chunks={chunk_count}, bytes={total}")


def main() -> None:
    """Run recorder demos from the command line."""
    parser = argparse.ArgumentParser(description="EchoType recorder utility")
    parser.add_argument("--stream", action="store_true", help="录音流验证：打印实时 PCM chunk 大小")
    parser.add_argument("--duration", type=float, default=5, help="验证时长（秒）")
    parser.add_argument("--output", default="test.wav", help="文件录音输出路径")
    args = parser.parse_args()

    if args.stream:
        asyncio.run(_run_stream_demo(args.duration))
    else:
        AudioRecorder(duration=args.duration).record(args.output)


if __name__ == "__main__":
    main()
