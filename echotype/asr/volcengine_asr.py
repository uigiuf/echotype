"""Volcengine/Doubao streaming ASR implementation."""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import struct
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

from echotype.asr.base import ASREngine, ASRResult
from echotype.recorder import AudioRecorder


DEFAULT_VOLCENGINE_URL = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async"
DEFAULT_RESOURCE_ID = "volc.bigasr.sauc.duration"
DEFAULT_AUDIO_FORMAT = "pcm"
DEFAULT_AUDIO_CODEC = "raw"
MAX_WAV_DATA_SIZE = 0xFFFFFFFF - 36


class MessageType:
    """Message type values from the official SAUC WebSocket demo."""

    CLIENT_FULL_REQUEST = 0b0001
    CLIENT_AUDIO_ONLY_REQUEST = 0b0010
    SERVER_FULL_RESPONSE = 0b1001
    SERVER_ERROR_RESPONSE = 0b1111


class MessageFlags:
    """Message type specific flags from the official SAUC WebSocket demo."""

    NO_SEQUENCE = 0b0000
    POS_SEQUENCE = 0b0001
    NEG_SEQUENCE = 0b0010
    NEG_WITH_SEQUENCE = 0b0011


class SerializationType:
    """Serialization method values."""

    NO_SERIALIZATION = 0b0000
    JSON = 0b0001


class CompressionType:
    """Compression method values."""

    NO_COMPRESSION = 0b0000
    GZIP = 0b0001


class VolcengineASRError(RuntimeError):
    """Raised for Volcengine streaming ASR failures."""


@dataclass(frozen=True, slots=True)
class VolcengineResponse:
    """Parsed Volcengine WebSocket response."""

    code: int = 0
    event: int = 0
    is_last_package: bool = False
    payload_sequence: int = 0
    payload_size: int = 0
    payload_msg: dict[str, Any] | None = None

    @property
    def text(self) -> str:
        """Return the response-level recognition text."""
        if not self.payload_msg:
            return ""
        result = self.payload_msg.get("result")
        if not isinstance(result, dict):
            return ""
        text = result.get("text")
        return text if isinstance(text, str) else ""

    @property
    def definite(self) -> bool:
        """Return whether any utterance in this response is definite."""
        if not self.payload_msg:
            return False
        result = self.payload_msg.get("result")
        if not isinstance(result, dict):
            return False
        utterances = result.get("utterances")
        if not isinstance(utterances, list):
            return False
        return any(isinstance(item, dict) and item.get("definite") is True for item in utterances)


def _request_header(
    *,
    message_type: int,
    flags: int,
    serialization: int,
    compression: int,
) -> bytes:
    return bytes(
        [
            0x11,
            (message_type << 4) | flags,
            (serialization << 4) | compression,
            0x00,
        ]
    )


def build_pcm_wav_header(
    *,
    data_size: int,
    sample_rate: int = 16000,
    channels: int = 1,
    bits_per_sample: int = 16,
) -> bytes:
    """Build a standard 44-byte PCM WAV header for streaming diagnostics."""
    if data_size < 0 or data_size > MAX_WAV_DATA_SIZE:
        raise ValueError(f"WAV data_size 必须在 0 到 {MAX_WAV_DATA_SIZE} 之间。")
    if channels <= 0:
        raise ValueError("WAV channels 必须大于 0。")
    if bits_per_sample <= 0 or bits_per_sample % 8 != 0:
        raise ValueError("WAV bits_per_sample 必须是 8 的正整数倍。")

    byte_rate = sample_rate * channels * bits_per_sample // 8
    block_align = channels * bits_per_sample // 8
    return (
        b"RIFF"
        + struct.pack("<I", data_size + 36)
        + b"WAVE"
        + b"fmt "
        + struct.pack(
            "<IHHIIHH",
            16,
            1,
            channels,
            sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
        )
        + b"data"
        + struct.pack("<I", data_size)
    )


def build_full_client_request(
    seq: int = 1,
    *,
    audio_format: str = DEFAULT_AUDIO_FORMAT,
    audio_codec: str = DEFAULT_AUDIO_CODEC,
) -> bytes:
    """Build the initial gzip JSON request packet using configurable audio config."""
    payload = {
        "user": {"uid": "echotype"},
        "audio": {
            "format": audio_format,
            "codec": audio_codec,
            "rate": 16000,
            "bits": 16,
            "channel": 1,
        },
        "request": {
            "model_name": "bigmodel",
            "enable_itn": True,
            "enable_punc": True,
            "enable_ddc": False,
            "show_utterances": True,
            "enable_nonstream": False,
        },
    }
    compressed_payload = gzip.compress(json.dumps(payload).encode("utf-8"))
    return (
        _request_header(
            message_type=MessageType.CLIENT_FULL_REQUEST,
            flags=MessageFlags.POS_SEQUENCE,
            serialization=SerializationType.JSON,
            compression=CompressionType.GZIP,
        )
        + struct.pack(">i", seq)
        + struct.pack(">I", len(compressed_payload))
        + compressed_payload
    )


def build_audio_only_request(seq: int, segment: bytes, is_last: bool = False) -> bytes:
    """Build one gzip-compressed audio-only request packet."""
    flags = MessageFlags.NEG_WITH_SEQUENCE if is_last else MessageFlags.POS_SEQUENCE
    sequence = -seq if is_last else seq
    compressed_segment = gzip.compress(segment)
    return (
        _request_header(
            message_type=MessageType.CLIENT_AUDIO_ONLY_REQUEST,
            flags=flags,
            serialization=SerializationType.NO_SERIALIZATION,
            compression=CompressionType.GZIP,
        )
        + struct.pack(">i", sequence)
        + struct.pack(">I", len(compressed_segment))
        + compressed_segment
    )


def parse_response(message: bytes) -> VolcengineResponse:
    """Parse a Volcengine binary WebSocket response."""
    if len(message) < 4:
        raise VolcengineASRError("火山 ASR 响应过短，无法解析。")

    header_size = message[0] & 0x0F
    message_type = message[1] >> 4
    flags = message[1] & 0x0F
    serialization = message[2] >> 4
    compression = message[2] & 0x0F

    payload = message[header_size * 4 :]
    is_last_package = bool(flags & 0x02)
    payload_sequence = 0
    event = 0
    code = 0
    payload_size = 0

    if flags & 0x01:
        payload_sequence = struct.unpack(">i", payload[:4])[0]
        payload = payload[4:]
    if flags & 0x04:
        event = struct.unpack(">i", payload[:4])[0]
        payload = payload[4:]

    if message_type == MessageType.SERVER_FULL_RESPONSE:
        payload_size = struct.unpack(">I", payload[:4])[0]
        payload = payload[4:]
    elif message_type == MessageType.SERVER_ERROR_RESPONSE:
        code = struct.unpack(">i", payload[:4])[0]
        payload_size = struct.unpack(">I", payload[4:8])[0]
        payload = payload[8:]
    else:
        raise VolcengineASRError(f"不支持的火山 ASR 响应类型: {message_type}")

    if compression == CompressionType.GZIP and payload:
        payload = gzip.decompress(payload)

    payload_msg = None
    if serialization == SerializationType.JSON and payload:
        payload_msg = json.loads(payload.decode("utf-8"))

    return VolcengineResponse(
        code=code,
        event=event,
        is_last_package=is_last_package,
        payload_sequence=payload_sequence,
        payload_size=payload_size,
        payload_msg=payload_msg,
    )


SessionFactory = Callable[[], Any]


class VolcengineStreamingASR(ASREngine):
    """Streaming ASR engine using Volcengine's SAUC WebSocket protocol."""

    def __init__(
        self,
        *,
        url: str = DEFAULT_VOLCENGINE_URL,
        resource_id: str = DEFAULT_RESOURCE_ID,
        auth_version: Literal["legacy", "new"] = "legacy",
        session_factory: SessionFactory | None = None,
        receive_timeout: float = 30,
        audio_format: Literal["pcm", "wav"] = DEFAULT_AUDIO_FORMAT,
        audio_codec: str = DEFAULT_AUDIO_CODEC,
        wav_data_size: int = MAX_WAV_DATA_SIZE,
    ) -> None:
        load_dotenv()
        self.url = url
        self.resource_id = resource_id
        self.auth_version = auth_version
        self.receive_timeout = receive_timeout
        self._session_factory = session_factory
        if audio_format not in {"pcm", "wav"}:
            raise VolcengineASRError("audio_format 仅支持 pcm 或 wav。")
        if not audio_codec:
            raise VolcengineASRError("audio_codec 不能为空。")
        self.audio_format = audio_format
        self.audio_codec = audio_codec
        self.wav_data_size = wav_data_size

    def transcribe(self, audio_path: str | Path, language: str = "zh") -> str:
        """File transcription is not implemented for the streaming engine yet."""
        raise NotImplementedError("火山流式 ASR 当前仅支持 transcribe_stream。")

    async def transcribe_stream(
        self,
        audio_chunks: AsyncIterator[bytes],
    ) -> AsyncGenerator[ASRResult, None]:
        """Send realtime PCM chunks and yield streaming recognition results."""
        session = self._create_session()
        connection = None
        sender_task: asyncio.Task[None] | None = None
        try:
            connection = await session.ws_connect(self.url, headers=self.auth_headers())
            await connection.send_bytes(
                build_full_client_request(
                    seq=1,
                    audio_format=self.audio_format,
                    audio_codec=self.audio_codec,
                )
            )
            first_response = await self._receive_one(connection)
            if first_response.code != 0:
                raise VolcengineASRError(f"火山 ASR 返回错误码: {first_response.code}")
            if first_response.text:
                yield ASRResult(
                    text=first_response.text,
                    is_final=first_response.is_last_package,
                    definite=first_response.definite,
                )

            sender_task = asyncio.create_task(
                self._send_audio_chunks(connection, audio_chunks, start_seq=2)
            )
            await asyncio.sleep(0)

            while True:
                response = await self._receive_one(connection)
                if response.code != 0:
                    raise VolcengineASRError(f"火山 ASR 返回错误码: {response.code}")
                if response.text:
                    yield ASRResult(
                        text=response.text,
                        is_final=response.is_last_package,
                        definite=response.definite,
                    )
                if response.is_last_package:
                    break
        except TimeoutError as exc:
            raise VolcengineASRError("火山 ASR 接收响应超时。") from exc
        except VolcengineASRError:
            raise
        except Exception as exc:
            raise VolcengineASRError(f"火山 ASR 流式识别失败: {exc}") from exc
        finally:
            if sender_task is not None:
                if not sender_task.done():
                    sender_task.cancel()
                with suppress(asyncio.CancelledError):
                    await sender_task
            if connection is not None:
                await connection.close()
            await session.close()

    async def _send_audio_chunks(
        self,
        connection: Any,
        audio_chunks: AsyncIterator[bytes],
        *,
        start_seq: int,
    ) -> None:
        """Send audio chunks, marking the final real chunk as the negative packet."""
        iterator = audio_chunks.__aiter__()
        seq = start_seq
        is_first_audio_packet = True

        try:
            current = await anext(iterator)
        except StopAsyncIteration:
            final_segment = self._prepare_audio_segment(b"", is_first_audio_packet=True)
            await connection.send_bytes(
                build_audio_only_request(seq=seq, segment=final_segment, is_last=True)
            )
            return

        while True:
            try:
                next_chunk = await anext(iterator)
            except StopAsyncIteration:
                current = self._prepare_audio_segment(current, is_first_audio_packet)
                await connection.send_bytes(
                    build_audio_only_request(seq=seq, segment=current, is_last=True)
                )
                return

            current = self._prepare_audio_segment(current, is_first_audio_packet)
            await connection.send_bytes(build_audio_only_request(seq=seq, segment=current))
            is_first_audio_packet = False
            seq += 1
            current = next_chunk

    def _prepare_audio_segment(self, chunk: bytes, is_first_audio_packet: bool) -> bytes:
        """Return the chunk payload that matches the configured audio container."""
        if self.audio_format != "wav" or not is_first_audio_packet:
            return chunk
        return build_pcm_wav_header(data_size=self.wav_data_size) + chunk

    def auth_headers(self) -> dict[str, str]:
        """Build WebSocket authentication headers for legacy or new credentials."""
        request_id = str(uuid.uuid4())
        headers = {
            "X-Api-Resource-Id": self.resource_id,
            "X-Api-Request-Id": request_id,
            "X-Api-Connect-Id": request_id,
            "X-Api-Sequence": "-1",
        }

        if self.auth_version == "legacy":
            app_key = os.getenv("VOLCENGINE_APP_KEY")
            access_key = os.getenv("VOLCENGINE_ACCESS_KEY")
            if not app_key or not access_key:
                raise VolcengineASRError(
                    "缺少 VOLCENGINE_APP_KEY 或 VOLCENGINE_ACCESS_KEY，请在 .env 中配置。"
                )
            headers["X-Api-App-Key"] = app_key
            headers["X-Api-Access-Key"] = access_key
            return headers

        if self.auth_version == "new":
            api_key = os.getenv("VOLCENGINE_API_KEY")
            if not api_key:
                raise VolcengineASRError("缺少 VOLCENGINE_API_KEY，请在 .env 中配置。")
            headers["X-Api-Key"] = api_key
            return headers

        raise VolcengineASRError(f"不支持的火山鉴权版本: {self.auth_version}")

    def _create_session(self) -> Any:
        if self._session_factory is not None:
            return self._session_factory()

        import aiohttp

        return aiohttp.ClientSession()

    async def _receive_one(self, connection: Any) -> VolcengineResponse:
        message = await asyncio.wait_for(connection.__anext__(), timeout=self.receive_timeout)
        message_type = getattr(message, "type", None)
        data = getattr(message, "data", None)

        try:
            import aiohttp

            binary_type = aiohttp.WSMsgType.BINARY
            error_type = aiohttp.WSMsgType.ERROR
        except ImportError:
            binary_type = 2
            error_type = 258

        if message_type == binary_type and isinstance(data, bytes):
            return parse_response(data)
        if message_type == error_type:
            raise VolcengineASRError(f"火山 ASR WebSocket 错误: {data}")
        raise VolcengineASRError(f"火山 ASR 返回了非二进制消息: {message_type}")


async def _duration_limited_chunks(
    recorder: AudioRecorder,
    duration: float | None,
) -> AsyncGenerator[bytes, None]:
    """Yield recorder chunks and optionally stop after a fixed duration."""
    stop_task: asyncio.Task[None] | None = None
    if duration is not None:
        if duration <= 0:
            raise VolcengineASRError("--duration 必须大于 0。")

        async def stopper() -> None:
            await asyncio.sleep(duration)
            recorder.stop_stream()

        stop_task = asyncio.create_task(stopper())

    try:
        async for chunk in recorder.stream_chunks():
            yield chunk
    finally:
        recorder.stop_stream()
        if stop_task is not None:
            stop_task.cancel()
            with suppress(asyncio.CancelledError):
                await stop_task


async def _demo(args: argparse.Namespace) -> None:
    recorder = AudioRecorder(device=args.device)
    engine = VolcengineStreamingASR(
        audio_format=args.audio_format,
        audio_codec=args.audio_codec,
    )
    stop_hint = f"{args.duration:g} 秒后自动停止" if args.duration else "按 Ctrl+C 停止"
    print(f"开始火山流式 ASR 验证（设备: {args.device or '系统默认'}，{stop_hint}）。")
    try:
        async for result in engine.transcribe_stream(
            _duration_limited_chunks(recorder, args.duration)
        ):
            marker = "definite" if result.definite else "partial"
            final = " final" if result.is_final else ""
            print(f"[{marker}{final}] {result.text}")
    except KeyboardInterrupt:
        recorder.stop_stream()


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the Volcengine microphone demo."""
    parser = argparse.ArgumentParser(description="Volcengine streaming ASR demo")
    parser.add_argument("--device", type=int, default=None, help="麦克风设备编号，如 2")
    parser.add_argument("--duration", type=float, default=None, help="录音验证时长（秒）")
    parser.add_argument(
        "--audio-format",
        choices=["pcm", "wav"],
        default=DEFAULT_AUDIO_FORMAT,
        help="音频容器声明，默认 pcm",
    )
    parser.add_argument("--audio-codec", default=DEFAULT_AUDIO_CODEC, help="音频编码声明，默认 raw")
    return parser


def main() -> None:
    """Run a microphone streaming ASR demo."""
    args = build_arg_parser().parse_args()
    asyncio.run(_demo(args))


if __name__ == "__main__":
    main()
