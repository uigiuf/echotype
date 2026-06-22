from __future__ import annotations

import asyncio
import gzip
import json
import struct
from types import SimpleNamespace

import pytest

from echotype.asr.base import ASRResult
from echotype.asr.factory import create_asr_engine
from echotype.asr.volcengine_asr import (
    MessageFlags,
    MessageType,
    VolcengineASRError,
    VolcengineStreamingASR,
    build_arg_parser,
    build_audio_only_request,
    build_full_client_request,
    build_pcm_wav_header,
    parse_response,
)


def _decode_gzip_payload(packet: bytes) -> dict[str, object]:
    size = struct.unpack(">I", packet[8:12])[0]
    return json.loads(gzip.decompress(packet[12 : 12 + size]).decode("utf-8"))


def _server_response(
    payload: dict[str, object],
    *,
    sequence: int = 1,
    is_last: bool = False,
) -> bytes:
    flags = MessageFlags.NEG_WITH_SEQUENCE if is_last else MessageFlags.POS_SEQUENCE
    payload_bytes = gzip.compress(json.dumps(payload).encode("utf-8"))
    return bytes([0x11, (MessageType.SERVER_FULL_RESPONSE << 4) | flags, 0x11, 0x00]) + (
        struct.pack(">i", -sequence if is_last else sequence)
        + struct.pack(">I", len(payload_bytes))
        + payload_bytes
    )


def _server_error(code: int, message: str) -> bytes:
    payload_bytes = json.dumps({"message": message}).encode("utf-8")
    return bytes([0x11, (MessageType.SERVER_ERROR_RESPONSE << 4), 0x10, 0x00]) + (
        struct.pack(">i", code) + struct.pack(">I", len(payload_bytes)) + payload_bytes
    )


def test_full_client_request_uses_pcm_audio_and_utterances() -> None:
    packet = build_full_client_request(seq=1)

    assert packet[:4] == bytes([0x11, 0x11, 0x11, 0x00])
    assert struct.unpack(">i", packet[4:8])[0] == 1

    payload = _decode_gzip_payload(packet)
    assert payload["audio"] == {
        "format": "pcm",
        "codec": "raw",
        "rate": 16000,
        "bits": 16,
        "channel": 1,
    }
    assert payload["request"]["model_name"] == "bigmodel"  # type: ignore[index]
    assert payload["request"]["show_utterances"] is True  # type: ignore[index]


def test_full_client_request_can_switch_audio_format_and_codec() -> None:
    wav_payload = _decode_gzip_payload(
        build_full_client_request(seq=1, audio_format="wav", audio_codec="raw")
    )
    pcm_codec_payload = _decode_gzip_payload(
        build_full_client_request(seq=1, audio_format="pcm", audio_codec="pcm")
    )

    assert wav_payload["audio"] == {
        "format": "wav",
        "codec": "raw",
        "rate": 16000,
        "bits": 16,
        "channel": 1,
    }
    assert pcm_codec_payload["audio"] == {
        "format": "pcm",
        "codec": "pcm",
        "rate": 16000,
        "bits": 16,
        "channel": 1,
    }


def test_pcm_wav_header_describes_16k_mono_int16_payload() -> None:
    header = build_pcm_wav_header(data_size=6400)

    assert len(header) == 44
    assert header[:4] == b"RIFF"
    assert struct.unpack("<I", header[4:8])[0] == 6436
    assert header[8:12] == b"WAVE"
    assert header[12:16] == b"fmt "
    assert struct.unpack("<H", header[20:22])[0] == 1
    assert struct.unpack("<H", header[22:24])[0] == 1
    assert struct.unpack("<I", header[24:28])[0] == 16000
    assert struct.unpack("<I", header[28:32])[0] == 32000
    assert struct.unpack("<H", header[32:34])[0] == 2
    assert struct.unpack("<H", header[34:36])[0] == 16
    assert header[36:40] == b"data"
    assert struct.unpack("<I", header[40:44])[0] == 6400


def test_audio_request_uses_positive_and_negative_sequence() -> None:
    middle = build_audio_only_request(seq=2, segment=b"abc", is_last=False)
    final = build_audio_only_request(seq=3, segment=b"xyz", is_last=True)

    assert middle[:4] == bytes([0x11, 0x21, 0x01, 0x00])
    assert struct.unpack(">i", middle[4:8])[0] == 2
    assert gzip.decompress(middle[12:]) == b"abc"

    assert final[:4] == bytes([0x11, 0x23, 0x01, 0x00])
    assert struct.unpack(">i", final[4:8])[0] == -3
    assert gzip.decompress(final[12:]) == b"xyz"


def test_cli_parser_accepts_device_duration_and_audio_options() -> None:
    args = build_arg_parser().parse_args(
        [
            "--device",
            "2",
            "--duration",
            "6",
            "--audio-format",
            "wav",
            "--audio-codec",
            "raw",
        ]
    )

    assert args.device == 2
    assert args.duration == 6
    assert args.audio_format == "wav"
    assert args.audio_codec == "raw"


def test_parse_response_extracts_text_definite_and_final() -> None:
    payload = {
        "result": {
            "text": "你好世界",
            "utterances": [{"text": "你好", "definite": True}],
        }
    }

    response = parse_response(_server_response(payload, is_last=True))

    assert response.payload_msg == payload
    assert response.is_last_package is True
    assert response.text == "你好世界"
    assert response.definite is True


def test_auth_headers_support_legacy_and_new(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOLCENGINE_APP_KEY", "app")
    monkeypatch.setenv("VOLCENGINE_ACCESS_KEY", "access")
    legacy = VolcengineStreamingASR(auth_version="legacy", resource_id="rid").auth_headers()
    assert legacy["X-Api-App-Key"] == "app"
    assert legacy["X-Api-Access-Key"] == "access"
    assert legacy["X-Api-Resource-Id"] == "rid"
    assert "X-Api-Request-Id" in legacy
    assert "X-Api-Connect-Id" in legacy
    assert legacy["X-Api-Sequence"] == "-1"

    monkeypatch.setenv("VOLCENGINE_API_KEY", "api")
    new = VolcengineStreamingASR(auth_version="new", resource_id="rid").auth_headers()
    assert new["X-Api-Key"] == "api"
    assert new["X-Api-Resource-Id"] == "rid"
    assert "X-Api-App-Key" not in new
    assert "X-Api-Connect-Id" in new
    assert new["X-Api-Sequence"] == "-1"


def test_missing_credentials_raise_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("echotype.asr.volcengine_asr.load_dotenv", lambda: None)
    monkeypatch.delenv("VOLCENGINE_APP_KEY", raising=False)
    monkeypatch.delenv("VOLCENGINE_ACCESS_KEY", raising=False)

    with pytest.raises(VolcengineASRError, match="VOLCENGINE_APP_KEY"):
        VolcengineStreamingASR(auth_version="legacy").auth_headers()


def test_factory_creates_volcengine_engine() -> None:
    engine = create_asr_engine(
        "volcengine",
        {
            "volcengine": {
                "url": "wss://example.test",
                "resource_id": "rid",
                "auth_version": "legacy",
                "audio_format": "wav",
                "audio_codec": "raw",
            }
        },
    )

    assert isinstance(engine, VolcengineStreamingASR)
    assert engine.url == "wss://example.test"
    assert engine.resource_id == "rid"
    assert engine.audio_format == "wav"
    assert engine.audio_codec == "raw"


class FakeConnection:
    def __init__(self, messages: list[bytes]) -> None:
        self.sent: list[bytes] = []
        self._messages = messages
        self.closed = False

    async def send_bytes(self, data: bytes) -> None:
        self.sent.append(data)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._messages:
            raise StopAsyncIteration
        return SimpleNamespace(type=2, data=self._messages.pop(0))

    async def close(self) -> None:
        self.closed = True


class FakeSession:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection
        self.headers: dict[str, str] | None = None
        self.url: str | None = None
        self.closed = False

    async def ws_connect(self, url: str, *, headers: dict[str, str]):
        self.url = url
        self.headers = headers
        return self.connection

    async def close(self) -> None:
        self.closed = True


async def _chunks():
    yield b"a" * 6400
    yield b"b" * 6400


def test_transcribe_stream_sends_audio_and_yields_results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOLCENGINE_APP_KEY", "app")
    monkeypatch.setenv("VOLCENGINE_ACCESS_KEY", "access")
    messages = [
        _server_response({"result": {"text": "", "utterances": []}}, sequence=1),
        _server_response(
            {
                "result": {
                    "text": "你好",
                    "utterances": [{"text": "你好", "definite": True}],
                }
            },
            sequence=2,
            is_last=True,
        ),
    ]
    connection = FakeConnection(messages)
    session = FakeSession(connection)
    engine = VolcengineStreamingASR(url="wss://example.test", session_factory=lambda: session)

    async def run_case() -> list[ASRResult]:
        return [result async for result in engine.transcribe_stream(_chunks())]

    results = asyncio.run(run_case())

    assert results == [ASRResult(text="你好", is_final=True, definite=True)]
    assert session.url == "wss://example.test"
    assert len(connection.sent) == 3
    assert connection.sent[0][:4] == bytes([0x11, 0x11, 0x11, 0x00])
    assert connection.sent[-1][:4] == bytes([0x11, 0x23, 0x01, 0x00])
    assert connection.closed is True
    assert session.closed is True


def test_transcribe_stream_prepends_wav_header_only_to_first_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOLCENGINE_APP_KEY", "app")
    monkeypatch.setenv("VOLCENGINE_ACCESS_KEY", "access")
    messages = [
        _server_response({"result": {"text": "", "utterances": []}}, sequence=1),
        _server_response({"result": {"text": "", "utterances": []}}, sequence=2, is_last=True),
    ]
    connection = FakeConnection(messages)
    session = FakeSession(connection)
    engine = VolcengineStreamingASR(
        url="wss://example.test",
        session_factory=lambda: session,
        audio_format="wav",
        audio_codec="raw",
        wav_data_size=12800,
    )

    async def run_case() -> list[ASRResult]:
        return [result async for result in engine.transcribe_stream(_chunks())]

    asyncio.run(run_case())

    first_audio = gzip.decompress(connection.sent[1][12:])
    second_audio = gzip.decompress(connection.sent[2][12:])
    assert first_audio.startswith(b"RIFF")
    assert first_audio[8:12] == b"WAVE"
    assert struct.unpack("<I", first_audio[40:44])[0] == 12800
    assert first_audio[44:] == b"a" * 6400
    assert second_audio == b"b" * 6400


def test_transcribe_stream_cancels_sender_on_server_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOLCENGINE_APP_KEY", "app")
    monkeypatch.setenv("VOLCENGINE_ACCESS_KEY", "access")
    messages = [
        _server_response({"result": {"text": "", "utterances": []}}, sequence=1),
        _server_error(45000001, "bad auth"),
    ]
    connection = FakeConnection(messages)
    session = FakeSession(connection)
    engine = VolcengineStreamingASR(url="wss://example.test", session_factory=lambda: session)

    async def never_ending_chunks():
        while True:
            yield b"a" * 6400
            await asyncio.sleep(10)

    async def run_case() -> None:
        await asyncio.wait_for(_consume_error_case(), timeout=1)

    async def _consume_error_case() -> None:
        with pytest.raises(VolcengineASRError, match="45000001"):
            async for _ in engine.transcribe_stream(never_ending_chunks()):
                pass

    asyncio.run(run_case())

    assert connection.closed is True
    assert session.closed is True
