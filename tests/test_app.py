import asyncio
from pathlib import Path

from echotype.app import parse_args, run_once, run_streaming
from echotype.asr.base import ASRResult
from echotype.postprocess.scenes import Scene


def test_run_once_records_transcribes_processes_and_copies(tmp_path: Path) -> None:
    audio_path = tmp_path / "speech.wav"
    events: list[tuple[str, object]] = []

    class FakeRecorder:
        def record(self, output_path: str | Path, duration: float | None = None) -> Path:
            path = Path(output_path)
            path.write_bytes(b"audio")
            events.append(("record", duration))
            return path

    class FakeASR:
        def transcribe(self, path: str | Path, language: str = "zh") -> str:
            assert Path(path).exists()
            events.append(("asr", language))
            return "嗯那个原始文本"

    class FakePostProcessor:
        def process(self, raw_text: str, scene: Scene = Scene.GENERAL) -> str:
            events.append(("postprocess", (raw_text, scene)))
            return "干净文本"

    class FakeInjector:
        def copy_text(self, text: str) -> None:
            events.append(("copy", text))

    result = run_once(
        config={
            "recorder": {"duration": 6},
            "asr": {"language": "zh"},
            "postprocess": {"enabled": True, "stream": False},
        },
        scene=Scene.CODE,
        duration=3,
        audio_path=audio_path,
        recorder=FakeRecorder(),
        asr_engine=FakeASR(),
        postprocessor=FakePostProcessor(),
        injector=FakeInjector(),
    )

    assert result == "干净文本"
    assert events == [
        ("record", 3),
        ("asr", "zh"),
        ("postprocess", ("嗯那个原始文本", Scene.CODE)),
        ("copy", "干净文本"),
    ]


def test_run_streaming_polishes_and_copies_final_text(capsys) -> None:
    events: list[tuple[str, object]] = []

    class FakeRecorder:
        async def stream_chunks(self):
            yield b"audio"

        def stop_stream(self) -> None:
            events.append(("stop", None))

    class FakeASR:
        async def transcribe_stream(self, audio_chunks):
            chunks = [chunk async for chunk in audio_chunks]
            events.append(("chunks", chunks))
            yield ASRResult("服务接口认证信息", definite=True)
            yield ASRResult("第二句话", definite=True, is_final=True)

    class FakePostProcessor:
        def process(self, raw_text: str, scene: Scene = Scene.GENERAL) -> str:
            events.append(("postprocess", (raw_text, scene)))
            return f"{raw_text}。"

    class FakeInjector:
        def copy_text(self, text: str) -> None:
            events.append(("copy", text))

    result = run_streaming(
        config={"asr": {"language": "zh"}, "postprocess": {"enabled": True}},
        scene=Scene.EMAIL,
        recorder=FakeRecorder(),
        asr_engine=FakeASR(),
        postprocessor=FakePostProcessor(),
        injector=FakeInjector(),
        render=lambda sentences: None,
        stop_on_enter=False,
    )

    assert result == "服务接口认证信息。第二句话。"
    assert ("chunks", [b"audio"]) in events
    assert ("postprocess", ("服务接口认证信息", Scene.EMAIL)) in events
    assert ("postprocess", ("第二句话", Scene.EMAIL)) in events
    assert events[-1] == ("copy", "服务接口认证信息。第二句话。")
    assert "开始实时流式识别" in capsys.readouterr().out


def test_run_streaming_warns_when_no_text_is_recognized(capsys) -> None:
    class FakeRecorder:
        async def stream_chunks(self):
            yield b"audio"

        def stop_stream(self) -> None:
            pass

    class EmptyASR:
        async def transcribe_stream(self, audio_chunks):
            async for _ in audio_chunks:
                pass
            if False:
                yield ASRResult("")

    class FakeInjector:
        def copy_text(self, text: str) -> None:
            pass

    result = run_streaming(
        config={"postprocess": {"enabled": True}},
        scene=Scene.GENERAL,
        recorder=FakeRecorder(),
        asr_engine=EmptyASR(),
        postprocessor=None,
        injector=FakeInjector(),
        render=lambda sentences: None,
        stop_on_enter=False,
    )

    assert result == ""
    assert "未识别到有效文本" in capsys.readouterr().out


def test_parse_args_accepts_stream_device_and_audio_options(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "echotype",
            "--stream",
            "--scene",
            "general",
            "--device",
            "2",
            "--duration",
            "6",
            "--audio-format",
            "pcm",
            "--audio-codec",
            "raw",
        ],
    )

    args = parse_args()

    assert args.stream is True
    assert args.device == 2
    assert args.duration == 6
    assert args.audio_format == "pcm"
    assert args.audio_codec == "raw"


def test_run_streaming_duration_does_not_wait_for_enter(monkeypatch) -> None:
    def fail_if_called() -> str:
        raise AssertionError("input should not be called when duration is set")

    monkeypatch.setattr("builtins.input", fail_if_called)

    class FakeRecorder:
        def __init__(self) -> None:
            self.stopped = False

        async def stream_chunks(self):
            while not self.stopped:
                yield b"audio"
                await asyncio.sleep(0)

        def stop_stream(self) -> None:
            self.stopped = True

    class FakeASR:
        async def transcribe_stream(self, audio_chunks):
            async for _ in audio_chunks:
                pass
            yield ASRResult("结束句", definite=True, is_final=True)

    class FakePostProcessor:
        def process(self, raw_text: str, scene: Scene = Scene.GENERAL) -> str:
            return f"{raw_text}。"

    class FakeInjector:
        def copy_text(self, text: str) -> None:
            pass

    result = run_streaming(
        config={"postprocess": {"enabled": True}},
        scene=Scene.GENERAL,
        duration=0.01,
        recorder=FakeRecorder(),
        asr_engine=FakeASR(),
        postprocessor=FakePostProcessor(),
        injector=FakeInjector(),
        render=lambda sentences: None,
    )

    assert result == "结束句。"
