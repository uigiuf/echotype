import asyncio
from pathlib import Path

from echotype.app import parse_args, run_daemon, run_once, run_streaming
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


def test_run_streaming_can_skip_clipboard_copy_for_daemon_mode(capsys) -> None:
    events: list[tuple[str, object]] = []

    class FakeRecorder:
        async def stream_chunks(self):
            yield b"audio"

        def stop_stream(self) -> None:
            pass

    class FakeASR:
        async def transcribe_stream(self, audio_chunks):
            async for _ in audio_chunks:
                pass
            yield ASRResult("最终句子", definite=True, is_final=True)

    class FakePostProcessor:
        def process(self, raw_text: str, scene: Scene = Scene.GENERAL) -> str:
            return f"{raw_text}。"

    class FakeInjector:
        def copy_text(self, text: str) -> None:
            events.append(("copy", text))

    result = run_streaming(
        config={"postprocess": {"enabled": True}},
        scene=Scene.GENERAL,
        recorder=FakeRecorder(),
        asr_engine=FakeASR(),
        postprocessor=FakePostProcessor(),
        injector=FakeInjector(),
        render=lambda sentences: None,
        stop_on_enter=False,
        copy_to_clipboard=False,
    )

    assert result == "最终句子。"
    assert events == []
    assert "最终文本：最终句子。" in capsys.readouterr().out


def test_run_streaming_describes_stop_signal_when_used(capsys) -> None:
    class FakeStopSignal:
        def is_set(self) -> bool:
            return False

    class FakeRecorder:
        async def stream_chunks(self):
            yield b"audio"

        def stop_stream(self) -> None:
            pass

    class FakeASR:
        async def transcribe_stream(self, audio_chunks):
            async for _ in audio_chunks:
                pass
            yield ASRResult("一句话", definite=True, is_final=True)

    class FakePostProcessor:
        def process(self, raw_text: str, scene: Scene = Scene.GENERAL) -> str:
            return raw_text

    class FakeInjector:
        def copy_text(self, text: str) -> None:
            pass

    run_streaming(
        config={"postprocess": {"enabled": True}},
        scene=Scene.GENERAL,
        recorder=FakeRecorder(),
        asr_engine=FakeASR(),
        postprocessor=FakePostProcessor(),
        injector=FakeInjector(),
        render=lambda sentences: None,
        stop_on_enter=False,
        stop_signal=FakeStopSignal(),
    )

    assert "松开快捷键停止" in capsys.readouterr().out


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


def test_run_daemon_hold_mode_starts_on_press_stops_on_release_and_injects(monkeypatch) -> None:
    events: list[tuple[str, object]] = []
    threads: list[object] = []

    class FakeStopSignal:
        def __init__(self) -> None:
            self._set = False

        def set(self) -> None:
            self._set = True
            events.append(("stop-signal", True))

    class FakeThread:
        def __init__(self, target, name: str, daemon: bool) -> None:
            self.target = target
            self.name = name
            self.daemon = daemon

        def start(self) -> None:
            events.append(("thread-start", self.name))
            threads.append(self)

    class FakeHotkeyDaemon:
        def __init__(self, *, trigger: str, mode: str) -> None:
            events.append(("hotkey-init", (trigger, mode)))

        def listen_hold(self, on_press, on_release) -> None:
            events.append(("listen-hold", None))
            on_press()
            on_release()
            threads[0].target()

    class FakeInjector:
        def inject(self, text: str) -> None:
            events.append(("inject", text))

    def fake_run_streaming(**kwargs):
        stop_signal = kwargs["stop_signal"]
        events.append(
            (
                "run-streaming",
                (
                    kwargs["scene"],
                    kwargs["duration"],
                    kwargs["device"],
                    stop_signal._set,
                    kwargs["copy_to_clipboard"],
                ),
            )
        )
        return "干净文本"

    monkeypatch.setattr("echotype.app.threading.Thread", FakeThread)
    monkeypatch.setattr("echotype.app.threading.Event", FakeStopSignal)
    monkeypatch.setattr("echotype.app.HotkeyDaemon", FakeHotkeyDaemon)
    monkeypatch.setattr("echotype.app.build_injector", lambda config: FakeInjector())
    monkeypatch.setattr("echotype.app.run_streaming", fake_run_streaming)

    run_daemon(
        {
            "hotkey": {"trigger": "alt_l", "mode": "hold"},
            "injector": {"method": "clipboard", "auto_paste": True},
        },
        scene=Scene.GENERAL,
        duration=None,
        device=2,
    )

    assert events == [
        ("hotkey-init", ("alt_l", "hold")),
        ("listen-hold", None),
        ("thread-start", "echotype-streaming-session"),
        ("stop-signal", True),
        ("run-streaming", (Scene.GENERAL, None, 2, True, False)),
        ("inject", "干净文本"),
    ]
