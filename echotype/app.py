"""EchoType command-line entry point."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncGenerator
import tempfile
import threading
from pathlib import Path
from typing import Any

from echotype.asr.factory import create_asr_engine
from echotype.config import load_config
from echotype.hotkey import HotkeyDaemon
from echotype.injector import TextInjector
from echotype.postprocess.pipeline import PostProcessor
from echotype.postprocess.scenes import Scene
from echotype.recorder import AudioRecorder
from echotype.streaming_session import RenderCallback, render_sentences, run_streaming_session


def build_recorder(config: dict[str, Any]) -> AudioRecorder:
    """Build an audio recorder from config."""
    recorder_cfg = config.get("recorder", {})
    return AudioRecorder(
        sample_rate=int(recorder_cfg.get("sample_rate", 16000)),
        channels=int(recorder_cfg.get("channels", 1)),
        duration=float(recorder_cfg.get("duration", 6)),
        device=recorder_cfg.get("device"),
    )


def build_streaming_recorder(config: dict[str, Any], device: int | str | None = None) -> AudioRecorder:
    """Build a realtime recorder for 16k/mono/int16 streaming."""
    recorder = build_recorder(config)
    if device is not None:
        recorder.device = device
    return recorder


def build_injector(config: dict[str, Any]) -> TextInjector:
    """Build a text injector from config."""
    injector_cfg = config.get("injector", {})
    return TextInjector(
        method=injector_cfg.get("method", "clipboard"),
        auto_paste=bool(injector_cfg.get("auto_paste", True)),
    )


def resolve_scene(config: dict[str, Any], scene_value: str | None) -> Scene:
    """Resolve scene from CLI argument or config default."""
    post_cfg = config.get("postprocess", {})
    return Scene.from_value(scene_value or post_cfg.get("default_scene", "general"))


def run_once(
    *,
    config: dict[str, Any],
    scene: Scene,
    duration: float | None = None,
    audio_path: str | Path | None = None,
    recorder: AudioRecorder | Any | None = None,
    asr_engine: Any | None = None,
    postprocessor: PostProcessor | Any | None = None,
    injector: TextInjector | Any | None = None,
    stream: bool | None = None,
) -> str:
    """Run one record -> ASR -> postprocess -> clipboard cycle."""
    recorder = recorder or build_recorder(config)
    asr_cfg = config.get("asr", {})
    asr_engine = asr_engine or create_asr_engine(asr_cfg.get("engine", "openai"), asr_cfg)
    postprocessor = postprocessor or PostProcessor(config=config)
    injector = injector or build_injector(config)

    post_cfg = config.get("postprocess", {})
    use_stream = bool(post_cfg.get("stream", False)) if stream is None else stream
    language = asr_cfg.get("language", "zh")

    if audio_path is None:
        temp_dir = Path(tempfile.gettempdir()) / "echotype"
        temp_dir.mkdir(parents=True, exist_ok=True)
        audio_path = temp_dir / "recording.wav"

    effective_duration = duration if duration is not None else config.get("recorder", {}).get("duration", 6)
    recorded_path = recorder.record(audio_path, duration=effective_duration)
    raw_text = asr_engine.transcribe(recorded_path, language=language)
    print(f"原始识别：{raw_text}")

    if post_cfg.get("enabled", True):
        if use_stream:
            chunks: list[str] = []
            print("处理后：", end="", flush=True)
            for chunk in postprocessor.process_stream(raw_text, scene):
                chunks.append(chunk)
                print(chunk, end="", flush=True)
            print()
            final_text = "".join(chunks)
        else:
            final_text = postprocessor.process(raw_text, scene)
            print(f"处理后：{final_text}")
    else:
        final_text = raw_text
        print(f"未启用后处理：{final_text}")

    injector.copy_text(final_text)
    print("已复制到剪贴板。")
    return final_text


async def _limited_audio_chunks(
    recorder: AudioRecorder | Any,
    *,
    duration: float | None = None,
    stop_on_enter: bool = True,
    stop_signal: threading.Event | Any | None = None,
) -> AsyncGenerator[bytes, None]:
    """Yield microphone chunks and stop when Enter, Ctrl+C, or duration asks it to."""
    stop_tasks: list[asyncio.Task[None]] = []

    if duration is not None:
        if duration <= 0:
            raise ValueError("录音时长必须大于 0")

        async def stop_after_duration() -> None:
            await asyncio.sleep(duration)
            recorder.stop_stream()

        stop_tasks.append(asyncio.create_task(stop_after_duration()))

    if stop_signal is not None:
        async def stop_after_signal() -> None:
            while not stop_signal.is_set():
                await asyncio.sleep(0.05)
            recorder.stop_stream()

        stop_tasks.append(asyncio.create_task(stop_after_signal()))

    if stop_on_enter and duration is None:
        async def stop_after_enter() -> None:
            await asyncio.to_thread(input)
            recorder.stop_stream()

        stop_tasks.append(asyncio.create_task(stop_after_enter()))

    try:
        async for chunk in recorder.stream_chunks():
            yield chunk
    finally:
        recorder.stop_stream()
        for task in stop_tasks:
            if not task.done():
                task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


async def _run_streaming_async(
    *,
    config: dict[str, Any],
    scene: Scene,
    duration: float | None = None,
    device: int | str | None = None,
    recorder: AudioRecorder | Any | None = None,
    asr_engine: Any | None = None,
    postprocessor: PostProcessor | Any | None = None,
    injector: TextInjector | Any | None = None,
    render: RenderCallback | None = None,
    stop_on_enter: bool = True,
    stop_signal: threading.Event | Any | None = None,
    copy_to_clipboard: bool = True,
) -> str:
    """Run realtime recorder -> streaming ASR -> sentence polishing -> clipboard."""
    recorder = recorder or build_streaming_recorder(config, device=device)
    asr_cfg = dict(config.get("asr", {}))
    volc_cfg = dict(asr_cfg.get("volcengine", {}))
    if getattr(recorder, "device", None) is None and device is not None:
        recorder.device = device
    if asr_cfg.get("engine") != "volcengine":
        asr_cfg["engine"] = "volcengine"
    asr_cfg["volcengine"] = volc_cfg
    asr_engine = asr_engine or create_asr_engine("volcengine", asr_cfg)

    post_cfg = config.get("postprocess", {})
    if post_cfg.get("enabled", True):
        postprocessor = postprocessor or PostProcessor(config=config)
    else:
        class RawPostProcessor:
            def process(self, raw_text: str, scene: Scene = Scene.GENERAL) -> str:
                return raw_text

        postprocessor = postprocessor or RawPostProcessor()

    injector = injector or build_injector(config)
    if duration is not None:
        stop_hint = f"{duration:g} 秒后自动停止"
    elif stop_signal is not None:
        stop_hint = "松开快捷键停止"
    else:
        stop_hint = "按回车或 Ctrl+C 停止"
    print(f"开始实时流式识别（设备: {getattr(recorder, 'device', None) or '系统默认'}，{stop_hint}）。")
    audio_chunks = _limited_audio_chunks(
        recorder,
        duration=duration,
        stop_on_enter=stop_on_enter,
        stop_signal=stop_signal,
    )
    results = asr_engine.transcribe_stream(audio_chunks)
    final_text = await run_streaming_session(
        results,
        postprocessor=postprocessor,
        scene=scene,
        render=render or render_sentences,
    )
    if not final_text.strip():
        print("\n未识别到有效文本，未复制到剪贴板。")
        return final_text

    if copy_to_clipboard:
        injector.copy_text(final_text)
    print(f"\n最终文本：{final_text}")
    if copy_to_clipboard:
        print("已复制到剪贴板。")
    return final_text


def run_streaming(
    *,
    config: dict[str, Any],
    scene: Scene,
    duration: float | None = None,
    device: int | str | None = None,
    recorder: AudioRecorder | Any | None = None,
    asr_engine: Any | None = None,
    postprocessor: PostProcessor | Any | None = None,
    injector: TextInjector | Any | None = None,
    render: RenderCallback | None = None,
    stop_on_enter: bool = True,
    stop_signal: threading.Event | Any | None = None,
    copy_to_clipboard: bool = True,
) -> str:
    """Run the realtime streaming ASR and post-processing workflow."""
    try:
        return asyncio.run(
            _run_streaming_async(
                config=config,
                scene=scene,
                duration=duration,
                device=device,
                recorder=recorder,
                asr_engine=asr_engine,
                postprocessor=postprocessor,
                injector=injector,
                render=render,
                stop_on_enter=stop_on_enter,
                stop_signal=stop_signal,
                copy_to_clipboard=copy_to_clipboard,
            )
        )
    except KeyboardInterrupt:
        if recorder is not None:
            recorder.stop_stream()
        print("\n已停止录音。")
        return ""


def run_daemon(
    config: dict[str, Any],
    scene: Scene,
    duration: float | None = None,
    device: int | str | None = None,
) -> None:
    """Run global hotkey daemon mode."""
    hotkey_cfg = config.get("hotkey", {})
    injector = build_injector(config)
    active_stop_signal: threading.Event | None = None
    active_thread: threading.Thread | None = None
    lock = threading.Lock()

    def capture_and_inject(stop_signal: threading.Event) -> None:
        nonlocal active_stop_signal, active_thread
        try:
            text = run_streaming(
                config=config,
                scene=scene,
                duration=duration,
                device=device,
                injector=injector,
                stop_on_enter=False,
                stop_signal=stop_signal,
                copy_to_clipboard=False,
            )
            if text.strip():
                injector.inject(text)
                print(f"已注入文本：{text}")
        except Exception as exc:
            print(f"语音输入失败：{exc}")
        finally:
            with lock:
                active_stop_signal = None
                active_thread = None

    def on_press() -> None:
        nonlocal active_stop_signal, active_thread
        with lock:
            if active_thread is not None:
                print("录音已在进行中，忽略重复按下。")
                return
            active_stop_signal = threading.Event()
            active_thread = threading.Thread(
                target=lambda stop_signal=active_stop_signal: capture_and_inject(stop_signal),
                name="echotype-streaming-session",
                daemon=True,
            )
            print("录音中...")
            active_thread.start()

    def on_release() -> None:
        with lock:
            if active_stop_signal is None:
                return
            print("正在结束录音并整理文本...")
            active_stop_signal.set()

    daemon = HotkeyDaemon(
        trigger=hotkey_cfg.get("trigger", "ctrl+alt+space"),
        mode=hotkey_cfg.get("mode", "hold"),
    )
    if hotkey_cfg.get("mode", "hold") == "hold":
        daemon.listen_hold(on_press, on_release)
    else:
        daemon.listen(on_press)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="EchoType AI 语音输入工具")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    parser.add_argument("--scene", choices=[scene.value for scene in Scene], help="输出场景")
    parser.add_argument("--duration", type=float, help="录音时长（秒）")
    parser.add_argument("--stream", action="store_true", help="启用实时流式 ASR + LLM 后处理")
    parser.add_argument("--daemon", action="store_true", help="守护模式：监听全局快捷键")
    parser.add_argument("--device", type=int, help="麦克风设备编号，如 2")
    parser.add_argument(
        "--audio-format",
        choices=["pcm", "wav"],
        default=None,
        help="火山流式 ASR 音频容器声明",
    )
    parser.add_argument("--audio-codec", default=None, help="火山流式 ASR 音频编码声明")
    return parser.parse_args()


def main() -> None:
    """Run EchoType from the command line."""
    args = parse_args()
    config = load_config(args.config)
    scene = resolve_scene(config, args.scene)

    if args.audio_format or args.audio_codec:
        volc_cfg = config.setdefault("asr", {}).setdefault("volcengine", {})
        if args.audio_format:
            volc_cfg["audio_format"] = args.audio_format
        if args.audio_codec:
            volc_cfg["audio_codec"] = args.audio_codec

    if args.daemon:
        run_daemon(config, scene, duration=args.duration, device=args.device)
    elif args.stream:
        run_streaming(
            config=config,
            scene=scene,
            duration=args.duration,
            device=args.device,
        )
    else:
        run_once(config=config, scene=scene, duration=args.duration)


if __name__ == "__main__":
    main()
