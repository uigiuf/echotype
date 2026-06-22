import os
import subprocess
import sys
from types import SimpleNamespace

from echotype.postprocess.pipeline import PostProcessor
from echotype.postprocess.prompts import get_prompt
from echotype.postprocess.scenes import Scene


class FakeChatCompletions:
    def __init__(self, content: str = "处理后文本") -> None:
        self.content = content
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.content),
                )
            ]
        )


class FakeClient:
    def __init__(self, completions: FakeChatCompletions) -> None:
        self.chat = SimpleNamespace(completions=completions)


def test_process_uses_configured_model_temperature_and_scene_prompt() -> None:
    completions = FakeChatCompletions("干净文本")
    processor = PostProcessor(
        config={
            "postprocess": {
                "provider": "deepseek",
                "model": "deepseek-chat",
                "base_url": "https://api.deepseek.com",
                "temperature": 0.3,
                "fallback_on_error": True,
            }
        },
        client=FakeClient(completions),
    )

    result = processor.process("原始文本", Scene.EMAIL)

    assert result == "干净文本"
    call = completions.calls[0]
    assert call["model"] == "deepseek-chat"
    assert call["temperature"] == 0.3
    assert call["messages"] == [
        {"role": "system", "content": get_prompt(Scene.EMAIL)},
        {"role": "user", "content": "原始文本"},
    ]


def test_process_falls_back_to_raw_text_when_enabled(capsys) -> None:
    class RaisingCompletions:
        def create(self, **kwargs: object) -> None:
            raise RuntimeError("network failed")

    processor = PostProcessor(
        config={
            "postprocess": {
                "provider": "deepseek",
                "model": "deepseek-chat",
                "base_url": "https://api.deepseek.com",
                "temperature": 0.3,
                "fallback_on_error": True,
            }
        },
        client=FakeClient(RaisingCompletions()),  # type: ignore[arg-type]
    )

    assert processor.process("原始文本", Scene.GENERAL) == "原始文本"
    assert "LLM 后处理失败" in capsys.readouterr().err


def test_process_falls_back_when_api_key_is_missing(
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr("echotype.postprocess.pipeline.load_dotenv", lambda: None)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    processor = PostProcessor(
        config={
            "postprocess": {
                "provider": "deepseek",
                "model": "deepseek-chat",
                "base_url": "https://api.deepseek.com",
                "temperature": 0.3,
                "fallback_on_error": True,
            }
        }
    )

    assert processor.process("原始文本", Scene.GENERAL) == "原始文本"
    assert "缺少 DEEPSEEK_API_KEY" in capsys.readouterr().err


def test_process_raises_when_fallback_is_disabled() -> None:
    class RaisingCompletions:
        def create(self, **kwargs: object) -> None:
            raise RuntimeError("network failed")

    processor = PostProcessor(
        config={
            "postprocess": {
                "provider": "deepseek",
                "model": "deepseek-chat",
                "base_url": "https://api.deepseek.com",
                "temperature": 0.3,
                "fallback_on_error": False,
            }
        },
        client=FakeClient(RaisingCompletions()),  # type: ignore[arg-type]
    )

    try:
        processor.process("原始文本", Scene.GENERAL)
    except RuntimeError as exc:
        assert "network failed" in str(exc)
    else:
        raise AssertionError("process should raise when fallback_on_error is false")


def test_pipeline_demo_runs_without_module_reexecution_warning() -> None:
    env = os.environ.copy()
    env["DEEPSEEK_API_KEY"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    result = subprocess.run(
        [sys.executable, "-m", "echotype.postprocess.pipeline"],
        check=False,
        capture_output=True,
        env=env,
        text=True,
    )

    assert result.returncode == 0
    assert "RuntimeWarning" not in result.stderr
    assert "原始：" in result.stdout
