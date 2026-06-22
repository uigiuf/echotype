"""LLM post-processing pipeline."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from echotype.config import load_config
from echotype.postprocess.prompts import get_prompt
from echotype.postprocess.scenes import Scene


class PostProcessor:
    """Clean raw ASR text with an OpenAI-compatible chat model."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        client: Any | None = None,
    ) -> None:
        load_dotenv()
        self.config = config or load_config()
        post_cfg = self.config.get("postprocess", {})

        self.provider = post_cfg.get("provider", "deepseek")
        self.model = post_cfg.get("model", "deepseek-chat")
        self.base_url = post_cfg.get("base_url", "https://api.deepseek.com")
        self.temperature = float(post_cfg.get("temperature", 0.3))
        self.fallback_on_error = bool(post_cfg.get("fallback_on_error", True))

        api_key = self._resolve_api_key()
        if client is None and not api_key:
            self.client = None
            return

        self.client = client or OpenAI(api_key=api_key, base_url=self.base_url)

    def process(self, raw_text: str, scene: Scene = Scene.GENERAL) -> str:
        """Process raw ASR text into clean text."""
        if not raw_text.strip():
            return raw_text

        try:
            if self.client is None:
                raise RuntimeError("缺少 DEEPSEEK_API_KEY，请在 .env 中配置后重试。")

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": get_prompt(scene)},
                    {"role": "user", "content": raw_text},
                ],
                temperature=self.temperature,
            )
            content = response.choices[0].message.content
            if not isinstance(content, str):
                raise RuntimeError("LLM 返回格式异常：缺少 message.content 字段。")
            return content.strip()
        except Exception as exc:
            if self.fallback_on_error:
                print(f"警告：LLM 后处理失败，已返回原始文本。原因: {exc}", file=sys.stderr)
                return raw_text
            raise

    def process_stream(self, raw_text: str, scene: Scene = Scene.GENERAL) -> Iterator[str]:
        """Stream processed text chunks from the LLM."""
        if not raw_text.strip():
            yield raw_text
            return

        try:
            if self.client is None:
                raise RuntimeError("缺少 DEEPSEEK_API_KEY，请在 .env 中配置后重试。")

            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": get_prompt(scene)},
                    {"role": "user", "content": raw_text},
                ],
                temperature=self.temperature,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)
                if content:
                    yield content
        except Exception as exc:
            if self.fallback_on_error:
                print(f"警告：LLM 流式后处理失败，已返回原始文本。原因: {exc}", file=sys.stderr)
                yield raw_text
                return
            raise

    def _resolve_api_key(self) -> str | None:
        """Resolve provider API key from environment."""
        if self.provider.lower() == "deepseek":
            return os.getenv("DEEPSEEK_API_KEY")
        return os.getenv(f"{self.provider.upper()}_API_KEY")


def _demo() -> None:
    samples = [
        "嗯那个我想说就是今天下午三点要交一个在做的报告对吧",
        "嗯我想定义一个函数叫 get user info 然后它接收一个参数 user id 返回用户信息",
    ]
    scenes = [Scene.GENERAL, Scene.CODE, Scene.EMAIL, Scene.CHAT]
    processor = PostProcessor()

    for sample in samples:
        print("=" * 80)
        print(f"原始：{sample}")
        for scene in scenes:
            processed = processor.process(sample, scene)
            print(f"{scene.value:>7}：{processed}")


if __name__ == "__main__":
    _demo()
