"""ASR engine factory."""

from __future__ import annotations

from typing import Any

from echotype.asr.base import ASREngine
from echotype.asr.local_asr import LocalASR
from echotype.asr.openai_asr import OpenAIASR
from echotype.asr.volcengine_asr import VolcengineStreamingASR


def create_asr_engine(name: str, config: dict[str, Any] | None = None) -> ASREngine:
    """Create an ASR engine by name from configuration."""
    cfg = config or {}
    normalized = name.lower()

    if normalized == "openai":
        openai_cfg = cfg.get("openai", {})
        return OpenAIASR(model=openai_cfg.get("model", "gpt-4o-mini-transcribe"))

    if normalized == "local":
        local_cfg = cfg.get("local", {})
        return LocalASR(
            model_dir=local_cfg.get("model_dir", "./models/sherpa-onnx"),
            model_type=local_cfg.get("model_type", "paraformer"),
        )

    if normalized == "volcengine":
        volc_cfg = cfg.get("volcengine", {})
        return VolcengineStreamingASR(
            url=volc_cfg.get(
                "url",
                "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async",
            ),
            resource_id=volc_cfg.get("resource_id", "volc.bigasr.sauc.duration"),
            auth_version=volc_cfg.get("auth_version", "legacy"),
            audio_format=volc_cfg.get("audio_format", "pcm"),
            audio_codec=volc_cfg.get("audio_codec", "raw"),
        )

    raise ValueError(f"不支持的 ASR 引擎: {name}")
