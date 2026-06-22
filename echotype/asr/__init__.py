"""ASR engine implementations."""

from echotype.asr.base import ASREngine, ASRResult

__all__ = [
    "ASREngine",
    "ASRResult",
    "LocalASR",
    "OpenAIASR",
    "VolcengineStreamingASR",
    "create_asr_engine",
]


def __getattr__(name: str) -> object:
    """Lazily expose ASR implementations without eager module imports."""
    if name == "create_asr_engine":
        from echotype.asr.factory import create_asr_engine

        return create_asr_engine
    if name == "LocalASR":
        from echotype.asr.local_asr import LocalASR

        return LocalASR
    if name == "OpenAIASR":
        from echotype.asr.openai_asr import OpenAIASR

        return OpenAIASR
    if name == "VolcengineStreamingASR":
        from echotype.asr.volcengine_asr import VolcengineStreamingASR

        return VolcengineStreamingASR
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
