"""LLM post-processing pipeline."""

from echotype.postprocess.scenes import Scene

__all__ = ["PostProcessor", "Scene"]


def __getattr__(name: str) -> object:
    """Lazily expose heavy pipeline objects without eager module imports."""
    if name == "PostProcessor":
        from echotype.postprocess.pipeline import PostProcessor

        return PostProcessor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
