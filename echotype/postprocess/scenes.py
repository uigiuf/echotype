"""Supported post-processing scenes."""

from __future__ import annotations

from enum import Enum


class Scene(str, Enum):
    """Output style scenes for LLM post-processing."""

    GENERAL = "general"
    CODE = "code"
    EMAIL = "email"
    CHAT = "chat"

    @classmethod
    def from_value(cls, value: str | "Scene") -> "Scene":
        """Parse a scene from a CLI/config value."""
        if isinstance(value, cls):
            return value

        normalized = value.lower()
        for scene in cls:
            if scene.value == normalized or scene.name.lower() == normalized:
                return scene

        valid = ", ".join(scene.value for scene in cls)
        raise ValueError(f"不支持的场景: {value}，可选值: {valid}")
