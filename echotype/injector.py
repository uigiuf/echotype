"""Text injection helpers."""

from __future__ import annotations

import platform
from dataclasses import dataclass
from typing import Literal


InjectMethod = Literal["clipboard", "type"]


def paste_modifier_name(system_name: str | None = None) -> Literal["cmd", "ctrl"]:
    """Return the paste modifier key name for the current operating system."""
    system = system_name or platform.system()
    return "cmd" if system == "Darwin" else "ctrl"


@dataclass(slots=True)
class TextInjector:
    """Inject text through clipboard paste or simulated typing."""

    method: InjectMethod = "clipboard"
    auto_paste: bool = True

    def inject(self, text: str) -> None:
        """Inject text into the active application."""
        if self.method == "clipboard":
            self.copy_text(text)
            if self.auto_paste:
                self.paste()
            return

        if self.method == "type":
            self.type_text(text)
            return

        raise ValueError(f"不支持的注入方式: {self.method}")

    def copy_text(self, text: str) -> None:
        """Copy text to the system clipboard."""
        import pyperclip

        pyperclip.copy(text)

    def paste(self) -> None:
        """Paste clipboard content into the active application."""
        from pynput.keyboard import Controller, Key

        modifier = Key.cmd if paste_modifier_name() == "cmd" else Key.ctrl
        keyboard = Controller()
        with keyboard.pressed(modifier):
            keyboard.press("v")
            keyboard.release("v")

    def type_text(self, text: str) -> None:
        """Type text into the active application character by character."""
        from pynput.keyboard import Controller

        Controller().type(text)
