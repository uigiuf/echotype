"""Global hotkey daemon."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal


HotkeyMode = Literal["hold", "toggle"]


@dataclass(slots=True)
class HotkeyDaemon:
    """Listen for a global hotkey and trigger a callback."""

    trigger: str = "ctrl+alt+space"
    mode: HotkeyMode = "hold"

    def listen(self, callback: Callable[[], None]) -> None:
        """Start listening until the process is interrupted."""
        from pynput import keyboard

        combination = self._to_pynput_hotkey(self.trigger)
        hotkey = keyboard.HotKey(keyboard.HotKey.parse(combination), callback)

        def for_canonical(function: Callable[[keyboard.Key | keyboard.KeyCode], None]):
            return lambda key: function(listener.canonical(key))

        print(f"守护模式已启动，快捷键: {self.trigger}，模式: {self.mode}")
        with keyboard.Listener(
            on_press=for_canonical(hotkey.press),
            on_release=for_canonical(hotkey.release),
        ) as listener:
            listener.join()

    @staticmethod
    def _to_pynput_hotkey(trigger: str) -> str:
        """Convert config hotkey syntax to pynput syntax."""
        parts = []
        for part in trigger.lower().split("+"):
            if part in {"ctrl", "control"}:
                parts.append("<ctrl>")
            elif part == "alt":
                parts.append("<alt>")
            elif part in {"cmd", "super", "win"}:
                parts.append("<cmd>")
            elif part == "shift":
                parts.append("<shift>")
            else:
                parts.append(part)
        return "+".join(parts)
