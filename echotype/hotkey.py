"""Global hotkey daemon."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal


HotkeyMode = Literal["hold", "toggle"]


@dataclass(slots=True)
class HoldKeyState:
    """Track one physical key used as a hold-to-talk trigger."""

    trigger: str = "alt_l"
    _pressed: bool = False

    def matches(self, key: Any) -> bool:
        """Return whether the pynput key event matches the configured trigger."""
        key_name = self._key_name(key)
        return key_name == self.trigger.lower()

    def handle_press(self, key: Any, on_press: Callable[[], None]) -> None:
        """Run on_press once when the trigger key transitions to pressed."""
        if not self.matches(key) or self._pressed:
            return
        self._pressed = True
        on_press()

    def handle_release(self, key: Any, on_release: Callable[[], None]) -> None:
        """Run on_release once when the trigger key transitions to released."""
        if not self.matches(key) or not self._pressed:
            return
        self._pressed = False
        on_release()

    @staticmethod
    def _key_name(key: Any) -> str:
        """Normalize pynput keys and small test doubles to a comparable name."""
        name = getattr(key, "name", None)
        if isinstance(name, str):
            return name.lower()

        char = getattr(key, "char", None)
        if isinstance(char, str):
            return char.lower()

        text = str(key).lower()
        if text.startswith("key."):
            return text.removeprefix("key.")
        return text.strip("'")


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

    def listen_hold(self, on_press: Callable[[], None], on_release: Callable[[], None]) -> None:
        """Listen for one physical key and emit hold-to-talk press/release events."""
        from pynput import keyboard

        state = HoldKeyState(self.trigger)

        print(f"守护模式已启动，按住 {self.trigger} 说话，松开结束。")
        with keyboard.Listener(
            on_press=lambda key: state.handle_press(key, on_press),
            on_release=lambda key: state.handle_release(key, on_release),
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
