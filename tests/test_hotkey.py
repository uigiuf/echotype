from __future__ import annotations

from dataclasses import dataclass

from echotype.hotkey import HoldKeyState, HotkeyDaemon


@dataclass(frozen=True)
class FakeKey:
    name: str


def test_hold_key_state_matches_left_option_but_not_right_option() -> None:
    state = HoldKeyState("alt_l")

    assert state.matches(FakeKey("alt_l")) is True
    assert state.matches(FakeKey("alt_r")) is False


def test_hold_key_state_supports_f5_fallback_key() -> None:
    state = HoldKeyState("f5")

    assert state.matches(FakeKey("f5")) is True
    assert state.matches(FakeKey("f6")) is False


def test_hold_key_state_fires_once_per_press_and_release() -> None:
    state = HoldKeyState("alt_l")
    events: list[str] = []

    state.handle_press(FakeKey("alt_l"), lambda: events.append("start"))
    state.handle_press(FakeKey("alt_l"), lambda: events.append("repeat"))
    state.handle_release(FakeKey("alt_r"), lambda: events.append("wrong-release"))
    state.handle_release(FakeKey("alt_l"), lambda: events.append("stop"))

    assert events == ["start", "stop"]


def test_hotkey_daemon_keeps_combo_activation_mapping() -> None:
    assert HotkeyDaemon._to_pynput_hotkey("ctrl+alt+space") == "<ctrl>+<alt>+space"
