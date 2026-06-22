from echotype.injector import paste_modifier_name


def test_paste_modifier_uses_cmd_on_macos() -> None:
    assert paste_modifier_name("Darwin") == "cmd"


def test_paste_modifier_uses_ctrl_on_windows_and_linux() -> None:
    assert paste_modifier_name("Windows") == "ctrl"
    assert paste_modifier_name("Linux") == "ctrl"
