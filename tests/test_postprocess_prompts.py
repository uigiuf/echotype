from echotype.postprocess.prompts import CHAT_PROMPT, CODE_PROMPT, EMAIL_PROMPT, GENERAL_PROMPT, get_prompt
from echotype.postprocess.scenes import Scene


def test_get_prompt_returns_the_prompt_for_each_scene() -> None:
    assert get_prompt(Scene.GENERAL) == GENERAL_PROMPT
    assert get_prompt(Scene.CODE) == CODE_PROMPT
    assert get_prompt(Scene.EMAIL) == EMAIL_PROMPT
    assert get_prompt(Scene.CHAT) == CHAT_PROMPT


def test_standard_prompt_contract_is_present() -> None:
    assert "只输出整理后的文本本身" in GENERAL_PROMPT
    assert "不要用引号、代码块或 markdown 包裹结果" in GENERAL_PROMPT
    assert "getUserInfo" in CODE_PROMPT
    assert "正式、礼貌、得体" in EMAIL_PROMPT
    assert "保持口语化、自然、简洁" in CHAT_PROMPT
