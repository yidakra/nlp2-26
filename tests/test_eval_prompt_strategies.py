"""BUG D: prompt_strategy="baseline" must be a TRUE terminology-free control --
no terminology block and no terminology instruction -- while "strict" (and the
other strategies) keep injecting the terminology."""

from eval import LANG_INFO, _build_prompt

LANG = LANG_INFO["enzh"]
TERM = "signs -> 跡象; market -> 市場"
SOURCE = "Warning signs appear in the market."


def test_baseline_is_terminology_free():
    prompt = _build_prompt("baseline", LANG, SOURCE, TERM, "")
    # No term strings leak into the prompt.
    assert "跡象" not in prompt
    assert "市場" not in prompt
    assert "signs -> 跡象" not in prompt
    # No terminology block and no terminology instruction.
    assert "terminology" not in prompt.lower()
    # It is still a translation instruction with the source.
    assert SOURCE in prompt
    assert "Translate" in prompt


def test_strict_still_injects_terminology():
    prompt = _build_prompt("strict", LANG, SOURCE, TERM, "")
    assert "跡象" in prompt
    assert "市場" in prompt
    assert "terminology" in prompt.lower()


def test_concise_and_ape_still_reference_terminology():
    concise = _build_prompt("concise", LANG, SOURCE, TERM, "")
    assert "跡象" in concise and "terminology" in concise.lower()
    ape = _build_prompt("ape", LANG, SOURCE, TERM, "", draft="草稿")
    assert "跡象" in ape and "terminology" in ape.lower()
