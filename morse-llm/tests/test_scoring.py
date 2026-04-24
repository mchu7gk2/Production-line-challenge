from __future__ import annotations

from morse_llm.scoring import normalize, score, strip_arrl_wrapper


def test_normalize_prosigns_and_punct():
    assert normalize("Hello <BT> world, 73!") == "HELLO WORLD 73"


def test_normalize_keep_prosigns():
    assert normalize("<AR> end", strip_prosigns=False) == "AR END"


def test_strip_arrl_wrapper():
    raw = (
        "QST DE W1AW\n"
        "NOW 15 WPM\n"
        "HELLO WORLD\n"
        "END OF 15 WPM TEXT\n"
    )
    out = strip_arrl_wrapper(raw)
    assert "QST" not in out
    assert "NOW 15 WPM" not in out
    assert "END OF" not in out
    assert "HELLO WORLD" in out


def test_score_exact_match():
    s = score("HELLO WORLD", "HELLO WORLD")
    assert s.cer == 0.0
    assert s.wer == 0.0


def test_score_one_substitution():
    s = score("HELLO WORLD", "HELLO WORLE")
    assert 0.0 < s.cer < 0.2
    assert 0.0 < s.wer <= 0.5


def test_score_empty_hypothesis():
    s = score("HELLO WORLD", "")
    assert s.cer == 1.0
    assert s.wer == 1.0
