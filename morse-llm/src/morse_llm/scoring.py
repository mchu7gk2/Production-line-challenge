"""Scoring and text normalisation for Morse decoder evaluation.

The reference text from the ARRL archives contains markup that isn't part of
the message content — prosigns as ``<BT>`` / ``<SK>`` / ``<AR>`` / ``<KN>``,
plus a standard header/footer ("QST DE W1AW", "NOW 5 WPM", "END OF 5 WPM
TEXT"). We normalise both hypothesis and reference identically before scoring
and, by default, strip the header/footer from the reference.

Scoring uses ``jiwer`` under the hood so the numbers are directly comparable
to published ASR work.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import jiwer

_PROSIGN_RE = re.compile(r"<(AR|SK|BT|KN|AS|SN)>")
_PUNCT_RE = re.compile(r"[^A-Z0-9\s]")
_HEADER_RE = re.compile(r"^.*?QST DE W1AW.*?\n", re.DOTALL)
_FOOTER_RE = re.compile(r"END OF.*?TEXT.*$", re.DOTALL)
_WPM_BANNER_RE = re.compile(r"NOW\s+\d+\s+WPM.*?\n", re.IGNORECASE)


def strip_arrl_wrapper(text: str) -> str:
    """Remove the standard ARRL header/footer banners from a transcript."""
    text = _HEADER_RE.sub("", text)
    text = _WPM_BANNER_RE.sub("", text)
    text = _FOOTER_RE.sub("", text)
    return text


def normalize(text: str, *, strip_prosigns: bool = True, strip_punct: bool = True) -> str:
    """Canonicalise text for scoring.

    - upper-case
    - collapse whitespace
    - drop prosigns (default) or render them as their raw letters
    - drop punctuation (default) — Morse punctuation is rare in practice
      and inconsistent between decoders
    """
    text = text.upper()
    if strip_prosigns:
        text = _PROSIGN_RE.sub(" ", text)
    else:
        text = _PROSIGN_RE.sub(lambda m: m.group(1), text)
    if strip_punct:
        text = _PUNCT_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@dataclass
class Score:
    cer: float
    wer: float
    ref_len_chars: int
    hyp_len_chars: int
    ref_len_words: int
    hyp_len_words: int


def score(reference: str, hypothesis: str, **norm_kwargs) -> Score:
    ref = normalize(reference, **norm_kwargs)
    hyp = normalize(hypothesis, **norm_kwargs)
    # jiwer returns 1.0 when ref is empty; guard that case.
    if not ref:
        cer = 0.0 if not hyp else 1.0
        wer = 0.0 if not hyp else 1.0
    else:
        cer = float(jiwer.cer(ref, hyp))
        wer = float(jiwer.wer(ref, hyp))
    return Score(
        cer=cer,
        wer=wer,
        ref_len_chars=len(ref),
        hyp_len_chars=len(hyp),
        ref_len_words=len(ref.split()),
        hyp_len_words=len(hyp.split()),
    )
