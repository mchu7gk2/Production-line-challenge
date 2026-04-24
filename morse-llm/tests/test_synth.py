"""Round-trip tests: synthesise -> decode -> compare.

These are the single most important tests in the project. If the baseline
cannot recover a clean synthesised message we have no control to measure
the LLM against.
"""

from __future__ import annotations

import numpy as np

from morse_llm.data.synth import SynthConfig, add_awgn, synthesize
from morse_llm.decoders.baseline import decode_audio


def test_roundtrip_hello_world_15wpm():
    audio, sr = synthesize("HELLO WORLD", SynthConfig(wpm=15))
    text, _ = decode_audio(audio, sr)
    assert text == "HELLO WORLD"


def test_roundtrip_sample_msg_20wpm():
    msg = "CQ CQ CQ DE W1AW K"
    audio, sr = synthesize(msg, SynthConfig(wpm=20))
    text, _ = decode_audio(audio, sr)
    assert text == msg


def test_roundtrip_survives_moderate_noise():
    audio, sr = synthesize("HELLO WORLD", SynthConfig(wpm=15))
    noisy = add_awgn(audio, snr_db=10, rng=np.random.default_rng(0))
    text, _ = decode_audio(noisy, sr)
    assert text == "HELLO WORLD"


def test_low_snr_degrades():
    """Not an accuracy claim — just asserts that noise hurts, so our SNR
    control variable is actually doing something."""
    audio, sr = synthesize("HELLO WORLD", SynthConfig(wpm=15))
    noisy = add_awgn(audio, snr_db=-10, rng=np.random.default_rng(0))
    text, _ = decode_audio(noisy, sr)
    assert text != "HELLO WORLD"
