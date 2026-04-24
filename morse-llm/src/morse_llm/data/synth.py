"""Synthesize Morse-code audio with optional Gaussian noise at a target SNR."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..morse import text_to_symbols, wpm_to_dot_seconds


@dataclass
class SynthConfig:
    wpm: float = 15.0
    sample_rate: int = 8000
    tone_hz: float = 750.0
    # Simple raised-cosine edge shaping to avoid key clicks (seconds).
    rise_time: float = 0.005


def _tone(sample_rate: int, freq: float, n_samples: int, rise_samples: int) -> np.ndarray:
    """Shaped sine burst with raised-cosine attack/release."""
    t = np.arange(n_samples) / sample_rate
    wave = np.sin(2 * np.pi * freq * t)
    if rise_samples > 0 and n_samples > 2 * rise_samples:
        env = np.ones(n_samples)
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, rise_samples))
        env[:rise_samples] = ramp
        env[-rise_samples:] = ramp[::-1]
        wave *= env
    return wave.astype(np.float32)


def synthesize(text: str, cfg: SynthConfig | None = None) -> tuple[np.ndarray, int]:
    """Render `text` to a float32 mono audio array, normalised to peak ~0.9.

    Returns (audio, sample_rate).
    """
    cfg = cfg or SynthConfig()
    dot = wpm_to_dot_seconds(cfg.wpm)
    sr = cfg.sample_rate
    dot_n = max(1, int(round(dot * sr)))
    dash_n = 3 * dot_n
    intra_gap_n = dot_n
    char_gap_n = 3 * dot_n
    word_gap_n = 7 * dot_n
    rise_n = int(round(cfg.rise_time * sr))

    symbols = text_to_symbols(text)

    parts: list[np.ndarray] = []
    for i, s in enumerate(symbols):
        if s == ".":
            parts.append(_tone(sr, cfg.tone_hz, dot_n, rise_n))
        elif s == "-":
            parts.append(_tone(sr, cfg.tone_hz, dash_n, rise_n))
        elif s == " ":
            # Replace the previous trailing intra-gap with a full char-gap.
            # We do that by appending a (char_gap - intra_gap) silence since
            # an intra_gap is already appended after each mark below.
            parts.append(np.zeros(char_gap_n - intra_gap_n, dtype=np.float32))
            continue
        elif s == "/":
            parts.append(np.zeros(word_gap_n - intra_gap_n, dtype=np.float32))
            continue
        # intra-char gap after every mark
        parts.append(np.zeros(intra_gap_n, dtype=np.float32))

    audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    if audio.size:
        audio = 0.9 * audio / np.max(np.abs(audio))
    return audio, sr


def add_awgn(audio: np.ndarray, snr_db: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Add additive white Gaussian noise at the requested SNR (dB).

    SNR is measured against the mean-squared signal power of the keyed-on
    portion of the audio, not the full clip — otherwise long inter-word
    gaps artificially boost SNR.
    """
    rng = rng or np.random.default_rng()
    active = audio[np.abs(audio) > 1e-4]
    if active.size == 0:
        signal_power = float(np.mean(audio ** 2) + 1e-12)
    else:
        signal_power = float(np.mean(active ** 2))
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape).astype(np.float32)
    return (audio + noise).astype(np.float32)


def save_wav(path: str, audio: np.ndarray, sample_rate: int) -> None:
    import soundfile as sf
    sf.write(path, audio, sample_rate, subtype="PCM_16")
