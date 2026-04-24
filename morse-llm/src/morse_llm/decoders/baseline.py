"""Timing-based Morse decoder.

Pipeline
--------
1.  Load audio, mono, resample to 8 kHz.
2.  Estimate the tone frequency from the magnitude spectrum.
3.  Narrow band-pass at the tone, rectify, low-pass to get an envelope.
4.  Threshold adaptively (Otsu on the log envelope) to get a key-on/off trace.
5.  Measure the run lengths of on and off stretches.
6.  Cluster on-runs into dot vs dash (1:3 ratio) and off-runs into
    intra-char / char-gap / word-gap (1:3:7).
7.  Emit symbols and feed into ``morse.symbols_to_text``.

This is deliberately simple — it is the honest control, not a state of the art
CW decoder. Clean synthetic audio should round-trip to near-zero CER.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from ..morse import symbols_to_text
from .base import DecodeResult, Decoder


@dataclass
class BaselineConfig:
    target_sr: int = 8000
    # If None, autodetect from spectrum.
    tone_hz: float | None = None
    bandwidth_hz: float = 200.0
    envelope_lowpass_hz: float = 50.0


def _load_audio(path: str, target_sr: int) -> tuple[np.ndarray, int]:
    import librosa
    audio, sr = librosa.load(path, sr=target_sr, mono=True)
    return audio.astype(np.float32), sr


def _detect_tone(audio: np.ndarray, sr: int) -> float:
    # FFT of a central window; pick the strongest bin between 300–1500 Hz
    # (the usual CW offset range).
    n = min(len(audio), sr * 4)
    if n < 1024:
        return 750.0
    start = max(0, (len(audio) - n) // 2)
    seg = audio[start:start + n] * np.hanning(n)
    spec = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    band = (freqs >= 300) & (freqs <= 1500)
    if not np.any(band):
        return 750.0
    band_spec = spec.copy()
    band_spec[~band] = 0.0
    return float(freqs[int(np.argmax(band_spec))])


def _envelope(audio: np.ndarray, sr: int, tone: float, bw: float, lp: float) -> np.ndarray:
    # Band-pass around the tone.
    low = max(50.0, tone - bw / 2)
    high = min(sr / 2 - 50.0, tone + bw / 2)
    sos = butter(4, [low, high], btype="bandpass", fs=sr, output="sos")
    filt = sosfiltfilt(sos, audio)
    # Envelope via Hilbert magnitude, then low-pass.
    env = np.abs(hilbert(filt))
    sos_lp = butter(4, lp, btype="lowpass", fs=sr, output="sos")
    env = sosfiltfilt(sos_lp, env)
    return np.clip(env, 0, None).astype(np.float32)


def _otsu_threshold(values: np.ndarray) -> float:
    """Classic Otsu on a log-scaled envelope histogram."""
    x = np.log1p(values)
    hist, edges = np.histogram(x, bins=256)
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total == 0:
        return float(np.median(values))
    prob = hist / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    mu_t = mu[-1]
    denom = omega * (1 - omega)
    denom = np.where(denom == 0, np.nan, denom)
    sigma_b2 = (mu_t * omega - mu) ** 2 / denom
    k = int(np.nanargmax(sigma_b2))
    centre = (edges[k] + edges[k + 1]) / 2
    return float(np.expm1(centre))


def _runs(on: np.ndarray) -> list[tuple[bool, int]]:
    """Run-length encode a boolean signal."""
    if on.size == 0:
        return []
    idx = np.flatnonzero(np.diff(on.astype(np.int8))) + 1
    starts = np.concatenate(([0], idx))
    ends = np.concatenate((idx, [on.size]))
    return [(bool(on[s]), int(e - s)) for s, e in zip(starts, ends)]


def _cluster_thresholds(on_runs: list[int], off_runs: list[int]) -> tuple[float, float, float]:
    """Return (dot_dash_split, intra_char_split, char_word_split) in samples.

    Uses the 1:3 and 1:3:7 Morse timing ratios as anchors so the clustering is
    robust when one class is rare (e.g. a short message with no dashes).
    """
    if on_runs:
        # Dot-dash split: roughly 2x the dot length.
        dot_est = float(np.percentile(on_runs, 25))
        dash_est = float(np.percentile(on_runs, 75))
        dot_dash_split = (dot_est + dash_est) / 2
        # Guard against degenerate cases where everything is the same length.
        if dash_est < 1.8 * dot_est:
            dot_dash_split = 2.0 * dot_est
    else:
        dot_dash_split = 1.0

    if off_runs:
        # Assume the shortest gaps are intra-char dots; grow from there.
        intra_est = float(np.percentile(off_runs, 25))
        intra_char_split = 2.0 * intra_est
        char_word_split = 5.0 * intra_est
    else:
        intra_char_split = 2.0
        char_word_split = 5.0

    return dot_dash_split, intra_char_split, char_word_split


def decode_audio(audio: np.ndarray, sr: int, cfg: BaselineConfig | None = None) -> tuple[str, dict]:
    cfg = cfg or BaselineConfig()
    tone = cfg.tone_hz or _detect_tone(audio, sr)
    env = _envelope(audio, sr, tone, cfg.bandwidth_hz, cfg.envelope_lowpass_hz)
    thresh = _otsu_threshold(env)
    on = env > thresh

    runs = _runs(on)
    # Strip leading/trailing silence so gap stats aren't distorted.
    while runs and not runs[0][0]:
        runs.pop(0)
    while runs and not runs[-1][0]:
        runs.pop()
    if not runs:
        return "", {"tone_hz": tone, "threshold": thresh}

    on_lengths = [n for on_, n in runs if on_]
    off_lengths = [n for on_, n in runs if not on_]
    dot_dash_split, intra_char_split, char_word_split = _cluster_thresholds(
        on_lengths, off_lengths
    )

    symbols: list[str] = []
    for is_on, n in runs:
        if is_on:
            symbols.append("-" if n > dot_dash_split else ".")
        else:
            if n > char_word_split:
                symbols.append("/")
            elif n > intra_char_split:
                symbols.append(" ")
            # else: intra-char gap, no symbol emitted
    text = symbols_to_text(symbols)
    meta = {
        "tone_hz": tone,
        "threshold": thresh,
        "n_runs": len(runs),
        "dot_dash_split_s": dot_dash_split / sr,
        "intra_char_split_s": intra_char_split / sr,
        "char_word_split_s": char_word_split / sr,
    }
    return text, meta


class BaselineDecoder(Decoder):
    name = "baseline"

    def __init__(self, cfg: BaselineConfig | None = None) -> None:
        self.cfg = cfg or BaselineConfig()

    def decode_file(self, audio_path: str) -> DecodeResult:
        t0 = time.perf_counter()
        audio, sr = _load_audio(audio_path, self.cfg.target_sr)
        text, meta = decode_audio(audio, sr, self.cfg)
        return DecodeResult(text=text, latency_s=time.perf_counter() - t0, metadata=meta)
