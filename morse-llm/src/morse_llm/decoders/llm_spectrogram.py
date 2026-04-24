"""Spectrogram + vision LLM pipeline (stretch goal).

Slice the audio into ~10 s windows, render each as a high-contrast log-mel
spectrogram PNG, ship to Claude with a transcription prompt, and concatenate
the replies. Overlap regions are deduplicated with a light longest-common-
suffix/prefix merge.

Disabled by default in the CLI — it's genuinely expensive and genuinely
likely to fail.
"""

from __future__ import annotations

import base64
import io
import os
import time
from dataclasses import dataclass

import numpy as np

from .base import DecodeResult, Decoder

DEFAULT_MODEL = os.environ.get("MORSE_LLM_MODEL", "claude-sonnet-4-5")

_PROMPT = (
    "This image is a spectrogram of Morse code audio. The horizontal axis is "
    "time (left to right). Bright vertical bars are keyed-on tone periods — "
    "short bars are dits (dots), longer bars are dahs (dashes). Gaps between "
    "bars separate letters or words.\n\n"
    "Transcribe the message in ordinary English letters and digits. Use a "
    "single space between words. If a segment is too corrupted to read, "
    "replace it with [???]. Respond with only the transcription."
)


@dataclass
class SpectrogramConfig:
    model: str = DEFAULT_MODEL
    window_s: float = 10.0
    overlap_s: float = 1.0
    target_sr: int = 8000
    n_mels: int = 128
    max_tokens: int = 1024
    temperature: float = 0.0


def _load(path: str, sr: int) -> np.ndarray:
    import librosa
    audio, _ = librosa.load(path, sr=sr, mono=True)
    return audio.astype(np.float32)


def _render_window(audio: np.ndarray, sr: int, n_mels: int) -> bytes:
    import librosa
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mels, fmin=200, fmax=1800)
    db = librosa.power_to_db(mel, ref=np.max)

    fig, ax = plt.subplots(figsize=(12, 3), dpi=120)
    ax.imshow(db, origin="lower", aspect="auto", cmap="gray_r")
    ax.set_axis_off()
    fig.tight_layout(pad=0.0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
    return buf.getvalue()


def _merge_overlapping(pieces: list[str]) -> str:
    """Collapse windowed outputs by stripping overlap at the seams."""
    if not pieces:
        return ""
    out = pieces[0]
    for nxt in pieces[1:]:
        overlap = 0
        max_try = min(len(out), len(nxt), 40)
        for k in range(max_try, 2, -1):
            if out[-k:].strip().upper() == nxt[:k].strip().upper():
                overlap = k
                break
        out += nxt[overlap:]
    return out


class SpectrogramDecoder(Decoder):
    name = "llm_spectrogram"

    def __init__(self, cfg: SpectrogramConfig | None = None) -> None:
        self.cfg = cfg or SpectrogramConfig()
        self._client = None

    def _client_lazy(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def _transcribe_image(self, png_bytes: bytes) -> tuple[str, int, int]:
        client = self._client_lazy()
        resp = client.messages.create(
            model=self.cfg.model,
            max_tokens=self.cfg.max_tokens,
            temperature=self.cfg.temperature,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64.standard_b64encode(png_bytes).decode("ascii"),
                        },
                    },
                    {"type": "text", "text": _PROMPT},
                ],
            }],
        )
        text = "".join(
            b.text for b in resp.content if getattr(b, "type", "") == "text"
        ).strip()
        usage = getattr(resp, "usage", None)
        return (
            text,
            getattr(usage, "input_tokens", 0) or 0,
            getattr(usage, "output_tokens", 0) or 0,
        )

    def decode_file(self, audio_path: str) -> DecodeResult:
        t0 = time.perf_counter()
        audio = _load(audio_path, self.cfg.target_sr)
        sr = self.cfg.target_sr
        win = int(self.cfg.window_s * sr)
        hop = max(1, win - int(self.cfg.overlap_s * sr))

        pieces: list[str] = []
        in_tok = out_tok = 0
        for start in range(0, max(1, len(audio) - 1), hop):
            seg = audio[start:start + win]
            if len(seg) < sr:  # under a second, not worth sending
                break
            png = _render_window(seg, sr, self.cfg.n_mels)
            text, it, ot = self._transcribe_image(png)
            pieces.append(text)
            in_tok += it
            out_tok += ot
        merged = _merge_overlapping(pieces)
        return DecodeResult(
            text=merged,
            latency_s=time.perf_counter() - t0,
            metadata={
                "model": self.cfg.model,
                "n_windows": len(pieces),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
            },
        )
