"""LLM post-correction: run the baseline, then ask Claude to fix it.

The API key is read from ``ANTHROPIC_API_KEY``. Model selection defaults to
``claude-sonnet-4-5`` — override with ``MORSE_LLM_MODEL``. Resolve the current
model string from https://docs.claude.com/en/docs/about-claude/models before
trusting any hard-coded default.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from .base import DecodeResult, Decoder
from .baseline import BaselineConfig, BaselineDecoder

DEFAULT_MODEL = os.environ.get("MORSE_LLM_MODEL", "claude-sonnet-4-5")


PROMPT_VARIANTS: dict[str, str] = {
    "strict": (
        "You are correcting the output of an automated Morse code decoder. "
        "The decoder produces character-level output that may contain errors "
        "due to atmospheric noise, fading (QSB), and interference (QRM). "
        "Common error patterns:\n"
        "- Dropped characters (especially E and T, which are shortest)\n"
        "- Substituted characters with similar Morse patterns\n"
        "- Missing or extra word spaces\n"
        "- Runs of garbage where signal faded entirely\n\n"
        "The decoder output is amateur radio traffic in English. Reconstruct "
        "the most likely original message. If a segment is too corrupted to "
        "guess, mark it [???] rather than inventing text.\n\n"
        "Respond with only the corrected text — no preamble, no explanation.\n\n"
        "Decoder output:\n<<<\n{decoder_output}\n>>>"
    ),
    "permissive": (
        "The text below is the output of a Morse-code decoder running on "
        "noisy amateur-radio audio. It contains character-level errors "
        "introduced by noise and timing drift. Rewrite it as the most "
        "plausible English message. Reply with the corrected text only.\n\n"
        "Decoder output:\n<<<\n{decoder_output}\n>>>"
    ),
}


@dataclass
class LLMCorrectConfig:
    model: str = DEFAULT_MODEL
    prompt_variant: str = "strict"
    max_tokens: int = 4096
    temperature: float = 0.0
    baseline: BaselineConfig | None = None


class LLMCorrectDecoder(Decoder):
    name = "llm_correct"

    def __init__(self, cfg: LLMCorrectConfig | None = None) -> None:
        self.cfg = cfg or LLMCorrectConfig()
        self._baseline = BaselineDecoder(self.cfg.baseline)
        self._client = None  # lazy

    def _client_lazy(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def correct(self, decoder_output: str) -> tuple[str, dict]:
        if self.cfg.prompt_variant not in PROMPT_VARIANTS:
            raise ValueError(f"Unknown prompt variant {self.cfg.prompt_variant!r}")
        prompt = PROMPT_VARIANTS[self.cfg.prompt_variant].format(
            decoder_output=decoder_output
        )
        t0 = time.perf_counter()
        resp = self._client_lazy().messages.create(
            model=self.cfg.model,
            max_tokens=self.cfg.max_tokens,
            temperature=self.cfg.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        latency = time.perf_counter() - t0
        text = "".join(
            block.text for block in resp.content if getattr(block, "type", "") == "text"
        ).strip()
        usage = getattr(resp, "usage", None)
        meta = {
            "model": self.cfg.model,
            "prompt_variant": self.cfg.prompt_variant,
            "llm_latency_s": latency,
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
        }
        return text, meta

    def decode_file(self, audio_path: str) -> DecodeResult:
        base = self._baseline.decode_file(audio_path)
        corrected, meta = self.correct(base.text)
        return DecodeResult(
            text=corrected,
            latency_s=base.latency_s + meta["llm_latency_s"],
            metadata={
                "baseline_text": base.text,
                "baseline_meta": base.metadata,
                **meta,
            },
        )
