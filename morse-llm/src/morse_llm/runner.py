"""Orchestrate a decoding experiment across pipelines and audio files.

Responsibilities
----------------
- Resolve a corpus (ARRL cache, synthesised audio, or a single file).
- Instantiate the requested decoder pipelines.
- For each (file, pipeline) run: decode, score, record latency + cost.
- Emit ``results.json``, ``results.md``, and per-file diffs under ``diffs/``.

Costs are computed from published API prices passed via env vars so the code
doesn't drift out of date. Both are dollars per million tokens:

    CLAUDE_INPUT_PRICE_USD_PER_MTOK
    CLAUDE_OUTPUT_PRICE_USD_PER_MTOK
"""

from __future__ import annotations

import difflib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .data.synth import SynthConfig, add_awgn, save_wav, synthesize
from .decoders.base import DecodeResult, Decoder
from .decoders.baseline import BaselineDecoder
from .scoring import Score, score, strip_arrl_wrapper

import numpy as np


@dataclass
class ExperimentItem:
    name: str            # short identifier for tables / file names
    audio_path: str
    reference: str       # raw reference text, pre-normalisation
    condition: str = ""  # e.g. "clean", "snr=-6dB"


@dataclass
class PipelineRun:
    pipeline: str
    item: str
    condition: str
    hypothesis: str
    reference: str
    cer: float
    wer: float
    latency_s: float
    audio_duration_s: float
    cost_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


def _audio_duration_s(path: str) -> float:
    import soundfile as sf
    try:
        with sf.SoundFile(path) as f:
            return len(f) / f.samplerate
    except Exception:
        return 0.0


def _cost_usd(meta: dict[str, Any]) -> float:
    in_tok = meta.get("input_tokens")
    out_tok = meta.get("output_tokens")
    if in_tok is None or out_tok is None:
        return 0.0
    in_price = float(os.environ.get("CLAUDE_INPUT_PRICE_USD_PER_MTOK", "3.00"))
    out_price = float(os.environ.get("CLAUDE_OUTPUT_PRICE_USD_PER_MTOK", "15.00"))
    return (in_tok * in_price + out_tok * out_price) / 1_000_000


def build_synth_corpus(
    messages: Iterable[str],
    wpms: Iterable[int],
    snr_db_values: Iterable[float] | None,
    out_dir: Path,
    seed: int = 0,
) -> list[ExperimentItem]:
    out_dir.mkdir(parents=True, exist_ok=True)
    items: list[ExperimentItem] = []
    rng = np.random.default_rng(seed)
    for wpm in wpms:
        for i, msg in enumerate(messages):
            audio, sr = synthesize(msg, SynthConfig(wpm=wpm))
            base = out_dir / f"synth_{wpm}wpm_{i:02d}_clean.wav"
            save_wav(str(base), audio, sr)
            items.append(ExperimentItem(
                name=base.stem, audio_path=str(base), reference=msg, condition="clean",
            ))
            for snr in snr_db_values or []:
                noisy = add_awgn(audio, snr, rng=rng)
                p = out_dir / f"synth_{wpm}wpm_{i:02d}_snr{int(snr)}.wav"
                save_wav(str(p), noisy, sr)
                items.append(ExperimentItem(
                    name=p.stem, audio_path=str(p), reference=msg,
                    condition=f"snr={snr:+.0f}dB",
                ))
    return items


def build_arrl_corpus(wpms: Iterable[int], count: int, cache_dir: Path) -> list[ExperimentItem]:
    from .data.arrl_fetch import fetch
    items: list[ExperimentItem] = []
    for wpm in wpms:
        for pair in fetch(wpm=wpm, count=count, cache_dir=str(cache_dir)):
            ref = strip_arrl_wrapper(pair.reference_text())
            items.append(ExperimentItem(
                name=f"arrl_{wpm}wpm_{pair.stem}",
                audio_path=str(pair.audio_path),
                reference=ref,
                condition=f"arrl_{wpm}wpm",
            ))
    return items


def _write_diff(ref: str, hyp: str, path: Path) -> None:
    lines = list(difflib.unified_diff(
        ref.split(), hyp.split(),
        fromfile="reference", tofile="hypothesis", lineterm="",
    ))
    path.write_text("\n".join(lines), encoding="utf-8")


def _results_md(runs: list[PipelineRun]) -> str:
    by_pipe: dict[str, list[PipelineRun]] = {}
    for r in runs:
        by_pipe.setdefault(r.pipeline, []).append(r)

    lines = ["# Results", ""]
    lines.append("| pipeline | n | mean CER | mean WER | sec/min audio | total cost USD |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for pipe, rs in sorted(by_pipe.items()):
        n = len(rs)
        mcer = sum(r.cer for r in rs) / max(n, 1)
        mwer = sum(r.wer for r in rs) / max(n, 1)
        total_audio = sum(r.audio_duration_s for r in rs) or 1.0
        total_latency = sum(r.latency_s for r in rs)
        sec_per_min = total_latency * 60.0 / total_audio
        total_cost = sum(r.cost_usd for r in rs)
        lines.append(
            f"| {pipe} | {n} | {mcer:.3f} | {mwer:.3f} | {sec_per_min:.1f} | "
            f"${total_cost:.4f} |"
        )

    lines.append("")
    lines.append("## Per-item CER by pipeline × condition")
    lines.append("")
    lines.append("| item | condition | pipeline | CER | WER |")
    lines.append("|---|---|---|---:|---:|")
    for r in sorted(runs, key=lambda r: (r.item, r.condition, r.pipeline)):
        lines.append(
            f"| {r.item} | {r.condition} | {r.pipeline} | {r.cer:.3f} | {r.wer:.3f} |"
        )
    return "\n".join(lines) + "\n"


def _pick_interesting(runs: list[PipelineRun], k: int = 5) -> list[PipelineRun]:
    """Best k + worst k by CER across all runs."""
    sorted_runs = sorted(runs, key=lambda r: r.cer)
    return sorted_runs[:k] + sorted_runs[-k:]


def run(
    items: list[ExperimentItem],
    decoders: dict[str, Decoder],
    out_dir: Path,
    *,
    verbose: bool = False,
) -> list[PipelineRun]:
    out_dir.mkdir(parents=True, exist_ok=True)
    diffs_dir = out_dir / "diffs"
    diffs_dir.mkdir(exist_ok=True)

    runs: list[PipelineRun] = []
    for item in items:
        duration = _audio_duration_s(item.audio_path)
        for pipe_name, decoder in decoders.items():
            if verbose:
                print(f"[run] {pipe_name} <- {item.name} ({item.condition})")
            t0 = time.perf_counter()
            try:
                result: DecodeResult = decoder.decode_file(item.audio_path)
                hyp = result.text
                meta = result.metadata
                latency = result.latency_s
            except Exception as exc:
                hyp = ""
                meta = {"error": repr(exc)}
                latency = time.perf_counter() - t0
            s: Score = score(item.reference, hyp)
            runs.append(PipelineRun(
                pipeline=pipe_name,
                item=item.name,
                condition=item.condition,
                hypothesis=hyp,
                reference=item.reference,
                cer=s.cer,
                wer=s.wer,
                latency_s=latency,
                audio_duration_s=duration,
                cost_usd=_cost_usd(meta),
                metadata=meta,
            ))

    # Persist.
    (out_dir / "results.json").write_text(
        json.dumps([asdict(r) for r in runs], indent=2, default=str),
        encoding="utf-8",
    )
    (out_dir / "results.md").write_text(_results_md(runs), encoding="utf-8")
    for r in _pick_interesting(runs):
        safe = f"{r.pipeline}__{r.item}__{r.condition or 'na'}".replace("/", "_")
        _write_diff(r.reference, r.hypothesis, diffs_dir / f"{safe}.diff")
    return runs


DECODER_BUILDERS = {
    "baseline": lambda: BaselineDecoder(),
    "llm_correct": lambda: _lazy_llm_correct(),
    "llm_spectrogram": lambda: _lazy_spectrogram(),
}


def _lazy_llm_correct():
    from .decoders.llm_correct import LLMCorrectDecoder
    return LLMCorrectDecoder()


def _lazy_spectrogram():
    from .decoders.llm_spectrogram import SpectrogramDecoder
    return SpectrogramDecoder()


def build_decoders(names: Iterable[str]) -> dict[str, Decoder]:
    out: dict[str, Decoder] = {}
    for n in names:
        if n not in DECODER_BUILDERS:
            raise ValueError(f"Unknown pipeline {n!r}. Known: {sorted(DECODER_BUILDERS)}")
        out[n] = DECODER_BUILDERS[n]()
    return out
