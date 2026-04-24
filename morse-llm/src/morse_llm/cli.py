"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .runner import (
    ExperimentItem,
    build_arrl_corpus,
    build_decoders,
    build_synth_corpus,
    run,
)


_SAMPLE_MESSAGES = [
    "CQ CQ CQ DE W1AW W1AW W1AW K",
    "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG",
    "HELLO WORLD 73 DE N0CALL",
    "QRZ THIS IS A TEST OF THE MORSE DECODER",
]


def _parse_list(s: str, cast=str):
    return [cast(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str) -> list[float]:
    return [float(x) for x in _parse_list(s)]


def _parse_int_list(s: str) -> list[int]:
    return [int(x) for x in _parse_list(s)]


def cmd_fetch(args: argparse.Namespace) -> int:
    from .data.arrl_fetch import fetch
    for wpm in _parse_int_list(args.speeds):
        pairs = fetch(wpm=wpm, count=args.count, cache_dir=args.cache_dir)
        for p in pairs:
            print(f"{wpm}wpm  {p.stem}  {p.audio_path}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    pipelines = _parse_list(args.pipelines)
    decoders = build_decoders(pipelines)
    out_dir = Path(args.out)

    if args.file:
        # Single file path given; require a --reference-file alongside.
        if not args.reference_file:
            # Best-effort: look for a matching .txt next to the audio.
            guess = Path(args.file).with_suffix(".txt")
            if guess.exists():
                args.reference_file = str(guess)
            else:
                print("error: --file requires --reference-file", file=sys.stderr)
                return 2
        ref = Path(args.reference_file).read_text(encoding="utf-8", errors="replace")
        items = [ExperimentItem(
            name=Path(args.file).stem,
            audio_path=args.file,
            reference=ref,
            condition="ad-hoc",
        )]
    elif args.corpus == "synth":
        messages = _SAMPLE_MESSAGES[: args.count] if args.count else _SAMPLE_MESSAGES
        items = build_synth_corpus(
            messages=messages,
            wpms=_parse_int_list(args.speeds),
            snr_db_values=_parse_float_list(args.snr_db) if args.snr_db else [],
            out_dir=Path(args.synth_dir),
            seed=args.seed,
        )
    elif args.corpus == "arrl":
        items = build_arrl_corpus(
            wpms=_parse_int_list(args.speeds),
            count=args.count,
            cache_dir=Path(args.cache_dir),
        )
    else:
        print(f"error: unknown corpus {args.corpus!r}", file=sys.stderr)
        return 2

    if not items:
        print("error: corpus is empty — did you fetch first?", file=sys.stderr)
        return 1

    runs = run(items, decoders, out_dir=out_dir, verbose=args.verbose)
    print(f"\nwrote {out_dir / 'results.json'}")
    print(f"wrote {out_dir / 'results.md'}")
    print(f"  {len(runs)} pipeline runs across {len(items)} audio clips")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="morse-llm")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="Download ARRL code-practice audio + text")
    f.add_argument("--speeds", default="15", help="comma-separated WPMs, e.g. 15,25,40")
    f.add_argument("--count", type=int, default=3, help="pairs per WPM")
    f.add_argument("--cache-dir", default="data/arrl")
    f.set_defaults(func=cmd_fetch)

    r = sub.add_parser("run", help="Run pipelines on a corpus")
    r.add_argument("--pipelines", default="baseline", help="baseline,llm_correct,llm_spectrogram")
    r.add_argument("--corpus", choices=["synth", "arrl"], default="synth")
    r.add_argument("--speeds", default="15", help="WPMs for synth/arrl corpus")
    r.add_argument("--snr-db", default="", help="comma-separated SNRs in dB, empty = clean only")
    r.add_argument("--count", type=int, default=3, help="items per WPM (arrl) or messages (synth)")
    r.add_argument("--file", help="decode a single audio file (overrides --corpus)")
    r.add_argument("--reference-file", help="ground-truth text for --file")
    r.add_argument("--synth-dir", default="data/synth")
    r.add_argument("--cache-dir", default="data/arrl")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", default="results")
    r.add_argument("-v", "--verbose", action="store_true")
    r.set_defaults(func=cmd_run)

    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
