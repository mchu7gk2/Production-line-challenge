# morse-llm

A controlled experiment: does a general-purpose LLM, used as a
post-correction layer, improve Morse-code decoding over a traditional
timing-based decoder — especially under low SNR?

The hypothesis is that LLMs' deep representations of English can act as a
contextual error-correction layer on top of a noisy character-level decode,
the same way a human operator fills in dropped characters from context.

## What this repo does

- Synthesises labeled Morse audio at a chosen WPM and SNR (or fetches the
  ARRL W1AW code-practice archive).
- Runs each audio file through one or more decoding pipelines:
    - `baseline` — envelope detection + adaptive thresholding, scipy only.
    - `llm_correct` — baseline output → Claude for post-correction.
    - `llm_spectrogram` — render spectrogram PNG → Claude with vision.
- Scores every pipeline against ground truth with CER and WER (via `jiwer`).
- Writes `results.json`, `results.md`, and per-item diffs.

This is **not** a production decoder. The baseline is deliberately simple so
results are interpretable, not state of the art.

## Install

```bash
pip install -e .
```

Requires Python ≥ 3.10. The `llm_correct` and `llm_spectrogram` pipelines
require `ANTHROPIC_API_KEY` in the environment.

## Usage

```bash
# Fetch ARRL W1AW pairs (mp3 + text ground truth).
morse-llm fetch --speeds 15,25,40 --count 3

# Baseline vs LLM post-correction on ARRL audio.
morse-llm run --pipelines baseline,llm_correct --corpus arrl --speeds 15,25

# Noise-sweep on synthetic audio.
morse-llm run --pipelines baseline,llm_correct --corpus synth \
              --speeds 15,25 --snr-db=0,-3,-6,-10

# One-off debug on a specific file.
morse-llm run --pipelines baseline --file path/to/sample.wav \
              --reference-file path/to/sample.txt -v
```

All `run` invocations write to `results/` by default (override with `--out`):

- `results/results.json` — one entry per (file, pipeline) run.
- `results/results.md`  — markdown summary table.
- `results/diffs/`      — unified diffs for the best and worst 5 runs.

## Pipeline design notes

### Baseline decoder (`src/morse_llm/decoders/baseline.py`)

1. Load audio, resample to 8 kHz mono.
2. Auto-detect the tone frequency (strongest bin in 300–1500 Hz).
3. 200 Hz bandpass at the tone → Hilbert envelope → 50 Hz low-pass.
4. Otsu threshold on `log(1+env)` to key-on/off.
5. Run-length encode; cluster run lengths using the 1:3 and 1:3:7 Morse
   timing anchors (percentile-based, robust when one class is rare).
6. Emit symbols → `morse.symbols_to_text`.

Clean synthetic audio round-trips to 0% CER (verified in
`tests/test_synth.py`). Under noise the decoder degrades smoothly: ~30% CER
at −3 dB, mostly garbage at −6 dB — the regime where the LLM hypothesis
becomes interesting.

### LLM post-correction (`src/morse_llm/decoders/llm_correct.py`)

Runs the baseline, then ships the output to Claude with one of two prompt
variants. The default `strict` variant instructs the model to emit `[???]`
for unrecoverable segments rather than confabulate. Both variants are
defined in `PROMPT_VARIANTS` and can be selected from code. The model
string is controlled by `MORSE_LLM_MODEL` (default `claude-sonnet-4-5` —
check the live model catalog at
<https://docs.claude.com/en/docs/about-claude/models> before trusting
hard-coded defaults).

### Spectrogram (stretch) (`src/morse_llm/decoders/llm_spectrogram.py`)

Splits audio into ~10 s windows, renders each as a high-contrast
`gray_r` log-mel spectrogram PNG, and sends the image to Claude with a
transcription prompt. Window outputs are merged with a simple
longest-common-overlap heuristic. Expected to either work surprisingly
well or fail loudly; both outcomes are findings.

### Audio-native (not implemented)

Claude does not currently accept audio input. The pipeline layout
(`Decoder` abstract base) makes it easy to plug in a Gemini or
speech-capable adapter as a drop-in alternative.

## What the previous attempt got wrong

The prior session produced HTML artifacts that were not a valid experiment:

- It "corrupted" Morse by flipping dots and dashes in text — not by
  synthesising noisy audio and decoding it.
- The "LLM decoder" was hard-coded regex, not an API call.
- No audio was involved at any point.

This repo fixes that: real audio in, real decoder out, real Anthropic API
calls, real jiwer-scored CER/WER against real ground truth.

## Layout

```
morse-llm/
├── pyproject.toml
├── src/morse_llm/
│   ├── morse.py                    # alphabet + text<->symbols helpers
│   ├── scoring.py                  # jiwer wrappers + ARRL normalisation
│   ├── runner.py                   # orchestrates experiments
│   ├── cli.py                      # argparse entry point
│   ├── data/
│   │   ├── synth.py                # Morse audio synthesis + AWGN
│   │   └── arrl_fetch.py           # cached W1AW downloader
│   └── decoders/
│       ├── base.py                 # Decoder / DecodeResult
│       ├── baseline.py             # scipy envelope + timing decoder
│       ├── llm_correct.py          # baseline → Claude post-correction
│       └── llm_spectrogram.py      # spectrogram → Claude vision
├── tests/
│   ├── test_synth.py               # synth -> decode round-trip
│   ├── test_scoring.py             # normalisation + CER/WER
│   └── fixtures/hello_world_15wpm.wav
└── FINDINGS.md                     # experimental write-up template
```

## Tests

```bash
pytest
```

Ten tests total; the critical ones live in `tests/test_synth.py` and assert
that the baseline achieves 0% CER on clean synthetic audio. If those fail,
the decoder is mis-configured and every downstream measurement is wrong.

## Honest scope

- The baseline is scipy-only, not fldigi. fldigi would be a fairer
  state-of-the-art control; plug it in as another `Decoder` subclass if
  you want that comparison.
- Cost estimates assume the env-var-configured USD/million-token prices —
  update `CLAUDE_INPUT_PRICE_USD_PER_MTOK` / `CLAUDE_OUTPUT_PRICE_USD_PER_MTOK`
  when model pricing changes.
- The ARRL text files contain a "QST DE W1AW" / "NOW N WPM" /
  "END OF N WPM TEXT" wrapper that is spoken in the audio but is
  boilerplate. `scoring.strip_arrl_wrapper` removes it from the reference
  by default; be consistent if you change that.
