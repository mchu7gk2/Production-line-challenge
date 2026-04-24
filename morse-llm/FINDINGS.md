# FINDINGS

> This file is a template. Populate it after running a full experiment
> (see README "Usage"). Keep the numbers, not the narrative — don't oversell.

## Setup

- Commit: `<git rev-parse HEAD>`
- Model: `<value of MORSE_LLM_MODEL at run time>`
- Baseline: scipy envelope + Otsu threshold (this repo, unmodified)
- Dataset: `<e.g. 10 × ARRL W1AW clips across 15/25/40 WPM; synth sweep at
  0/-3/-6/-10 dB SNR on 4 messages × 2 speeds>`
- Prompt variant: `<strict | permissive>`
- Scoring: jiwer CER/WER, `strip_prosigns=True`, `strip_punct=True`,
  ARRL header/footer stripped from reference.

## Aggregate table

Fill from `results/results.md` after the run.

| pipeline | n | mean CER | mean WER | sec/min audio | total cost USD |
|---|---:|---:|---:|---:|---:|
| baseline        | ? | ? | ? | ? | $0.0000 |
| llm_correct     | ? | ? | ? | ? | $?.???? |
| llm_spectrogram | ? | ? | ? | ? | $?.???? |

## CER by SNR (synthetic)

| SNR (dB)   | baseline CER | llm_correct CER |
|---|---:|---:|
| clean | ? | ? |
|  0    | ? | ? |
| −3    | ? | ? |
| −6    | ? | ? |
| −10   | ? | ? |

The interesting column is the gap between the two at −6 and −10 dB. If the
LLM curve is meaningfully flatter, the hypothesis is supported.

## Qualitative examples

### A success (LLM recovers something the baseline couldn't)

```
reference:  CQ CQ CQ DE W1AW W1AW W1AW K
baseline:   CQ CQ CQ DE V1AW W?A?E W?RW ?
llm_correct: <fill from diffs/>
```

### A failure (LLM confabulates or rewords correct text)

```
reference:  <...>
baseline:   <...>
llm_correct: <...>
```

### A weird case

```
<fill from diffs/>
```

## Assessment

- Did the LLM help, hurt, or wash out? Under what conditions?
- Was the `[???]` instruction actually followed in corrupted regions?
  (Spot check — it matters.)
- How often did the LLM "improve" already-correct text into different
  correct text (e.g. rewording)? This adds WER without improving meaning.
- Cost per minute of audio for each pipeline.

## Open questions still worth flagging

- Would giving the LLM the raw dit/dah string (before text conversion)
  preserve uncertainty information the current pipeline discards?
- If the baseline exposed per-character confidence, could the LLM use it
  to decide what to trust? fldigi has internal confidence signals that
  might be extractable.
- Does fine-tuning a smaller model on Morse-corrupted English outperform
  prompting a large general model? Out of scope here; worth a follow-up.
