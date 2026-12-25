# Add Cohere Transcribe 2.0 — design and plan

**Status:** approved 2026-12-25.

**Goal:** make `CohereLabs/cohere-transcribe-2.0` (2B) and
`CohereLabs/cohere-transcribe-2.0-nano` (450M, same architecture and options)
selectable with `--model`, next to the existing models, and compare them with the current Arabic model on Colab.

**Non-goals:** changing the default model, touching the production server,
using 2.0's built-in word timestamps (not evaluated on Arabic by Cohere).

## Constraints

- 2.0 is a new architecture (`cohere_asr_v2`): `transformers>=5.27.0`, Python 3.11+.
- Existing models must keep working on the current dependency floor, so the
  newer floor is an optional extra: `coherex[transcribe2]`.
- vLLM reads each from a separate repo with a `-vllm` suffix
  (architecture present in vLLM 0.36.0; 0.19.0 is what the old notebook pins).
- Nothing is installed or downloaded locally. Real-model testing happens on Colab.

## Approaches

| Approach | Trade-off |
|---|---|
| **Add alongside (chosen)** | Two input formats to maintain; no production risk |
| Replace the current model | Simpler code; risks production before any test |
| Notebook-only trial | Fastest; does not test CohereX itself |

## Plan

1. `tests/test_asr_v2.py`: fakes for the processor and model, no downloads.
2. `coherex/asr.py`: read `model_type` from the checkpoint config, pick the model
   class, use `apply_transcription_request` for 2.0, fall back to the known 14
   languages (2.0's config lists none), and reject unsupported option pairs.
3. `coherex/vllm_backend.py`: forward `transcript_mode` when it is set.
   A server CohereX starts itself uses the `-vllm` repo.
4. `--transcript_mode verbatim|clean`; unset means the model default (verbatim).
   `--punctuation False` with 2.0 is an error, as is `--transcript_mode` with
   an older model on the local backend.
5. `notebooks/cohere_transcribe_2_colab.ipynb`: same audio through all three models.
6. README and the `transcribe2` extra.

## After Colab

Changing the default or production is a separate decision. The production box
runs a CPU-only vLLM build, on which 2.0 is untested.
