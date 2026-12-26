<p align="center">
  <img src="nassakh/assets/images/logo-nassakh.svg" alt="Nassakh" width="420">
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/Ahmed-El-Zainy/nassakh/blob/main/notebooks/nassakh_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
</p>

# Nassakh (نسّاخ)

Speech transcription with word-level timestamps and speaker diarization, built on the
[Cohere Transcribe](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026) ASR model.

Cohere Transcribe produces accurate text but no timestamps, no speaker labels, and no
language detection. Nassakh adds those around it, reusing the
[WhisperX](https://github.com/m-bain/whisperX) pipeline design.

This project is based on [CohereX](https://github.com/bakrianoo/cohereX) by Abu Bakr Soliman, and is
maintained separately by Ahmed ElZainy. It was itself called CohereX until December 2026, and the
meeting-minutes service (`coherex_minutes`, `COHEREX_*` settings) keeps that name.

## Features

- Word-level timestamps from wav2vec2 forced alignment
- Speaker labels per word and segment (pyannote diarization)
- Voice activity detection (pyannote or silero) that drops silence before transcription
- 14 languages, with optional automatic detection
- Output as SRT, VTT, TXT, TSV, or JSON
- Runs the model in-process or offloads it to a vLLM server

Pipeline:

```
audio → VAD → Cohere Transcribe → wav2vec2 forced alignment → diarization → subtitles
```

## Requirements

- Python 3.10–3.13 (3.11+ for Cohere Transcribe 2.0)
- [FFmpeg](https://ffmpeg.org/) on your PATH (used for audio decoding)
- A Hugging Face account with access to the gated models:
  - [`CohereLabs/cohere-transcribe-03-2026`](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026)
  - [`CohereLabs/cohere-transcribe-arabic-07-2026`](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026) (only if you use the Arabic/English finetuned model)
  - [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1) (only if you use `--diarize`)

Accept the model terms on their Hugging Face pages, then log in:

```bash
hf auth login
```

## Install

```bash
pip install "git+https://github.com/Ahmed-El-Zainy/nassakh.git"
```

Nassakh is not on PyPI yet, so install it from this repository. The `coherex` package on PyPI is the
original project and does not include the changes made here.

For automatic language detection, include the optional extra:

```bash
pip install "nassakh[langid] @ git+https://github.com/Ahmed-El-Zainy/nassakh.git"
```

To enable everything (language detection and the vLLM backend), use:

```bash
pip install "nassakh[all] @ git+https://github.com/Ahmed-El-Zainy/nassakh.git"
```

To work from source instead:

```bash
git clone https://github.com/Ahmed-El-Zainy/nassakh.git
cd nassakh
pip install -e .
```

GPU is strongly recommended. On CPU the model runs but is slow.

## Quick start

Transcribe a file and write all output formats to `out/`:

```bash
nassakh audio.mp3 --language en -o out/
```

Add speaker labels:

```bash
nassakh audio.mp3 --language en --diarize -o out/
```

Let Nassakh detect the language (needs the `langid` extra):

```bash
nassakh audio.mp3 --language auto -o out/
```

Produce only an SRT with two lines per cue:

```bash
nassakh audio.mp3 --language en -f srt --max_line_width 42 --max_line_count 2 -o out/
```

`--language` is required. Cohere Transcribe has no built-in language detection, and passing
the wrong language produces a fluent but wrong transcription rather than an error. Use `auto`
if you are unsure.

## Supported languages

`en`, `fr`, `de`, `es`, `it`, `pt`, `nl`, `pl`, `el`, `ar`, `ja`, `zh`, `vi`, `ko`.

Automatic detection (`--language auto`) chooses from this set only.

## Models

This fork defaults to the finetuned
[`CohereLabs/cohere-transcribe-arabic-07-2026`](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026)
model (`en`, `ar`, and Arabic-English code-switched audio), with `--language ar` also as the
default. Pass `--model` / `--language` to use a different Cohere ASR model:

```bash
nassakh audio.mp3 --model CohereLabs/cohere-transcribe-03-2026 --language en -o out/
```

The upstream 14-language base model is
[`CohereLabs/cohere-transcribe-03-2026`](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026).

### Cohere Transcribe 2.0

[`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
(2B parameters) and
[`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(450M, faster but less accurate) are newer 14-language models with their own architecture.
Both take the same options and need `transformers>=5.27.0`:

```bash
pip install "nassakh[transcribe2] @ git+https://github.com/Ahmed-El-Zainy/nassakh.git"
nassakh audio.mp3 --model CohereLabs/cohere-transcribe-2.0 --language ar -o out/
```

- `--transcript_mode clean` drops fillers and repeated words; the default, `verbatim`, keeps them.
- `--punctuation false` is not supported: 2.0 always writes punctuation.
- Word timestamps still come from Nassakh's own alignment step, not from the model.
- vLLM needs a version that supports this architecture (0.36.0 does) and reads the weights from
  `CohereLabs/cohere-transcribe-2.0-vllm` or `CohereLabs/cohere-transcribe-2.0-nano-vllm`.
  Nassakh picks the matching repo when it starts the server
  itself; for a server you run, pass the name it serves as `--model`.

To compare it with the Arabic model on your own audio, use the
[Colab notebook](notebooks/cohere_transcribe_2_colab.ipynb).

Nassakh reads the supported languages from the model itself where it lists them, so `--language` is validated
against whatever the chosen model accepts (`en`, `ar` for the Arabic model), and
`--language auto` only probes those.

## Serving with vLLM

By default the ASR model runs in-process (`--backend local`). For higher throughput you can
run transcription on a [vLLM](https://docs.vllm.ai) server instead (`pip install "nassakh[vllm] @ git+https://github.com/Ahmed-El-Zainy/nassakh.git"`).
Alignment and diarization still run locally either way.

Point Nassakh at a server you already run:

```bash
nassakh audio.mp3 --language en --backend vllm --vllm_url http://localhost:8000
```

Or let **Nassakh start its own vLLM** server and shut it down automatically when the run finishes:

```bash
nassakh audio.mp3 --language en --backend vllm
```

Add `--vllm_api_key` if the server requires one, and `--vllm_args` to pass extra
`vllm serve` flags (e.g. `--vllm_args "--gpu-memory-utilization 0.8"`).

For a from-scratch server setup, including a CPU-only vLLM build, see
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md). To smoke-test a deployed server
against real audio files with a live progress bar, see
[main.py](main.py) and [docs/TESTING.md](docs/TESTING.md). To turn a
transcript into a summary, action items, or Q&A answers with a local LLM
running alongside it, see [llm_client.py](llm_client.py) and
[docs/LLM_DEPLOYMENT.md](docs/LLM_DEPLOYMENT.md). To run both as one
sequential command — transcribe, then analyze — see
[pipeline.py](pipeline.py) and [docs/PIPELINE.md](docs/PIPELINE.md). For a
narrative account of how this whole deployment came together, see
[docs/SESSION_LOG.md](docs/SESSION_LOG.md).

## Common options

| Option                                  | Default               | Description                                                                               |
| --------------------------------------- | --------------------- | ----------------------------------------------------------------------------------------- |
| `--language`                          | `ar`                 | Language code or`auto`.                                                                 |
| `--diarize`                           | off                   | Assign speaker labels (needs the pyannote model + token).                                 |
| `--no_align`                          | off                   | Skip forced alignment (segment-level timestamps only).                                    |
| `--device`                            | `cuda` if available | `cpu` or `cuda`.                                                                      |
| `--compute_type`                      | `default`           | `bfloat16`, `float16`, `float32`, or `default` (bfloat16 on GPU, float32 on CPU). |
| `--batch_size`                        | `8`                 | VAD chunks per forward pass. Helps on GPU; use`1` on CPU.                               |
| `--vad_method`                        | `silero`            | `pyannote` or `silero`.                                                               |
| `--chunk_size`                        | `30`                | Max seconds per VAD chunk. Keep below 35.                                                 |
| `--backend`                           | `local`             | `local` (in-process) or `vllm` (see [Serving with vLLM](#serving-with-vllm)).          |
| `--output_format` / `-f`            | `all`               | `srt`, `vtt`, `txt`, `tsv`, `json`, `aud`, or `all`.                        |
| `--output_dir` / `-o`               | `out-ar/`           | Where to write outputs.                                                                   |
| `--punctuation`                       | `true`              | Set`false` for lower-cased output without punctuation.                                  |
| `--transcript_mode`                   | none                  | Cohere Transcribe 2.0 only:`verbatim` (model default) or `clean`.                     |
| `--max_line_width`                    | `42`                | Max characters per subtitle line.                                                         |
| `--max_line_count`                    | `2`                 | Max lines per subtitle cue.                                                               |
| `--min_speakers` / `--max_speakers` | none                  | Constrain the speaker count for diarization.                                              |
| `--hf_token`                          | none                  | Hugging Face token (or use`hf auth login`).                                             |

Run `nassakh --help` for the full list.

## Python API

```python
import nassakh

model = nassakh.load_model(device="cuda", compute_type="bfloat16", vad_method="pyannote")

# 1. Transcribe (segment-level timestamps from VAD)
result = model.transcribe("audio.mp3", language="en", batch_size=8)

# 2. Word-level timestamps
align_model, metadata = nassakh.load_align_model("en", device="cuda")
result = nassakh.align(result["segments"], align_model, metadata, "audio.mp3", "cuda")

# 3. Speaker labels
from nassakh.diarize import DiarizationPipeline
diarizer = DiarizationPipeline(device="cuda")
speakers = diarizer("audio.mp3")
result = nassakh.assign_word_speakers(speakers, result)

for seg in result["segments"]:
    print(seg["start"], seg["end"], seg.get("speaker"), seg["text"])
```

To detect the language from audio:

```python
model = nassakh.load_model(device="cuda")
language = nassakh.detect_language(model, "audio.mp3")
result = model.transcribe("audio.mp3", language=language)
```

## Output

JSON contains segments and a flat `word_segments` list, each word carrying `start`, `end`,
`score`, and (with `--diarize`) `speaker`:

```json
{
  "segments": [
    {
      "start": 0.83,
      "end": 6.33,
      "text": "This week, I traveled to Chicago...",
      "speaker": "SPEAKER_00",
      "words": [
        {"word": "This", "start": 0.83, "end": 1.01, "score": 0.98, "speaker": "SPEAKER_00"}
      ]
    }
  ],
  "word_segments": [
    {"word": "This", "start": 0.83, "end": 1.01, "score": 0.98, "speaker": "SPEAKER_00"}
  ],
  "language": "en"
}
```

## Notes and limitations

- **Language is required.** There is no reliable failure mode for the wrong language — the
  model will transcribe confidently in whatever language you specify.
- **VAD matters.** Cohere Transcribe transcribes non-speech audio as hallucinated text, so
  the VAD step is on by default and should stay on for noisy input.
- **14 languages only**, listed above.
- **Alignment coverage.** Word timestamps come from a per-language wav2vec2 model. If none is
  available for a language, run with `--no_align` to get segment-level timestamps instead.
- **`auto` detection cost.** It probes the model once per candidate language, so it is slower
  than passing a code directly. Prefer an explicit `--language` when you know it.

## How it fits together

Only the ASR-specific pieces are unique to Nassakh:

- `asr.py` — loads Cohere Transcribe and transcribes VAD chunks.
- `transcribe.py` — the end-to-end pipeline.
- `langid.py` — optional language detection.
- `__main__.py` — the command-line interface.

Alignment (`alignment.py`), diarization (`diarize.py`), VAD (`vads/`), subtitle formatting
(`SubtitlesProcessor.py`), and the output writers (`utils.py`) follow WhisperX.

## Credits

- [CohereX](https://github.com/bakrianoo/cohereX) by Abu Bakr Soliman — the original project this one
  is based on.
- [Cohere Transcribe](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026) — the ASR model.
- [WhisperX](https://github.com/m-bain/whisperX) — the pipeline design and the alignment,
  diarization, VAD, and subtitle components.
- [pyannote.audio](https://github.com/pyannote/pyannote-audio) — VAD and diarization.

## License

Apache 2.0. See [LICENSE](LICENSE).
