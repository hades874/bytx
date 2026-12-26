# AGENTS.md — bytx

Local Bangla/English YouTube and Facebook transcription CLI. Python 3.12, managed with `uv`. Entry point: `bytx = "bytx:main"` → `src/bytx/cli.py` (Typer).

## Authoritative sources — read before changing

- `README.md` — user-facing behavior, config semantics, data-folder layout, responsible use.
- `CLAUDE.md` — architecture and coding conventions for this repo.
- `docs/PRD-distribution.md` — distribution roadmap and settled decisions (install, data paths, models, dependencies, UI).
- `docs/PLAN-distribution.md` — task tracker. On the `distribution` branch, pick the first unchecked task whose **Needs** are all checked.
- `docs/LOG-distribution.md` — dated manual checks, measurements and decisions; append new ones that commits don't show.
- `docs/PRD-distribution.md` §12 and `docs/PLAN-bilingual-transcription.md` — proposed code-switched speech requirements and B0–B6 plan. The feature is not implemented or validated; do not expose its example flags as existing commands.
- `docs/SOP-video-transcription.md` — mandatory steps when transcribing new videos.

> Rule of thumb: before touching install, config/data paths, models, dependencies or UI, read the PRD/PLAN/LOG.

## Day-to-day commands

```bash
uv sync --extra gpu          # dev env with CUDA libs (plain `uv sync` without NVIDIA; removes them. --extra convert adds torch)
uv run pytest                # full offline suite (testpaths = tests)
uv run pytest tests/test_store.py::test_name   # single test
uv run ruff check .          # lint (line length 110; tests/* exempt from E501)
uv tool install --editable ".[gpu]"   # a `bytx` on PATH that runs this working copy
```

`bytx setup` downloads ASR models; `bytx doctor` checks the data folder, Deno, models, GPU and Ollama. Daily use should normally go through the installed `bytx`, not `uv run`.

## Data folder

Resolution order: `--config <file>` (its parent becomes the data folder) → `$BYTX_HOME` → `~/bytx` (`C:\Users\<you>\bytx` on Windows). First command creates it silently.

- Defaults ship in `src/bytx/defaults.toml`; user's `config.toml` is deep-merged over it (tables merge, scalars/lists replace).
- ASR models live in the Hugging Face cache (`HF_HOME`), not in the data folder. Find/load them only through `src/bytx/models.py` (`local_path`, `download`, `missing`).
- Tests autouse-fixture `BYTX_HOME` to a temp folder; never touch the real home folder in tests.

## Architecture constraints that are easy to break

- **Language is an explicit, recorded decision.** Every video is `bn` or `en` (`videos.language`). Never use Whisper language ID or YouTube metadata; both mislabel Bangla-with-English-words. When queueing videos, always pass `--lang bn|en|auto` (see SOP).
- **Pipeline status ladder:** `queued → transcribed → indexed → summarized` (or `failed`). `pipeline.run` re-queries inputs and is resumable/idempotent. Stage 1 (ASR) unloads before stages 2/3 (Ollama embeddings/summaries).
- **Ollama is optional.** Missing ASR models raise `ModelsMissing` and leave videos `queued`. Missing Ollama returns `RunSummary.stopped` and leaves videos `transcribed`, `failed=0`.
- **Raw ASR text is never modified.** `glossary.py` produces a separate `transcript.clean.txt` for corrections and primes the decoder for configured languages.
- **Custom segmentation in `transcribe.py`:** Silero-VAD clips (`max_clip_seconds`), per-clip decode, re-splitting near the current 224-token heuristic. This is not a verified universal hard limit, and cleaned text can hide raw saturation. Do not re-enable `repetition_penalty`/`no_repeat_ngram_size` casually; `collapse_repeated_ngrams()` handles repeats instead.
- **Storage is three-layered, all inside the data folder:** `data/library.db` (SQLite + FTS5 + migrations), `data/videos/<id>/` (DB-linked exports), `yt-transcribed-files/<date>/<channel> - <title>/` (human-readable copy + `INDEX.md`), `TRANSCRIBED_LEDGER.md` (append-only, checked by `bytx add`).
- **Platform ids:** YouTube bare 11-char id; Facebook `fb_<number>`. Downstream uses these exact ids.
- **Web security (R2):** `HOST = "127.0.0.1"` only, `TrustedHostMiddleware`, same-origin POST check, Jinja autoescape stays on. No `--host` flag.

## Testing

Fully offline. Mock yt-dlp, faster-whisper, Hugging Face downloads and Ollama; never call the network or GPU. `tests/conftest.py` puts `src/` on `sys.path` and configures UTF-8 stdio.

## CI

`.github/workflows/ci.yml`: `test` (Windows + Linux, `uv sync --locked`, ruff, pytest), `smoke` (Windows/Linux/macOS, install built wheel elsewhere, run `bytx --help` and `bytx status`), and `publish` on `v*` tags via trusted publishing after both jobs pass.
