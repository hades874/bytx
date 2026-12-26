# PRD: bytx on other people's computers

| | |
|---|---|
| Status | Distribution baseline approved 2026-10-22 (grilling session, Q1–Q27). R1 is complete and checked on fresh machines; `0.2.0` waits for the maintainer's go-ahead to merge, tag and publish; see the [status tracker](PLAN-distribution.md#status). Bangla/English transcription specification added 2026-11-03 in §12; model selection and quality validation are pending. |
| Owner | Hasan Farabi (maintainer) |
| Releases | **R1 = `0.2.0`** (installable package, technical users) · **R2 = `0.3.0`** (local web UI + Windows installer, non-technical users) |
| Additional milestone | **Bilingual transcription v1** (§12): explicit Bangla/English mixed-speech mode; package version assigned after its quality gate passes |
| Audience | The maintainer, contributors, and coding agents working in this repo |

## 1. Problem statement

**Original 2026-10-22 problem (before R1 engineering):** bytx worked only for someone on Windows with an NVIDIA GPU who cloned the repo and ran it from inside the repo folder. They had to install uv, ffmpeg, Deno and Ollama by hand, and torch for a one-time model conversion. A `pip`/`uv tool` install failed with "Config file not found", because `config.py` found `config.toml` by walking up to `pyproject.toml`. R1 code now addresses those install barriers; the fresh-VM checks and PyPI release remain open. The maintainer's own library still needs migration outside the repo (T11; 46 videos recorded 2026-11-03).

## 2. Goals

1. **Installable anywhere:** on a fresh Windows, Linux or macOS machine, `uv tool install bytx-transcribe` → `bytx setup` → `bytx add <url> --lang bn --run` produces a transcript with no clone, no torch and no manual ffmpeg or Deno install.
2. **Right-sized download:** users without an NVIDIA GPU never download the about 1.3 GB of CUDA libraries, and users without Ollama never download about 5 GB of LLM models, yet transcription and keyword search fully work for them.
3. **No terminal for non-technical users (R2):** a Bangladeshi Windows user double-clicks `setup.exe` and ends up at a Bangla-language browser page where they paste a link and get a transcript.
4. **Zero marginal cost per user:** all compute runs on the user's machine. Hosting is PyPI, Hugging Face and GitHub Releases, all free.
5. **The maintainer dogfoods it:** the maintainer's daily `bytx` is an install like any user's (editable), reading a library outside the repo, and the repo contains only code and docs.
6. **Preserve code-switched speech:** a video containing Bangla and English produces Bangla text in Bangla script and English text in Latin script, including switches within one sentence, under an explicit bilingual mode (§12).

## 3. Non-goals

| Non-goal | Why |
|---|---|
| Hosted web service | YouTube blocks yt-dlp from cloud IPs, GPU cost grows per user, and downloading on strangers' behalf carries legal exposure. |
| User accounts, multi-user, LAN access | `bytx serve` has no login, so it binds to `localhost` only. |
| Settings page in the UI | `config.toml` overrides are enough, and a settings page doubles the surface to maintain. |
| Auto-updater, telemetry | Upgrades are `uv tool upgrade bytx-transcribe` or re-running `setup.exe`. No data leaves the machine. |
| Code signing (for now) | Costs money every year. An unsigned `setup.exe` plus SmartScreen instructions in Bangla is good enough to start. |
| A smaller, faster Bangla model for CPU (for now) | Accuracy matters more than speed for transcripts. Revisit only if users report CPU speed stops them (see P2). |
| Auto-detecting language with Whisper LID or YouTube metadata | This is an existing rule: both mislabel Bangla mixed with English. The language is always an explicit choice. |
| Hindi or other languages | Out of scope for this effort. |

## 4. Personas

- **P-Tech, technical user (R1):** comfortable with a terminal and a README, on Windows, Linux or macOS, with or without an NVIDIA GPU.
- **P-BD, non-technical Bangladeshi user (R2, the primary audience):** a Windows laptop, often without an NVIDIA GPU, a slow or metered connection, prefers a Bangla UI, won't open PowerShell.
- **P-Max, the maintainer:** Windows + RTX 4070, an existing 45-video library, a Claude-driven transcription SOP, keeps tools and caches on `D:\`.

## 5. User stories

**P-Tech**
- As a technical user, I want to install bytx with one `uv tool install` command and run it from any folder, so that I don't have to clone the repo or remember where it lives.
- As a technical user without an NVIDIA GPU, I want a CPU-only install, so that I don't download 1.3 GB of CUDA libraries I can't use.
- As a technical user with an NVIDIA GPU, I want `bytx doctor` to tell me when I'm missing the GPU extra, so that I don't unknowingly transcribe at CPU speed.
- As a technical user without Ollama, I want transcription and keyword search to work and the LLM features to explain what's missing, so that I'm not left with videos marked `failed`.
- As a technical user who queued a video with the wrong language, I want `bytx remove <id>`, so that I can re-add it correctly without hand-editing the DB, folders and ledger.
- As a technical user, I want my settings file to hold only the settings I changed, so that upgrades bring new defaults.
- As a technical user, I want to explicitly queue a Bangla/English conversation in bilingual mode, so that English phrases stay in English and Bangla phrases stay in Bangla, even within the same subtitle cue.
- As a technical user, I want the selected mode and actual decoding settings saved with the transcript, so that queueing now, running later and reexporting later preserve an auditable language decision.

**P-BD**
- As a non-technical user, I want to download and double-click one installer, so that I never type commands.
- As a non-technical user, I want the app in Bangla, so that I understand every button and message.
- As a non-technical user, I want to paste a link and choose its language, so that the transcript comes out in the right script.
- As a non-technical user, I want to watch progress and retry failures, so that I know whether a long CPU run is still working.
- As a non-technical user, I want to click a line in a transcript and jump to that moment in the video, so that I can check what was said.
- As a non-technical user on a metered connection, I want Q&A and summaries to be an optional extra, so that the base install stays smaller.

**P-Max**
- As the maintainer, I want my library outside the repo, so that the public repo holds only code and I use bytx the same way users do.
- As the maintainer, I want my daily `bytx` to run my working copy, so that I test changes on my real library immediately.
- As the maintainer, I want tagged releases to publish themselves after tests pass on Windows and Linux, so that a broken build never reaches PyPI.

## 6. Requirements

The additional bilingual-transcription milestone is specified in
[§12](#12-banglaenglish-code-switched-transcription). It extends the language
decision and Add-page contracts without replacing the R1/R2 distribution goals.
Its CLI release is independent of the R2 web UI; its eventual UI uses the existing
Add, Queue, Library and Video pages. R2.3's bilingual *interface* and §12's bilingual
*speech recognition* are separate features.

### Release 1 (`0.2.0`): installable package, P0

**R1.1 Data folder (`~/bytx`, override `BYTX_HOME`).**
Holds the user's `config.toml` (overrides only), `library.db` with `videos/`, the readable transcripts folder, `TRANSCRIBED_LEDGER.md` and `glossary.txt`. Models are not stored here. Resolution order: `--config` → `BYTX_HOME` → `~/bytx`. Delete the walk-up `_find_project_root` (`src/bytx/config.py:335`). `ledger.ledger_path` (`src/bytx/ledger.py:25`) follows the new root.
- [x] `bytx status` works from any directory after a `uv tool install`.
- [x] On a machine with no `~/bytx`, the first command creates it. No error, no prompt.
- [x] Setting `BYTX_HOME` moves everything. `--config` still wins.
- [x] Tests cover all three resolution paths.

**R1.2 Packaged defaults plus user overrides.**
The current `config.toml` ships inside the package as the defaults. The user's file is deep-merged over it (tables merge, scalars replace).
- [x] A missing or empty user `config.toml` runs on the defaults.
- [x] A user file containing only `[asr]\ndevice = "cpu"` changes only that setting.
- [x] A default changed in a new release reaches users who didn't override it.

**R1.3 Pre-converted Bangla model on Hugging Face; `setup` downloads only.**
Publish `bytx/tugstugi-medium-bn-ct2`: a float16 CTranslate2 conversion of `bengaliAI/tugstugi_bengaliai-asr_whisper-medium`, Apache-2.0, with a model card crediting bengaliAI. The default config points `asr.models.tugstugi-medium-bn` at it with `already_ct2 = true`. `bytx setup` downloads every configured ASR model, plus the Ollama models when Ollama is reachable. It no longer needs `scripts/convert_model.py` (which today breaks installed wheels, `src/bytx/cli.py:167`). Reuse the `already_ct2` download branch of `scripts/convert_model.py:convert_or_download`, moved into the package. The `convert` extra and the script stay as maintainer tools.
- [x] A fresh install without the `convert` extra completes `bytx setup`.
- [x] `bytx run` before `bytx setup` stops with "run `bytx setup`", and every video stays `queued` (none marked `failed`).

**R1.4 Ollama is optional.**
`pipeline.run` (`src/bytx/pipeline.py:303-320`) checks Ollama once before the index stage. If it's unreachable, the run stops after transcription with a one-line hint. `doctor` reports Ollama as optional (a warning, not a failure). `setup` skips the Ollama pulls when Ollama is absent. `ask`, `search --semantic` and `summarize` print an "install Ollama to enable this" message.
- [x] With Ollama stopped, `bytx add <url> --lang bn --run` leaves the video `transcribed`, `failed=0`, and `show`, `export`, keyword `search` and `quality` work.
- [x] Starting Ollama and running `bytx run` again moves the video through `indexed` and `summarized`.

**R1.5 Dependencies and platforms.**
- `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` move to a `gpu` extra, limited to Windows and Linux. Plain `bytx` is CPU-only.
- `ensure_cuda_dll_paths` (`src/bytx/cuda_dll.py:41`) must tolerate the missing `nvidia` namespace. `find_spec("nvidia.cublas")` raises `ModuleNotFoundError` when the parent package is absent, which is exactly the CPU-only Windows install.
- `yt-dlp[default,deno]` replaces the manual Deno install.
- ffmpeg is no longer a user requirement. The pipeline never calls it (`src/bytx/fetch.py:216-226` downloads raw `bestaudio` and PyAV decodes it). `doctor` stops checking for it, and `bench` documents that it needs ffmpeg.
- On a non-`[gpu]` install, `doctor` runs `nvidia-smi` and, if it finds a GPU, suggests `uv tool install "bytx-transcribe[gpu]"`.
- When ASR runs on CPU, `WhisperModel` gets `cpu_threads` = physical cores (`src/bytx/transcribe.py:253`; the default today is 4).
- [x] A plain install on Windows downloads no `nvidia-*` wheel and transcribes on CPU without crashing.
- [x] `bytx-transcribe[gpu]` on the RTX 4070 runs `cuda/float16` (`doctor` shows no fallback note).
- [x] The install succeeds on macOS (CPU).
- [x] One real YouTube and one real Facebook download plus transcription succeed with ffmpeg off PATH and no system Deno. **This check gates dropping ffmpeg.**
- [x] CPU real-time factor on a Ryzen 5 5600 is re-measured with `bytx bench` against the 2.25 baseline.

**R1.6 `bytx remove <id>`.**
Port `scripts/redo_video.py` into the CLI with the same behaviour. A dry run by default; `--yes` deletes the DB row (segments, chunks and summary cascade), `videos/<id>/`, its readable-transcripts copy (then rebuilds `INDEX.md`), and its ledger entry. Delete the script.
- [x] The dry run lists exactly what would be removed and changes nothing.
- [x] After `--yes`, `bytx add` accepts the same URL again.
- [x] An unknown id exits non-zero with a clear message.

**R1.7 CI and release.**
GitHub Actions run `pytest` and `ruff check` on `windows-latest` and `ubuntu-latest` for every push and PR. A `v*` tag builds and publishes to PyPI through trusted publishing (no stored token).
- [ ] Tagging `v0.2.0` produces a PyPI release that `uv tool install bytx-transcribe` installs.
- [ ] A failing test blocks publishing. (Configured: the publish job needs every test and install job. It first runs on the `v0.2.0` tag.)

**R1.8 Docs and repo cleanup.**
- README: install (`uv tool install bytx-transcribe` / `"bytx-transcribe[gpu]"`), the data folder and `BYTX_HOME`, Ollama as optional, measured CPU speed with T5e's retry caveat rather than a universal 2.25× expectation, macOS CPU-only, a Linux GPU `LD_LIBRARY_PATH` note marked community-tested, the glossary format, and a responsible-use note (respect copyright and platform terms).
- `CLAUDE.md` and `docs/SOP-video-transcription.md` are rewritten for the installed `bytx`: no `env.ps1`, no `uv run`, and `bytx remove` replaces the redo script.
- `env.ps1`, `urls.txt` and `glossary.txt` (personal) leave the repo.
- [x] A README-only walkthrough on a fresh machine reaches a transcript.

### Release 1, P1

- `bytx setup` prints download sizes before starting.
- A Bangla README quick-start for P-Tech users who prefer Bangla.

### Release 2 (`0.3.0`): local web UI and Windows installer, P0

**R2.1 `bytx serve`.**
Starlette with Jinja2 templates and htmx. htmx is vendored into the package so the UI works offline. It binds to `127.0.0.1` only, opens the browser, and runs `pipeline.run` in one background worker thread (one job at a time, one GPU). It reuses `store`, `pipeline`, `rag` and `export` as they are.
- [ ] No code path binds to anything other than localhost.
- [ ] Closing the browser doesn't stop a running job. Restarting `serve` resumes the queue (the pipeline is already resumable).

**R2.2 Pages (exactly these).**
1. **Add:** paste one or more URLs and choose `bn`, `en` or `auto`. No language is pre-selected, and submit stays disabled until one is chosen.
   When the §12 UI extension ships, an optional Bangla + English control is added;
   it requires an explicit `bn` or `en` base language and cannot be combined with `auto`.
2. **Queue:** live status per video, with retry for failed videos.
3. **Library:** the video list, keyword search, and semantic search only when Ollama is present.
4. **Video:** the transcript with each timestamp linking to that moment in the source, the quality flags, txt/srt/vtt download, and remove (with confirmation).
5. **Ask:** shown only when Ollama is reachable. Answers cite timestamps that link to the source.
- [ ] Each page works with Ollama absent (Ask is hidden, semantic search is hidden).

**R2.3 Bilingual UI.**
Every visible string lives in one table per language (`bn`, `en`). Bangla is the default, and the switch is remembered in a cookie. Transcript text is never translated or modified.
- [ ] No hard-coded UI string outside the tables (a test enforces it).

**R2.4 Windows installer.**
`install.ps1` (in the repo, served from GitHub raw):
1. installs uv with its official installer;
2. runs `uv tool install bytx-transcribe`, or `"bytx-transcribe[gpu]"` if `nvidia-smi` finds a GPU;
3. installs Ollama with the official installer if the user chose it;
4. runs `bytx setup`;
5. creates Desktop and Start-menu shortcuts that run `bytx serve`.

`setup.exe` is Inno Setup wrapping `install.ps1`, with a checkbox: "Also enable Q&A and summaries (about 5 GB download)". CI builds it on each tag and attaches it to the GitHub Release. It's unsigned.
- [ ] On a fresh Windows 10/11 VM with no Python and no GPU, double-clicking `setup.exe` ends at the Bangla Add page without typing anything.
- [ ] Re-running `setup.exe` upgrades in place and keeps `~/bytx`.

**R2.5 Bangla quick-start.**
`docs/quickstart.bn.md`: download, getting past SmartScreen (*More info → Run anyway*, with a screenshot), first transcript.

### Release 2, P1

- A tester round with 2–3 non-technical Bangladeshi users before announcing `0.3.0`.

### P2: future considerations (design so these stay possible)

- A smaller Bangla model chosen automatically on CPU, if users report speed problems. Keep model choice per language in config, as today.
- Code signing for `setup.exe`.
- Access from other computers on the LAN, behind a login. Keep the bind address in one place.
- An update notice in the UI.

## 7. The maintainer's own setup (part of R1)

1. Run `uv tool install --editable ".[gpu]"` from the clone, so `bytx` is on PATH everywhere and runs the working copy.
2. Set permanent user environment variables to replace `env.ps1`: `BYTX_HOME` (a folder on `D:\`), `HF_HOME`, `OLLAMA_MODELS` (today `ollama-models/` in the repo), and `UV_CACHE_DIR` / `UV_PYTHON_INSTALL_DIR` if uv should keep its caches on `D:\`.
3. Look at the target first, then copy `data/` (15 MB), `yt-transcribed-files/` (4.6 MB), `TRANSCRIBED_LEDGER.md`, `glossary.txt` and `urls.txt` into `BYTX_HOME`.
4. Verify: `bytx status` shows every video in the old library (50 as of 2026-12-26), with expected statuses; `bytx search` returns hits and `bytx ask` answers with citations.
5. Only after verifying, and after asking, delete the old copies from the repo folder.

## 8. Success metrics

No telemetry, so only public counters and release checklists are used.

**Leading (checked every release)**
| Metric | Target |
|---|---|
| Fresh-VM install checklist (Windows, Ubuntu, macOS CPU) reaches a transcript using only README steps | Pass on all three before tagging |
| `setup.exe` fresh-VM check (R2.4) | Pass before tagging `0.3.0` |
| CI on Windows + Linux | Green on every tag |
| Bilingual-transcription milestone | Software acceptance matrix and held-out audio gates in §12 pass before claiming support |
| Install-failure GitHub issues in the first 30 days after a release | ≤ 3, each fixed in a patch release |

**Lagging (initial hypotheses, revisit 3 months after each release)**
| Metric | Source | Target |
|---|---|---|
| PyPI downloads | pypistats | 100/month by 3 months after `0.2.0` |
| `setup.exe` downloads | GitHub Release asset counts | 50 in the first month after `0.3.0` |
| Bangla model downloads | Hugging Face model page | Tracks PyPI + installer downloads (a gap means setup is failing) |
| Maintainer dogfooding | Repo state | No personal data in the repo, and every daily run goes through the installed `bytx` |

## 9. Open questions

| Question | Owner | Blocking? |
|---|---|---|
| Create a Hugging Face account and a `bytx` organisation. | Maintainer | Done 2026-11-06; Bangla model uploaded and checked (T8) |
| Claim `bytx-transcribe` on PyPI and configure the trusted publisher for this repo (`bytx` was taken by an unrelated project on 2026-11-03). | Maintainer | Pending publisher registered 2026-11-06; name remains unreserved until T10 uploads `0.2.0` |
| Do real YouTube and Facebook downloads work with ffmpeg off PATH, and does yt-dlp find the pip-installed Deno? **Partly answered 2026-10-22 (spike S0):** with neither ffmpeg nor Deno on PATH (the venv's Scripts folder off PATH, as in a `uv tool` install), yt-dlp reports `JS runtimes: deno-2.9.8`, so it finds the pip Deno by itself. A YouTube `bestaudio` download (webm/opus, 265 s) decoded with PyAV, no ffmpeg. **Facebook answered 2026-10-25 (T5d):** with the same setup, a BBC News বাংলা video (`fb_212219056950214`, 7:12) downloaded and transcribed into coherent Bangla. | Engineering | Answered |
| Do Linux GPU installs find the pip CUDA libraries without `LD_LIBRARY_PATH`? There's no Linux GPU machine to test on. | Community / engineering | No (documented as community-tested) |
| During the maintainer migration, reuse the existing local `models/` (3 GB) or download again from Hugging Face? | Engineering | Decided: `bytx setup` downloads from the Hub; T11 not done |
| Responsible-use wording in the README. | Maintainer | Approved as written 2026-11-06 |
| Measured first-time download total (plain, `[gpu]`, with Ollama) for the README. | Engineering | Answered 2026-12-26: about 3.5 GB, about 5 GB, and 4.5 GB more for the Ollama models; table below |
| Which multilingual checkpoint/profile preserves both scripts on the library's code-switched audio? | Engineering, with bilingual reference review | Blocks the §12 product path; answer with BT11/BT12 measurements |

First-time downloads, measured 2026-12-26 on GitHub's hosted machines
([run 51969176296](https://github.com/hades874/bytx/actions/runs/51969176296) and
[run 51927061693](https://github.com/hades874/bytx/actions/runs/51927061693)) as the bytes the network interface
received during each step:

| Step | Windows | Ubuntu | macOS |
|---|---|---|---|
| uv | 16 MB | 18 MB | 16 MB |
| bytx and its Python, plain | 181 MB | 222–231 MB | 151 MB |
| bytx and its Python, `[gpu]` | 1.52 GB | 1.68 GB | — |
| `bytx setup`, no Ollama (files: Bangla 1.53 GB, English 1.62 GB) | 3.17–3.24 GB | 3.15–3.28 GB | 3.28 GB |
| Ollama itself | not measured | 1.77 GB | not measured |
| Ollama's two models (`bge-m3`, `gemma3:4b`) | not measured | 4.5 GB | not measured |

## 10. Phasing and dependencies

No hard deadlines. Order:

1. **Code-only R1 work:** R1.1 data folder + R1.2 defaults → R1.4 Ollama optional → R1.6 `remove` → R1.5 dependencies (including the `cuda_dll` fix and the ffmpeg-off check) → R1.8 docs.
2. **Needs the maintainer:** Hugging Face account and organisation → model card and `hf upload` command prepared → the maintainer uploads with their own token → default config switched (R1.3).
3. **Release:** PyPI trusted publisher → R1.7 CI → fresh-VM checklist → tag `v0.2.0`.
4. **Maintainer migration** (section 7).
5. **R2:** R2.1 serve → R2.2 pages → R2.3 bilingual → R2.4 installer + CI build → R2.5 quick-start → tester round → tag `v0.3.0`.

The §12 milestone starts with reference creation and a benchmark-only experiment.
Production integration follows only after that quality gate passes. Coordinate
shared decoder changes with distribution T5e (temperature retries). This addendum
does not mark T5e complete, change its priority automatically, or commit the
feature to `0.2.0`/`0.3.0` before evaluation. See §12.16 for dependencies.

## 11. Decision log and measured facts

| # | Decision |
|---|---|
| Q1 | Purpose: open source / give away (not a team tool, not revenue) |
| Q2 | First users: technical, then non-technical Windows users |
| Q3 | No servers; everything local |
| Q4 | Maintainer's library moves to a per-user data folder |
| Q5 | Distribute on PyPI (`uv tool install bytx-transcribe`; the command, import package and data folder stay `bytx`) |
| Q6 | Officially Windows + Linux (NVIDIA), best-effort CPU-only on any OS including macOS |
| Q7 | Ollama optional |
| Q8 | Publish a pre-converted Bangla model on Hugging Face |
| Q9 | Packaged defaults + user overrides |
| Q10 | Maintainer uses an editable install; `env.ps1` leaves the repo |
| Q11 | Web UI in release 2 |
| Q12 | CI + PyPI trusted publishing |
| Q13 | Explicit `bytx setup` (the primary users are Bangladeshi, so the Bangla model is always needed) |
| Q14/Q19 | Use a `bytx` Hugging Face organisation (created and model published 2026-11-06) |
| Q15 | Data folder `~/bytx` |
| Q16 | `bytx remove` command |
| Q17 | Deno via the yt-dlp extra, drop ffmpeg (after verification), personal files out, keep `CLAUDE.md`/SOP, Linux GPU documented only |
| Q18 | UI: Starlette/FastAPI + Jinja + htmx |
| Q20/Q25 | CUDA libraries are an opt-in `[gpu]` extra; the installer picks it automatically |
| Q21 | `setup` downloads every configured model |
| Q22 | Bilingual UI, Bangla default |
| Q23 | Pages: Add, Queue, Library, Video, Ask; localhost only |
| Q24 | `install.ps1` + unsigned Inno Setup `setup.exe` |
| Q26 | Ollama is an installer checkbox |
| Q27 | CPU users get the same Bangla model, documented speed, and the thread fix |

Measured 2026-10-22:
- **CPU speed:** `tugstugi-medium-bn` on CPU int8 (Ryzen 5 5600, default 4 threads) took 404.5 s for a 180 s clip, a real-time factor of 2.25. No clips hit the token cap.
- **CPU speed, re-measured 2026-10-22 (T5d):** same machine, a different 180 s clip (`UkLJpcuJOIA` 1:00–4:00, 366 words), model load timed separately: 4 threads 161.2 s (RTF 0.90), 6 threads = physical cores 156.7 s (RTF 0.87), with identical output. The thread fix gains about 3%. The 2.25 baseline is not reproduced; its clip and conditions weren't recorded, so the README's "about 2.25×" may be pessimistic or clip-dependent. Superseded by the 2026-10-25 measurements below.

Measured 2026-10-25 (T5d):
- **Facebook without ffmpeg or Deno:** with neither on PATH (and the venv's Scripts folder off PATH), `bytx add <fb-url> --lang bn --run` downloaded and transcribed `fb_212219056950214` (BBC News বাংলা, 7:12): 896 words, 124 words/min, 90% covered, no quality flags, coherent Bangla. Dropping ffmpeg is safe.
- **CPU speed, three clips:** Ryzen 5 5600, int8, 6 threads, 1:00–4:00 of each video, model load timed separately (20–75 s). `UkLJpcuJOIA` 180.9 s (RTF 1.01, against 0.87 on 2026-10-22), `sTC-b7G1dnQ` 308.8 s (1.72), `f0XPHjhsaKA` 1423.6 s and 1328.1 s on a re-run (7.91, 7.38), with identical output each time.
- **Why one clip was ~7× slower under the 2026-10-25 defaults: temperature retries.** At that time bytx did not set `temperature` or `compression_ratio_threshold`, so faster-whisper re-decoded a clip at temperatures 0.2–1.0 when its text's compression ratio exceeded 2.4. Normal Bangla clips scored 1.8–2.3, but dense, fast Bangla speech scored 2.4–2.9 without repeating (UTF-8 Bangla compresses well). On the GPU, 9 of the 21 clips of `f0XPHjhsaKA` went through every temperature (12–17 s each instead of about 1.3 s) and still scored above 2.4 at 1.0: 136 s in total, against 19 s for `UkLJpcuJOIA` (no retries) and 32 s for `sTC-b7G1dnQ` (one retry). The old 2.25× fits a video with some such clips. The current, shorter schedule and README figure are recorded below; T5e's accuracy review remains open.
- **CUDA wheels (Windows):** cublas 528 MB + cudnn 712 MB + nvrtc 73 MB.
- **Licenses:** the Bangla source model is Apache-2.0; `deepdml/faster-whisper-large-v3-turbo-ct2` is MIT.
- **Library:** 45 videos; `data/` 15 MB, `yt-transcribed-files/` 4.6 MB, `models/` 3.0 GB.

As of 2026-11-06: the Bangla CT2 model is published and a fresh-cache download
of it succeeded; the maintainer's library has 46 videos since 2026-11-03.
The 2026-10-25 measurements above remain historical evidence, not an updated
CPU-speed promise. See [LOG-distribution.md](LOG-distribution.md) for dated checks.

Measured 2026-11-06 (T5e, provisional Bangla retry setting):
- On the maintainer's Ryzen 5 5600 / RTX 4070, downloaded the same three T5d
  source videos and prepared identical 1:00–4:00, 16 kHz mono WAV excerpts with
  PyAV (no ffmpeg on PATH). Model: the local `tugstugi-medium-bn` CT2 copy;
  faster-whisper 1.2.1, CTranslate2 4.8.2. Decode times below exclude model
  load and include WAV decode/VAD. The GPU used CUDA float16; CPU used int8 and
  six physical-core threads. Neither run modified the library transcripts.
- Tested the old faster-whisper temperature schedule, compression thresholds
  2.5/2.6/2.7/2.9/3.0, `temperature=0.0`, and shorter schedules. Chose the
  Bangla-only `[0.0, 0.2]` schedule: it still retries once, unlike disabling
  retries entirely. The English model keeps its original decoding defaults.

  | 180 s excerpt | GPU old → short schedule | CPU short schedule | Text vs fresh GPU old output |
  |---|---:|---:|---|
  | `UkLJpcuJOIA` | 16.28 → 17.46 s | 156.74 s (RTF 0.87) | Identical on GPU |
  | `sTC-b7G1dnQ` | 28.17 → 21.97 s | 208.57 s (RTF 1.16) | Identical on GPU |
  | `f0XPHjhsaKA` | 128.90 → 45.76 s | 423.53 s (RTF 2.35) | Four changed short spans in 567 baseline words (WER-as-difference 0.0088); no obvious omitted phrase in text comparison |

- The maintainer accepted existing transcripts as a regression baseline but no
  independent human-corrected reference was prepared. WER above measures a
  difference from ASR output, **not** recognition accuracy. The four changed
  spans still need a Bangla-speaking listener to check against the audio; neither
  this comparison nor a clean `quality` result proves there was no loss.
  CPU output differs somewhat from GPU output because compute types differ;
  their cross-device WER is not an accuracy result. The slow CPU clip is now
  roughly twice the RTF of the two controls rather than seven times, so T5e's
  original "about the speed of the other two" target is not conclusively met.

Measured 2026-12-26 (T5e, repeat runs):
- Temperature retries sample at random, so the same setting gives slightly
  different text each time it retries. On `f0XPHjhsaKA` 1:00–4:00 (GPU, float16)
  two runs of the old schedule differed from each other in 3 spans; three runs of
  the shipped `[0.0, 0.2]` differed from the old runs in 1–6 spans (2–8 words of
  about 568). Most are spelling variants; no phrase went missing. This replaces
  the single-run "four changed spans" above as the better estimate. It is still a
  comparison of ASR outputs, not an accuracy score. No timings were taken: another
  program was using the GPU.

## 12. Bangla/English code-switched transcription

| Item | Contract |
|---|---|
| Added | 2026-11-03, at the maintainer's request |
| Product outcome | Recognize Bangla and English as spoken, retaining each language's script within the same conversation and sentence |
| Requirement ids | BT1–BT15; normative requirements for this milestone |
| Implementation breakdown | [PLAN-bilingual-transcription.md](PLAN-bilingual-transcription.md), tasks B0–B6 |
| Status | Evaluation tools built on the `bilingual-bench` branch (not in `0.2.0`); no candidate has demonstrated the required accuracy, and the first one looks poor ([§12.17](#1217-corrections-from-building-the-evaluation-tools)) |
| Authority | This section defines required behavior. If the feature plan disagrees, this PRD wins. Earlier distribution requirements remain applicable except where this section explicitly extends them. |

“Must” is an acceptance requirement. Numeric accuracy targets below are release
criteria, not measured claims. Examples describe the proposed implementation;
the new flags are unavailable until that implementation ships.

### 12.1 BT1 — Problem, scope and transcript contract

**Observed failure.** The default Bangla path routes `bn` videos to
`tugstugi-medium-bn`, a Bangla fine-tune, and supplies the same language to every
decode clip. It frequently writes English speech phonetically in Bangla script.
`--lang auto` samples speech and chooses one whole-video language; it does not
recognize language switches. Correct classification as `bn` therefore does not
solve this defect. Rate, gaps and model confidence can all look normal.

The manual log for 2026-11-03 records this in `fb_1643578627429139`, a 13:56
Revolution Education and Consultancy video about Canadian provinces: Bangla-led
speech with substantial English, English passages transliterated into Bangla,
no quality flags. It is a regression source, subject to reference review.

**Required result.** For audio containing the following words, acceptable text is:

```text
আজকে আমরা permanent residency নিয়ে কথা বলব।
You need proof of funds. এরপর documents submit করবেন।
```

The English words must not become `পার্মানেন্ট রেসিডেন্সি` or a Bangla translation
when the reference identifies them as English. Bangla speech must not become
Romanized Bangla or an English translation. Preserve order, negation, names,
amounts and meaning. Both scripts may appear in one segment and one subtitle cue.

**Supported speech conditions:** Bangla-led and English-led conversations,
single-word English insertions, acronyms, multiword technical terms, full English
turns between Bangla turns, and switches inside a clause or sentence. Changes
between speakers are supported as ordinary sequential speech without speaker labels.
Pure Bangla/English intervals within a bilingual video remain valid; the decoder
must not force every clip to contain both scripts.

**Out of scope:** overlapping speakers/source separation, speaker diarization,
word-level language diarization, other language pairs, translation, general text
transliteration, automatic discovery of bilingual videos, cloud ASR, mandatory
Ollama correction, and a new transcript editor. “Bilingual” means code-switching
in sequential speech; it does not promise recovery of two simultaneous voices.

Conventional Bangla loanwords, proper-name spellings and mixed suffixes such as
`application-টা` follow the documented reference policy in BT11. The product must
not enforce a blanket rule that every historically English loanword uses Latin script.

### 12.2 BT2 — Explicit language/mode semantics and CLI

Keep `langs.SUPPORTED = ("bn", "en")`. Add a separate transcription mode with
canonical stored values `single` and `bn-en`. The latter identifies the language
pair, not a new language code. Do not add `mixed`, `mul` or `bn-en` as values of
`videos.language` or pass them to Whisper as a language.

In bilingual mode, `videos.language` remains the explicitly selected base
language: the decoder language anchor and default summary language. It does not
claim exclusive use of that language, nor represent an automatically measured
dominant language. This extends the old one-language-per-video assumption while
retaining the prohibition on Whisper language ID and YouTube metadata routing.

```powershell
# Queue and immediately process Bangla-led mixed speech
bytx add "<url>" --lang bn --bilingual --run

# Queue English-led mixed speech and run in a later process
bytx add "<url>" --lang en --bilingual
bytx run

# Inspect the selected policy
bytx list --bilingual
bytx list --lang bn --bilingual --platform facebook
bytx show <video_id>

# Compare without modifying the library transcript
bytx bench "<url>" --models large-v3-turbo --lang bn --bilingual --clip 01:00-03:00 --ref reference.txt

# Cross-check an existing transcript against an explicitly chosen timed reference
bytx compare <video_id> --against checked-reference.vtt
```

| Input | Required behavior |
|---|---|
| `add --lang bn --bilingual` | Store `language=bn`, `transcription_mode=bn-en` |
| `add --lang en --bilingual` | Store `language=en`, `transcription_mode=bn-en` |
| `add --lang auto --bilingual` | Reject before URL expansion, download or insertion |
| `add --bilingual` without explicit `--lang` | Reject, even when `asr.default_language` is set |
| Existing `add --lang bn`, `en` or `auto` | Preserve behavior; store mode `single` |
| Existing `add` without `--lang` | Preserve current default-language semantics; never enable bilingual mode implicitly |
| Unsupported language or mode through the Python API | Reject before queue mutation; CLI validation alone is insufficient |
| An already-known DB/ledger id, with a different requested mode | Skip under existing deduplication rules; do not change or overwrite the existing transcript |
| Multiple targets in one command | The explicit language/mode applies to each newly inserted video; duplicates keep their recorded decisions |
| `run` | Read recorded mode per video; no bilingual flag or new global queue mode |
| `list --bilingual` | Filter to `bn-en`, combining with existing filters by AND |
| `show` / list rows | Display base language and human-readable mode separately |
| `bench --bilingual` | Require explicit `bn` or `en`; reject pinned/English-only candidates; use the production profile resolver |
| `reexport` | Render stored words and provenance; do not run ASR or infer a new mode |

Use CLI usage errors for invalid option combinations (exit 2) and actionable
operational errors for missing models/configuration (exit 1). Preserve the
existing aggregate `run` reporting/exit convention for per-video failures; this
feature does not redefine all CLI exit statuses. No invalid bilingual request
may leave a partially queued set of targets.

### 12.3 BT3 — Configuration and profile resolution

Add a typed, immutable `BilingualAsrConfig` accessible as `cfg.asr.bilingual`.
Ship the following initial configuration, subject to the BT12 model decision:

```toml
[asr.bilingual]
model = "large-v3-turbo"
max_clip_seconds = 12
initial_prompt = ""
```

| Key | Type / default | Validation and precedence |
|---|---|---|
| `model` | Nonempty string / `large-v3-turbo` | Must name an existing `[asr.models.*]` entry with `language=""` |
| `max_clip_seconds` | Finite number / 12 | Accept 3–15 seconds inclusive; use 8/12 seconds in the initial experiment; reject booleans, NaN and infinity |
| `initial_prompt` | String / empty | Empty means no prompt. A nonempty value is mixed-mode context only; validate its token budget after loading the actual tokenizer |

Tables deep-merge using the existing config rules. Config paths and local model
sources retain the existing data-folder resolution. This table never enables the
mode globally; only an explicit recorded video request does that. There is no
`default_bilingual` or automatic bilingual detector in v1.

Resolve a per-video immutable `DecodeProfile` with at least mode, profile schema
version, model key/config, base language, clip limit, prompt and effective decode
options. For `single`, retain current model, prompt and per-model clip precedence.
For `bn-en`, use the bilingual model, clip limit and prompt; the 15-second override
on the existing English model must not override the mixed profile's 12-second limit.

Base settings such as device, compute type, beam size, VAD threshold/padding and
temperature/retry settings come from the existing ASR configuration and resolved
runtime defaults. Bilingual v1 fixes `task=transcribe`, `multilingual=False`,
`without_timestamps=True`, `condition_on_previous_text=False`,
`repetition_penalty=1.0` and `no_repeat_ngram_size=0`. These mode-specific values
take precedence over global settings and must be documented in `defaults.toml`
and recorded in provenance. No existing single-mode values are changed.

Resolve the profile when processing a queued video, not by storing a live Python
object in SQLite. Mode and base language are frozen at add time; ordinary config
changes before execution may change the selected model/settings. On successful
execution, save the actual effective profile. Later config changes must not
rewrite that provenance. Retrying ASR after a pre-commit failure resolves the
current config again; artifact repair of a committed transcript uses its saved profile.

Do not mutate shared `AsrConfig`, `AsrModelConfig` or a cached `Transcriber` to set
one video's mode. One loaded turbo model may serve `single/en`, `bn-en/bn` and
`bn-en/en` profiles consecutively without prompt or clip-limit leakage.

### 12.4 BT4 — Model choice, loading and decoding contract

**Selection order:** first evaluate the already configured multilingual turbo
checkpoint, then full multilingual `large-v3` if required. Do not select a model
solely because its card lists both languages. The BT12 held-out gate determines
which checkpoint/profile is shippable. Default model selection remains provisional
until that report exists.

All paths/downloads go through `models.py`. Extend its model-identity reporting
as needed; do not add separate Hugging Face access in the decoder, CLI or evaluator.
`required_model_keys()` includes the configured bilingual model, deduplicated with
the active and language-routed models. `setup`/`doctor` show it and its download
size using their existing behavior. The current turbo choice adds no distinct
checkpoint to the shipped required set.

At model load, validate actual multilingual capability and availability of `bn`
and `en` language tokens. An empty config `language` alone is insufficient if the
user points it at an English-only checkpoint. Reject incompatible checkpoints
clearly; never allow faster-whisper to silently coerce the anchor to English.

Each mixed clip is decoded with the equivalent explicit call:

```python
segments, info = model.transcribe(
    clip,
    language=profile.base_language,  # exactly "bn" or "en"
    task="transcribe",
    multilingual=False,
    vad_filter=False,              # bytx already planned the audio clips
    without_timestamps=True,
    condition_on_previous_text=False,
    repetition_penalty=1.0,
    no_repeat_ngram_size=0,
    initial_prompt=profile.initial_prompt or None,
    beam_size=profile.beam_size,
    # Pass/record the effective retry and confidence options as well.
)
```

Explicitly prohibit `language=None`, `task=translate`, `detect_language()`, and
`multilingual=True` in this path. The checked faster-whisper 1.2.1 implementation
uses `multilingual=True` for repeated window language detection. It is not a
two-language decoding allowlist. A language token conditions a multilingual
decoder; it is not a hard script restriction. Mixed-script quality under a fixed
anchor must be demonstrated, including long turns in the other language.

Do not split a clip into exclusively `bn`/`en` routes based on Whisper LID,
YouTube metadata, Bangla-function-word proportions, output script proportions or
cross-model log-probability comparisons. Keep the existing whole-video `auto`
classifier confined to mode `single`.

`initial_prompt` supplies recognition context, not a chat instruction. Evaluate
an empty prompt and a short mixed-script example on the development set. Never
include held-out reference sentences in a prompt. Do not inherit the global
single-language `initial_prompt` or glossary decoder priming in mixed mode;
`asr.bilingual.initial_prompt` is the sole mixed prompt in v1. Existing glossary
replacement rules may still produce the separate cleaned transcript after ASR.

`TranscriberPool` retains one loaded model. Group selected queued work stably by
resolved model identity to reduce reloads, preserving input order within a group.
Different anchors/prompts sharing a model do not require a model reload. Unload
the pool on exceptions and before embedding/summarization stages. Keep existing
CUDA/compute-type/CPU fallback behavior, but never substitute a different ASR
checkpoint or disable mixed mode silently after an error.

### 12.5 BT5 — Segmentation, truncation and raw-text integrity

Keep 16 kHz audio decoding, custom Silero-VAD speech planning, real sample offsets,
and per-clip confidence. The effective bilingual clip limit controls both VAD's
maximum speech duration and bytx's subsequent clip planning. Preserve existing
padding/slack rules and minimum recursive clip length (`MIN_CLIP_S`, currently
1.5 seconds). VAD detects speech, not language changes.

For each planned range, decode using the same profile. Re-split an oversized or
suspected truncated range near its quietest central point, retry both child
ranges, and retain their real offsets. Parent text must not also be emitted.
Do not count overlapping padding as extra speech coverage or duplicate words.
All emitted segments require finite times, `0 <= start_s < end_s`, increasing
indices, chronological order and bounds within the decoded audio duration.

Use actual generated token counts before `collapse_repeated_ngrams()` when
checking saturation; cleanup can hide a generation that reached its limit.
Distinguish the existing conservative 224-token re-split heuristic from the
actual installed decoder's maximum generation/context budget. Record the effective
generation limit, prompt tokens and re-split trigger in provenance. Verify this
behavior against the installed faster-whisper/CTranslate2 version; do not assume
that 224 is a universal hard maximum. When the tokenizer is available, do not
estimate a mixed clip's token density using only English characters-per-token.

For v1, reserve at least 224 text-generation tokens after the complete decoder
prompt, including special/control tokens. Require
`decoder_prompt_tokens + 224 <= actual_context_limit`; otherwise reject the prompt
with its measured token count and available budget. This reserve is a conservative
bytx policy, not a claim about the model's maximum generation length. Do not
silently shorten the user's prompt or truncate audio. If a minimum-size
clip still saturates the limit, increment `truncated_unresolved`, retain the
available output and surface a warning. Do not report it as a verified transcript.

Preserve `clips`, `resplit`, `truncated_unresolved`, `speech_seconds` and
`audio_seconds` diagnostics. Add retry/temperature diagnostics needed by BT11
without replacing existing confidence fields. The source transcript remains the
decoder output under bytx's existing repetition cleanup; do not add translation,
script conversion, grammar rewriting or LLM reconciliation. Glossary corrections
remain exclusive to `transcript.clean.txt`.

### 12.6 BT6 — Schema, persistence and provenance

Use an additive SQLite migration from the current schema v4 to v5, or the next
unused version if another migration lands first. Add:

```sql
ALTER TABLE videos ADD COLUMN transcription_mode TEXT NOT NULL DEFAULT 'single'
    CHECK (transcription_mode IN ('single', 'bn-en'));
ALTER TABLE videos ADD COLUMN asr_settings_json TEXT;
```

Fresh databases must have the equivalent schema. Migration/version updates must
be transactional, preserve existing rows/FTS relationships and be safe to reopen.
Backfill only mode `single`; leave old provenance NULL. Do not guess old settings,
change language/status, rewrite segment text, move exports or modify the ledger.
No segment language column or new transcription status is required.

The application must validate `bn-en` rows have explicit `bn`/`en` language values.
A corrupt mixed row with NULL/unsupported language fails preflight with its id;
it must not enter `detect_one()` or fall back to `asr.default_language`.

Update `Video` serialization, insertion, reads and list filters. Metadata refresh
through `upsert_video()` must preserve the existing mode/provenance when the
incoming metadata object does not explicitly provide them. Do not let a dataclass
default `single` reset an existing mixed request; use a separate metadata update
or an explicit “not supplied” sentinel. Existing id/ledger deduplication remains.

Store `asr_settings_json` as a versioned JSON object, decoded as an object in
exports rather than as an escaped JSON string. Minimum required content:

| Group | Required values |
|---|---|
| Identity | Provenance schema version, decode-profile version, mode, language anchor |
| Model | Actual key, configured source, resolved HF commit when available; local folder identity when using a local source |
| Runtime | bytx, faster-whisper and CTranslate2 versions; actual device and compute type |
| Decode | Task, multilingual flag, beam size, temperatures, compression/log-probability/no-speech thresholds, timestamp/history/repetition settings |
| Context | Exact effective prompt, prompt token count, decoder glossary priming disabled |
| Segmentation | Sample rate, clip limit, VAD enable/threshold/padding/minimum silence, token/re-split limits |
| Diagnostics | Clip/re-split/unresolved counts, audio/speech duration, available retry counters |

Record effective defaults, not just explicitly supplied kwargs. Use JSON null
for genuinely unavailable identity/diagnostics plus an explanatory identity kind;
do not invent a revision. Obtain HF snapshot identity locally without a network
call. For local models, record resolved source plus a model-file fingerprint
(at least size and modification time); a content hash may be cached, but a v1
transcription must not reread gigabytes solely to compute a hash on every video.
These local observations identify the execution; they do not claim bit-for-bit
reproducibility for unversioned local checkpoints.

Commit successful segments, source/model, transcription time and provenance as
one database unit. Existing helpers that commit internally cannot be called as
though an outer transaction made them atomic; introduce a store operation or
transaction-aware helpers. On decode failure, do not commit partial new segments
or successful-looking provenance. `TranscribeResult.language` stays the explicit
anchor; expose mode/profile metadata separately.

### 12.7 BT7 — Pipeline, subtitles and failure recovery

`add_targets()` accepts and validates the explicit mode. A later process reads
it from SQLite. `transcribe_one()` resolves the profile before selecting an ASR
model. Mixed mode always fetches audio and uses ASR in v1, regardless of uploader
subtitle availability. A `bn` or `en` caption label cannot establish that the
track preserves both spoken languages. This policy persists across queue-only
adds and does not rely on the transient `--force-asr` override.

Single-mode human-subtitle preference, Facebook/YouTube id conventions, URL
handling, status ladder, queue limit and selection rules otherwise remain.
`run --limit` selects rows before model grouping; adding one bilingual video with
`--run` still processes the selected existing queue, as documented today.

| Condition | Required state/action |
|---|---|
| Invalid bilingual profile or row | Preflight before stage-1 mutation; print the key/video and correction; no automatic language guess |
| Configured ASR model missing | Raise `ModelsMissing` with `bytx setup` guidance; selected videos remain queued; no per-video failure count |
| Download, model load or decode fails | Existing per-video failed/error/attempts reporting; retain recorded language/mode; no partial transcript commit |
| Interrupted before successful transcript commit | A later run may retranscribe that video from its start; clip-level checkpointing is out of scope |
| Successful transcript commit | Durable source text and profile; mark `transcribed` in the same transaction so the status never references unsaved segments |
| Export fails after a durable transcript | Keep `transcribed`, log the affected path and `bytx reexport <id>` repair instruction; do not mark ASR failed or rerun it |
| Shared copy or ledger append fails | Best-effort warning as today; preserve transcript/provenance; no duplicate ledger entry on a later successful append |
| Ollama unavailable or models absent | Return `RunSummary.stopped`; leave usable transcript at `transcribed`, `failed=0` for this condition |
| Later indexing/summary fails | Retry from the earliest unfinished downstream stage; retain transcript/profile |

The database is the recovery source. Write derived files via a temporary sibling
and replace the target after a complete write so interrupted exports do not leave
partially written JSON/text files. Filesystem and SQLite are not one transaction:
after a crash immediately following DB commit, `reexport` must reconstruct all
transcript artifacts without ASR, changing the mode or redownloading a model.
This is a narrowly scoped durability requirement for the new commit path, not a
new job scheduler or resumable per-clip transcription system.

Honor existing ASR/Ollama resource separation even when a callback, export or
downstream operation raises. CPU fallback may change device/compute provenance;
it must not change the chosen checkpoint, anchor or mode.

### 12.8 BT8 — Exports, library search, comparison and summaries

Keep existing paths, filenames, folder naming, `.video_id` markers and platform
ids. Do not introduce a second competing raw transcript or new storage root.

| Artifact / consumer | Required behavior |
|---|---|
| `data/videos/<id>/transcript.txt`, `.srt`, `.vtt` | Emit stored mixed-script text without script conversion; keep existing cue-time precision |
| `data/videos/<id>/transcript.json` | Add `transcription_mode` and `asr_settings` object/null; retain existing `language`, `asr_model`, source and segment fields |
| `info.json` | Include the persisted mode/profile fields when serializing the video; never reconstruct effective settings from current config |
| Human-readable transcript copy | Same mixed text in its existing txt/vtt/json files; no new mandatory SRT copy where one is not currently produced |
| Shared `metadata.json` | Include base language, mode, actual model and structured `asr_settings`, transcription time, existing quality and glossary counts |
| `INDEX.md` and CLI displays | Identify mixed mode explicitly without relabeling every old Bangla transcript as bilingual |
| `transcript.clean.txt` | Optional glossary-derived copy; raw files and DB text remain unchanged |
| FTS5 keyword search | Find Bangla and English terms present in the same segment, returning its existing source timestamp |
| Semantic indexing/Q&A | Pass original mixed text to the existing multilingual embedding/chunking path; preserve citations and current answer-in-question-language policy |
| `reexport` | Rebuild both transcript locations and index using DB text/profile; retain original model/provenance even after config changes |

JSON additions are backward-compatible fields. Use `ensure_ascii=False` for
human-readable JSON and UTF-8 for all output. A genuine old transcript exports
`transcription_mode=single` and `asr_settings=null`. Missing historical provenance
is not an error. Malformed non-NULL stored provenance must surface an actionable
error identifying the video; do not substitute today's settings.

For a bilingual video, `compare` without `--against` must stop before network
access with guidance to supply an independently checked mixed-script WebVTT or
`.json3` reference. Existing parser support is unchanged; plain `.txt` is a
benchmark reference, not a timed `compare` reference. An explicitly supplied file
is user-selected evidence, not automatically certified correct. Never interpret
YouTube's translated caption track or a low disagreement score as proof of fidelity.

`summarize.language="auto"` uses the recorded base language; explicit `bn`/`en`
overrides continue to work. Prompts should retain English names/acronyms/technical
terms as appropriate, but summary output is not the verbatim transcript and need
not repeat its exact language mix. Do not pass `bn-en` to the summary-language
instruction. Missing Ollama never blocks transcript/export/keyword operations.

### 12.9 BT9 — R2 web extension

This requirement applies when the R2 Add/Queue/Library/Video surfaces exist. It
does not block a validated CLI-only release or add pages to R2.2.

- Add a checkbox labelled **Bangla + English (preserve both scripts)** with a
  Bangla equivalent in the existing translation tables. Default unchecked.
- The existing base-language radios remain unselected initially. Checking mixed
  mode requires `bn` or `en`; disable `auto` while checked and show the reason.
  Do not silently replace a previously chosen `auto` value with `bn`.
- POST carries a validated base language and canonical mode. The server rejects
  missing/invalid combinations with 400 before enqueueing, even if JavaScript is
  disabled or a forged form bypasses the controls. An absent checkbox means
  `single` for backward compatibility with existing forms.
- Queue, Library and Video show base language and mixed mode. Their rendering
  must not translate, transliterate or normalize stored transcript text.
- The base HTML `lang` is a real `bn` or `en` code, and the transcript may contain
  both scripts. Do not set `lang="bn-en"` or invent word-language annotations.
- Downloads use the same exports as CLI. Keep UTF-8 and the established Bangla
  font stack. Long mixed phrases must wrap without hiding timestamps or controls.
- Preserve `HOST=127.0.0.1`, TrustedHostMiddleware, same-origin POST enforcement,
  Jinja autoescape, translated visible strings and Ollama-dependent visibility.

### 12.10 BT10 — Diagnostics, compatibility and installation

CLI progress/log output identifies video id, base language, mode and chosen model
at transcription start. Record actual device/compute and existing truncation or
coverage warnings. Decoder confidence is a heuristic, not language verification.
Do not add a “bilingual verified” indicator based solely on script percentages,
words/minute, confidence or successful pipeline completion.

Export warnings must name the failed artifact and repair command. Final reporting
must distinguish “transcript saved” from “all requested files written”; a warning
cannot be hidden behind `failed=0`. Preserve the current human review requirement.
No telemetry, remote quality scoring or transcript upload is introduced.

The v1 implementation uses the existing faster-whisper/CTranslate2/PyAV/NumPy/
jiwer stack. No new torch, transformers, diarization or LLM runtime is required
for normal use. All inference and provenance collection work without network
after setup; the normal platform download is still needed to fetch new video audio.
`bench --clip` keeps its existing ffmpeg requirement; the normal transcription
path must not gain that requirement.

Default installation must not gain a distinct larger checkpoint merely because
full `large-v3` is evaluated. If it wins, publish a tested explicit config override
and actual download/resource costs. Any later change to the default model is a
separate documented release decision requiring fresh validation. CPU-only installs
remain usable and must not acquire CUDA packages unless the existing GPU extra
is selected. Do not silently route slow CPU users to a different, unvalidated model.

Model lookup/configuration errors identify the relevant TOML key. A missing model
instructs `bytx setup`; an incompatible pinned/English-only model instructs the
user to choose a multilingual entry. Runtime OOM may use the existing supported
load fallback or fail visibly; it must not deliver a Bangla-only transcript under
a bilingual label. Preserve existing artifact and ledger deduplication.

### 12.11 BT11 — Reference corpus and reproducible evaluation

Speech quality is a mandatory manual/benchmark gate, separate from offline CI.
Start with at least **40 source clips totaling at least 20 minutes**, at least
**four source videos** and **four speakers**, with both YouTube and Facebook
represented. A source clip is an evaluation excerpt (often 20–60 seconds), not
one internal 8/12-second ASR decode clip.

Use a development split and a held-out split with no shared source video. Include
both conversation anchors in each split, at least two source videos in held-out,
and additional videos if required to cover both platforms/anchors without leakage.
Held-out must include at least 100 English reference words, 300 Bangla reference
words and 30 annotated switches. Freeze and record split membership before tuning.
Do not claim broad generalization from this small local acceptance corpus.

Cover the following conditions, allowing a clip to have several labels:

| Condition | Required examples |
|---|---|
| Short insertions | Single English term/acronym inside Bangla grammar; Bangla term inside English grammar |
| Within-sentence switches | Multiple language changes without a silence boundary |
| Longer turns | At least one 30-second English passage in Bangla-led speech and the reverse |
| Sequence stress | English introduction followed by Bangla; Bangla introduction followed by English |
| Domain vocabulary | Immigration/education terms, names, `IRCC`, numbers and negation |
| Acoustics | Clean/quiet/fast speech plus realistic background noise |
| Controls | Pure Bangla, pure English, silence/non-speech, and clips crossing VAD/split boundaries |
| Regression | Checked excerpts from `fb_1643578627429139`, including a substantial English passage |

A bilingual listener transcribes and checks every scored reference against the
audio, recording unresolved/inaudible intervals. Review spelling rules before
tuning: English lexical items in Latin, Bangla in Bangla script, predefined name
variants, conventional loanwords and mixed suffix tokenization. Reference flags
must distinguish ambiguous borrowing from unequivocal English passages. Resolve
ambiguities before scoring or exclude them with duration/word counts reported.
Do not remove difficult clearly spoken switches merely because a model gets them wrong.

Store a versioned UTF-8 manifest outside the personal library, with at least:

```json
{
  "schema_version": 1,
  "reference_policy_version": "bn-en-v1",
  "clips": [{
    "clip_id": "example-001",
    "video_id": "fb_1643578627429139",
    "platform": "facebook",
    "audio_path": "clips/example-001.wav",
    "audio_sha256": "<actual hash>",
    "source_start_s": 60.0,
    "source_end_s": 90.0,
    "base_language": "bn",
    "speaker_ids": ["speaker-01"],
    "split": "development",
    "conditions": ["within_sentence", "acronym"],
    "reference_text_path": "references/example-001.txt",
    "reference_spans_path": "references/example-001.spans.json",
    "reference_sha256": "<actual hash>",
    "reviewed": true
  }]
}
```

Paths resolve against the manifest's directory. Timed reference spans contain
start/end relative to the excerpt, verbatim text, `language=bn|en|ambiguous`, and
switch/review annotations. The plain reference text must agree with the ordered
spans after the documented whitespace rules. Validate schema, hashes, finite
bounds, supported labels, reviewed state and split membership before inference.
Placeholder hashes in this example are not valid evaluation input.

Add a maintainer evaluation runner, for example
`scripts/evaluate_bilingual.py --manifest <file> --config <file> --output-dir <dir>`.
It must use the same profile/transcription implementation as production, accept
already prepared local audio, and never enqueue into the user's real library.
Exact script internals may follow the feature plan, but the manifest and report
contracts in this PRD are required. Private audio/references are not committed
without a deliberate redistribution decision; synthetic text fixtures may be.

Experiment sequence:

1. Save current single-mode Bangla and English baselines on identical source audio,
   selecting the baseline according to each excerpt's explicit base language.
   Also save the Bangla-fine-tune baseline for Bangla CER comparison.
2. Evaluate turbo with fixed explicit `bn` and `en` anchors on their respective
   groups. No automatic per-clip selection or best-of-two held-out oracle.
3. Compare no prompt vs a short mixed example, and 8 vs 12 seconds, on development.
   Only investigate beam 5 if beam 1 is inadequate. Change one variable at a time.
4. Evaluate full `large-v3` if turbo fails; configure/download it explicitly.
5. Freeze the chosen model revision, profile, normalization and scorer before
   held-out evaluation. Evaluate the final profile on CPU and NVIDIA GPU, recording
   runtime differences. If a configuration changes, its accuracy claim needs revalidation.
6. Retain raw hypotheses, per-clip metrics, failed clips and aggregate counts.
   Do not discard failures or keep reusing held-out audio as a development set.

Extend `bench` with optional `--output-dir <dir>` to save its full hypothesis,
segments, effective profile and metrics rather than only the first 300 characters.
Never write benchmark output over a library transcript. Reject invalid bilingual
model/profile/reference input explicitly and mark failed candidates in the report;
a failed candidate has no successful score.

### 12.12 BT12 — Metrics and model-selection gate

Freeze a deterministic scorer with a recorded version. Normalize NFC and whitespace;
case-fold Latin text for lexical scores and remove only documented punctuation.
Keep original transcripts alongside normalized scoring text. Do not translate,
transliterate, strip a script, remove negations, or drop missing words. Do not
convert numerals to spoken words unless an explicit reference policy was frozen
before evaluation. Keep accepted spelling variants within the intended script.

For mixed suffixes, the scoring policy separates lexical units at the Latin/Bangla
boundary and punctuation (e.g. `application-টা` supplies an English `application`
and Bangla `টা` unit). Reference language labels apply to those units. This is
scoring-only tokenization and must not rewrite displayed/exported text.

Required calculations:

- **Mixed WER:** `(substitutions + deletions + insertions) / reference_word_count`
  over the entire mixed transcript. Report the raw edit counts.
- **English retention:** correctly aligned English reference units recognized in
  Latin script divided by all scored English reference units. A deletion,
  Bangla transliteration, translation or wrong English word is a miss. Insertions
  are penalized by WER; they do not increase retention.
- **Bangla CER:** character edit distance on reference-aligned Bangla units divided
  by Bangla reference characters, using the frozen NFC/code-point policy. Keep
  wrong-script substitutions in the hypothesis so they count as errors. Attribute
  inserted units to the preceding reference unit's language, or the following
  unit at the beginning, using the same rule in all candidates. Build ordered
  reference/hypothesis streams for those attributed units, separated by one space,
  and score their character edit distance including the spaces; report that policy.
  Manually review ambiguous cross-language alignments and retain the correction trail.
- **Switch audit:** listen to the annotated switch regions and label omissions,
  substitutions, script changes, translations and fabricated content. Report counts
  per switch/condition; script proportions alone are not an accuracy metric.
- **Runtime/resource metrics:** cold load seconds, warm decode seconds, actual audio
  duration, `RTF=warm_decode_seconds/audio_seconds`, peak process RAM and available
  GPU VRAM measurements, device/compute type, retries and unresolved truncation.
  Report resource sampling method and unavailable measurements explicitly.

Score the uncorrected source transcript before glossary replacement. Report pooled
counts and per-video, per-anchor and per-condition breakdowns. Compare the same
audio, normalization and compute profile; do not mix cold loads into one RTF and
exclude them from another. No tight latency SLA is promised for this batch CLI;
CPU/GPU measurements and practical limits must be published before release.

**Required held-out acceptance thresholds:**

| Gate | Pass condition |
|---|---|
| English retention | At least 90% pooled, with both anchor groups reported and each group meeting 90% |
| Bangla preservation | Pooled Bangla CER no more than 0.02 absolute (2 percentage points) above the Bangla-fine-tune baseline, evaluated separately for each anchor group |
| Overall mixed recognition | At least 20% relative WER reduction against the corresponding current single-mode baseline for each anchor group |
| Long opposing-language turns | Human audit finds coherent original-language text with no translated or wholly transliterated turn |
| Switch coverage | No newly omitted intelligible whole clause/turn at a switch; document individual word errors and all unresolved spans |
| Hallucination | No copied prompt sentence or fabricated whole sentence in the scored held-out excerpts |
| Timing | Valid ordered cues, no duplicate parent/child output, no systematic dropped/repeated phrases at VAD or recursive-split boundaries |
| Resource behavior | Both supported CPU and GPU runs complete on the recorded machines without silent checkpoint/mode substitution; costs and fallbacks reported |

Relative WER improvement is `(baseline_wer - candidate_wer) / baseline_wer`.
If baseline WER is zero, require candidate WER zero and report that the relative
ratio is undefined; do not divide by zero. Report corpus sizes and uncertainty
from the small sample, and retain all failure examples.

Both explicit anchors are part of the proposed v1 interface. If either anchor
fails, general availability of that interface is blocked. A benchmark-only or
clearly labelled experimental branch may continue; it must not be described as
validated v1. Do not lower thresholds after looking at held-out output without a
documented product decision and a fresh independent held-out evaluation.

If general multilingual decoding cannot pass, evaluate code-switch-trained
Bangla/English models or fine-tuning with mixed-script references. A two-pass
system requires aligned audio-grounded selection and a review/abstain mechanism;
it is separate research. Do not ship heuristic splicing of two model outputs or
text-only LLM rewriting as a substitute for passing these gates.

### 12.13 BT13 — Automated verification and acceptance matrix

All normal tests remain offline and CPU/GPU-independent. Mock platform access,
Hugging Face, faster-whisper, model capability checks and Ollama; the test fixture
must continue to isolate `BYTX_HOME`. Fake mixed-script outputs verify data flow,
not recognition accuracy. Synthetic scorer fixtures require no real audio.

| Test area | Minimum required cases | Requirement coverage |
|---|---|---|
| CLI/API request validation | Explicit bn/en success; missing language/auto/invalid pair rejected with no expansion or queue mutation; duplicate ids unchanged | BT1, BT2 |
| Config resolution | Deep merge, invalid model/type/range, pinned model, actual English-only checkpoint, local-source resolution, deduplicated setup model list | BT3, BT4 |
| Profile isolation | Same loaded turbo serves single/en then mixed/bn then mixed/en, with independent prompts and clip limits; global single settings retained | BT3, BT4 |
| Decode contract | Assert exact explicit language/task/multilingual/history/repetition options; fail a fake if any LID call occurs; no hidden subtitle route | BT4, BT7 |
| Segmentation | Mixed text spans a boundary, dense token output, raw saturation hidden by repetition cleanup, minimum-size saturation, invalid prompt budget, offset and ordering checks | BT5 |
| Migration/store | Fresh schema; each supported historical schema upgrades; reopen is idempotent; mode/provenance round-trip; metadata upsert preserves them; rollback on failed result write | BT6 |
| Recovery | Interrupted ASR, model unload on error, committed transcript with export failure, reexport repair after config changes, downstream-only retry | BT6, BT7 |
| Optional dependencies | Missing model leaves queued; Ollama absent leaves usable transcribed text; CPU path has no required CUDA/Ollama | BT7, BT10 |
| Text/export | Exact Bangla/Latin content survives all current formats and both locations; structured provenance; old NULL provenance; malformed non-NULL provenance error | BT8 |
| Retrieval/summary/compare | Both scripts in one FTS result; mixed semantic chunks/citations; base-language summary; bilingual compare requires explicit timed reference before network access | BT8 |
| Scorer | Perfect transcript, deletion, wrong script, added English hallucination, mixed suffix, Unicode normalization, zero baseline WER, failed candidate exclusion | BT11, BT12 |
| Web when present | Controls/i18n, forged or ambiguous POST rejected, no silent auto-to-bn switch, mixed-text escaping, downloads and localhost security | BT9 |

Implementation changes must pass `uv run pytest` and `uv run ruff check .` and the
existing Windows/Linux CI and wheel-install smoke checks. Add meaningful tests
for new contracts rather than mirroring every helper. CPU/GPU recognition runs
are manual acceptance evidence; do not download models or call the network in CI.

### 12.14 BT14 — Manual validation, documentation and existing libraries

Before release, run the frozen BT12 evaluation plus at least two complete videos:
one Bangla-led mixed conversation (including the known regression video if usable)
and one English-led mixed conversation. Cover both supported platforms across
the full-video checks. Queue in one process and run in another. Include CPU-only,
NVIDIA GPU and Ollama-absent sessions in the recorded manual matrix.

Use an isolated scratch `BYTX_HOME`. Read beginning, middle and end text; listen
at every selected switch, long opposing-language turn, suspicious gap and flagged
clip. Inspect txt/SRT/VTT/JSON and the readable copies. Confirm English words are
correct Latin text and Bangla remains coherent; `failed=0` is insufficient. Then
check keyword retrieval in both scripts, explicit-reference comparison and optional
summary behavior. Record hardware, versions, model identity, corpus revision,
config, timings, warnings and limitations in a dated evaluation report linked from
`LOG-distribution.md`. Do not describe unperformed checks as completed.

Update README, Bangla quick-start where relevant, `CLAUDE.md`, `AGENTS.md`, and the
transcription SOP when the feature is implemented. They must explain the base
language vs mode distinction, explicit flags, lack of mixed `auto`, subtitle
bypass, approximate cue timing, glossary limits, expected model/download costs
and the fact that confidence flags do not establish bilingual accuracy.

Existing transcripts cannot gain this feature through `reexport`. They require
audio retranscription. Installation/migration must not automatically reset status,
delete a transcript, remove a ledger entry or reprocess a library. When a user
requests a redo, first preserve a backup of the existing transcript/provenance,
then follow the current explicit remove/re-add SOP with `--bilingual`, and verify
the result. A general non-destructive retranscription/version-history command
is outside v1. Mode is not a second uniqueness dimension for a video id.

Backing out of the feature is safe through using the established single-mode
commands for new jobs; do not claim an older binary can open the new DB schema.
Downgrading an existing library requires a database backup and an explicitly
supported downgrade procedure. Do not silently strip new columns or provenance.

### 12.15 BT15 — Completion criteria and research boundaries

The milestone is complete only when:

- [ ] Both anchors pass the frozen held-out BT12 gates with an identified checkpoint/profile.
- [ ] CLI/API/config/storage/decoding/export contracts pass the BT13 matrix.
- [ ] Full-video, CPU/GPU, queue-only add/later run and Ollama-absent checks are recorded.
- [ ] Model download/resource requirements and observed accuracy limits are published.
- [ ] Raw transcripts, modes and provenance survive errors/reexport/config changes.
- [ ] Existing single-language behavior, data paths, platform ids and deduplication remain covered.
- [ ] Required offline tests, lint, CI and built-wheel checks pass.
- [ ] User docs/SOP/conventions explain the new behavior and safe existing-video redo.
- [ ] If a web extension is included in that release, BT9 acceptance passes; otherwise the release is explicitly CLI-only.

The strongest unresolved risk is model capability on real Bangla/English switching,
especially an English turn under a Bangla anchor and the reverse. Infrastructure
completion does not resolve it. Other risks are prompt echo, Bangla quality loss,
token-heavy mixed clips, VAD boundary loss, CPU cost and ambiguous loanword spelling.
The mandatory corpus, gate, profile isolation, provenance and manual review address
these risks; they do not promise perfect recognition.

No new public model upload, paid API, data collection service or mandatory
fine-tuning is authorized by this specification. If checkpoint licensing/runtime
constraints or measured quality require a different architecture, document the
evidence and update this PRD before treating that architecture as v1 support.

### 12.16 Delivery dependencies and implementation map

| Work package | Needs | PRD coverage / deliverable |
|---|---|---|
| B0 Reference corpus | None | BT1/BT11: frozen reference policy, manifest and reviewed development/held-out split |
| B1 Bench-only prototype and experiment | B0 | BT3–BT5/BT11/BT12: reusable profile resolver, full benchmark artifacts, scorer and passing model decision; no production claim before evidence |
| B2 Schema/config/provenance | B1 quality gate | BT2/BT3/BT6: typed settings, migration, metadata-safe updates and durable result writer |
| B3 Production decoding and routing | B2 | BT4/BT5/BT7: model grouping/reuse, persisted audio-ASR policy, cleanup and failure recovery |
| B4 CLI and downstream consumers | B3 | BT2/BT8/BT10: new flags/filter/display, exports/reexport, comparison guard and summary/retrieval verification |
| B5 Release validation and docs | B4 | BT12–BT15: frozen final rerun, full-video/hardware matrix, tests/CI, documentation and release scope |
| B6 Web integration | B5 and existing R2 Add/Queue/Library/Video infrastructure | BT9/BT13: translated control, validation, display and unchanged web security |

The B1 prototype may introduce a small profile resolver and benchmark settings
before the B2 persistence work. Reuse those internals in production; benchmark
and library decoding must not diverge. Model/prompt changes after B1 require
revalidation against a valid held-out set before B5 can complete.

| Implementation surface | Required changes |
|---|---|
| `config.py`, `defaults.toml` | Bilingual settings, fixed-mode overrides, validation and effective profile inputs |
| `models.py` | Existing local/download boundary, deduplication and offline model identity/capability support |
| `transcribe.py` | Immutable profile, per-call decoding, prompt budget, token-aware splitting, diagnostics and pool isolation |
| `store.py` | Additive migration, fields/filtering, metadata-safe writes and atomic transcript/provenance commit |
| `pipeline.py` | Mode persistence, preflight, explicit profile/model grouping, audio-only mixed path and repairable exports |
| `cli.py`, `bench.py`, evaluation runner/scorer | Flags/validation, display/filter, artifact output, deterministic metrics and failed-candidate reporting |
| `export.py`, `summarize.py`, existing retrieval/compare paths | Exact Unicode/provenance propagation, summary language and explicit reference policy |
| Existing/new focused `tests/test_*.py` | BT13 contract tests with offline fixtures |
| Future `web/` templates/routes/i18n | BT9 extension when infrastructure exists |
| README/SOP/conventions and evaluation log | Measured user guidance, validation evidence and source-of-truth links |

Coordinate shared decoding/retry work with distribution T5e. Freeze and record
effective temperature/compression settings in comparisons; if T5e changes them,
recheck the mixed profile rather than transferring an old accuracy claim. This
milestone does not depend on publishing the Bangla model organization or on the
Windows installer merely to run the local benchmark, though any packaged release
must continue to satisfy the applicable distribution release checks.

Technical references used to ground the design:

- [faster-whisper 1.2.1 transcription source](https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/transcribe.py): explicit task/language, repeated LID, prompt and generation behavior. Verify again if the installed version changes.
- [Whisper turbo model card](https://huggingface.co/openai/whisper-large-v3-turbo): multilingual checkpoint and decoder speed/quality tradeoff.
- [Configured turbo CTranslate2 checkpoint](https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2) and [full large-v3 CTranslate2 checkpoint](https://huggingface.co/Systran/faster-whisper-large-v3): candidate runtime-compatible artifacts; neither establishes the required library-specific code-switch accuracy.

### 12.17 Corrections from building the evaluation tools

Added 2026-12-26 from writing the B0/B1 tools against faster-whisper 1.2.1 and
running them once on a real model. Where this differs from the text above, this wins.

1. **Try the models before building the corpus.** On one 20-second excerpt of
   Bangla with English nouns, `large-v3-turbo` with a `bn` anchor wrote badly garbled
   Bangla where the current Bangla model was readable, and with an `en` anchor it
   dropped most of the speech. One excerpt is not a verdict, but the corpus costs a
   listener many hours. First decode a few development clips with turbo and
   full `large-v3` and read them. If neither is close, go straight to models trained
   on code-switched speech (end of §12.12).
2. **The 224-token limit is real at run time.** faster-whisper passes
   `max_length = 448`, but on turbo CTranslate2 stopped at exactly 224 generated
   tokens. Reports record `max_generated_tokens`, so another version can be checked.
3. **`required_model_keys()`** includes the bilingual model only when the user picks
   one other than the default. Otherwise someone who routes English to another model
   would be stopped by a 1.6 GB download for a mode they don't use.
4. **A pinned default model** is rejected when mixed mode is used, not when the
   config loads, so existing configs that pin turbo to one language still work.
5. **Prompt length:** faster-whisper silently cuts a prompt to its last 223 tokens.
   bytx rejects it earlier, when prompt and control tokens leave under 224 for text.
6. **The capability check** catches English-only checkpoints. It can't catch a
   multilingual checkpoint fine-tuned to one language; only `language` in the
   config excludes that.
7. **Retry counts are a lower bound:** faster-whisper doesn't report windows it drops
   as silent.
8. **The manifest's `reference_sha256`** covers the spans file; the plain reference
   text must match the spans.
9. **Digits** (`২৫` against `25`) count as different unless the reference policy lists
   them as variants. The maintainer decides this when approving the policy.
