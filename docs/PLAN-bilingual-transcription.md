# Plan: Bangla/English speech in its original scripts

Date: 2026-11-03. Updated 2026-12-26. Status: the B0 and B1 *tools* are built on the
`bilingual-bench` branch: decode profile, `bench --bilingual`, scorer,
`scripts/evaluate_bilingual.py` and a draft reference policy. They are not in `0.2.0`.
No reference corpus exists, no model has been chosen, and B2–B6 have not started.

**Next step:** before anyone writes references, decode a few development clips with
`large-v3-turbo` and full `large-v3` and read them. Turbo garbled the Bangla in the one
20-second excerpt tried so far ([PRD §12.17](PRD-distribution.md#1217-corrections-from-building-the-evaluation-tools)).
Then the maintainer approves the reference policy, and a bilingual listener prepares the corpus.

Authoritative requirements: [distribution PRD §12](PRD-distribution.md#12-banglaenglish-code-switched-transcription),
BT1–BT15. This plan supplies the B0–B6 work breakdown. The PRD's detailed contracts,
per-anchor quality gates and failure-recovery requirements take precedence if this
earlier outline differs; benchmark settings remain unvalidated until measured.

## Outcome

Transcribe code-switched speech: English words and passages stay in Latin script,
and Bangla words and passages stay in Bangla script, including switches inside a
single sentence. For example:

```text
আজকে আমরা permanent residency নিয়ে কথা বলব।
You need proof of funds. এরপর documents submit করবেন।
```

This is recognition of the spoken words, without translating the conversation or
rewriting all of it into one script. A sentence can legitimately contain both scripts.

Assumption: “spoken at the same time” means languages mixed in one conversation,
including within a sentence. Recovering two people speaking over each other is a
different problem; source separation and speaker diarization are outside this version.

## What causes the current output

The current implementation makes a deliberate language choice for each video:

| Location | Current behavior | Implication |
|---|---|---|
| `defaults.toml` | `bn` routes to `tugstugi-medium-bn`; `en` to `large-v3-turbo` | Bangla videos use the Bangla fine-tune throughout |
| `Transcriber._resolve_language()` | Resolves one language for the entire call | There is no mixed-speech decoding policy |
| `Transcriber._decode_clip()` | Supplies that same language to every clip | Switching language mid-sentence does not change the policy |
| `langdetect.classify()` | Counts Bangla function words across sampled text | `--lang auto` selects one whole-video language; it cannot preserve code-switches |
| `pipeline.transcribe_one()` | Prefers uploader subtitles matching the selected language | An English translation track could discard the original Bangla |
| `quality.assess()` | Checks rate, gaps and model confidence | Coherent-looking transliteration can pass every check |

The 2026-11-03 distribution log records the exact symptom for
`fb_1643578627429139`: correctly classified as Bangla, English stretches rendered
in Bangla script, no quality flags. Use this as a candidate evaluation source.

The language argument influences decoding; it does not by itself forbid a
multilingual model from emitting another script. Whether the general multilingual
model produces the required mixture accurately is an experiment, not an established result.

## Recommended approach and boundaries

Add an explicit, opt-in Bangla/English transcription mode, retaining the existing
single-language paths. First evaluate the multilingual `large-v3-turbo` model already
configured in bytx. Compare full `large-v3` if turbo's Bangla/code-switch accuracy
misses the quality gate. Integrate the simplest model/profile that passes.

Decode each speech clip with one multilingual model capable of emitting both
scripts. Do not classify every clip as exclusively Bangla or English: that cannot
represent a switch inside the clip, and short words provide weak language evidence.

Preserve these repository decisions:

- A person explicitly chooses the base language and mixed-speech mode; record both.
- Do not use Whisper language ID or YouTube language metadata to route speech.
- Keep the custom VAD clipping, token-limit recovery and clip-level timestamps.
- Load one ASR model at a time; unload it before Ollama stages.
- Keep ASR output as the source transcript and glossary replacements in the cleaned copy.
- Keep CPU support, offline runtime after setup, and Ollama as optional.

Do not enable faster-whisper's `multilingual=True`: in the checked 1.2.1 source,
this enables language detection for each model window. It does not mean that a
window gets two language labels. Likewise, `language=None` initiates automatic
language detection. Both conflict with the current explicit-language policy.
See the [versioned faster-whisper implementation](https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/transcribe.py).

Do not implement general Bangla-to-English transliteration of existing text:
different spoken words can collapse to the same phonetic spelling. The feature
must hear the audio again. A glossary remains useful for known names and acronyms,
but cannot reconstruct an arbitrary English passage. An LLM rewriting the raw
transcript would introduce unverified wording and make Ollama mandatory.

## Proposed user interface

These commands describe the proposed interface; they do not work yet:

```powershell
# Bangla-led conversation containing English words or passages
bytx add "<url>" --lang bn --bilingual --run

# English-led conversation containing Bangla
bytx add "<url>" --lang en --bilingual
bytx run

# Compare a candidate using the same profile without replacing a library transcript
bytx bench "<url>" --models large-v3-turbo --lang bn --bilingual --clip 01:00-03:00 --ref reference.txt
```

`--lang` continues to specify the base language. `--bilingual` explicitly selects
the supported pair, Bangla and English, and allows both scripts in the output.
The base language supplies the decoder's language token and the automatic summary
language; it is not a claim that every word is in that language.

- Require explicit `--lang bn` or `--lang en` when `--bilingual` is present.
- Reject `--lang auto --bilingual`, and reject `--bilingual` with no `--lang`,
  before queueing anything. This avoids silently guessing the decoding anchor.
- Persist the mode when adding, so a later `bytx run` uses it without another flag.
- Existing `bn`, `en`, and `auto` commands retain their behavior.
- `list` and `show` display the mode; add a `list --bilingual` filter.
- `reexport` regenerates files from stored text; it cannot fix old transliteration.

Do not add `mixed`, `bn-en` or `mul` to `langs.SUPPORTED`: they are not individual
languages. Keep actual language codes and the transcription mode separate.

## Evaluation before product implementation

### Corpus and reference policy

Prepare at least 40 clips totaling at least 20 minutes, from at least four videos
and four speakers. Include the affected Facebook video and at least one YouTube
source. Include short English insertions, longer English turns, rapid switches,
Bangla after an English introduction, English after a Bangla introduction,
acronyms, names, numbers, quiet speech and fast speech. Include clips with a switch
inside a VAD clip, not just at pauses, and monolingual controls.

Use a development split for model/prompt choices and a held-out split with no
shared source video. Each split must contain both anchors; held-out must contain
at least two videos, 100 English and 300 Bangla reference words, and 30 switches.
Freeze membership before tuning and never use held-out references as decoder hints.

A bilingual listener writes and checks the reference against the audio. Annotate
reference language spans for scoring, including switch locations; the application
does not need to generate word-level language labels. Establish spelling policy:

- Clear English phrases and technical terms use Latin script: `proof of funds`, `IRCC`.
- Bangla grammar uses Bangla script. Permit forms such as `application-টা` when spoken.
- Document accepted spellings for borrowed words, names and acronyms before scoring.
  Conventional Bangla loanwords are not automatically errors.
- Mark inaudible and overlapping speech explicitly; do not invent a reference.

Keep exact source ids, time ranges, audio checksums, reference revision and split
membership in a manifest. Personal audio/references stay outside the source repo
unless deliberately licensed for redistribution. Small synthetic text fixtures
can live in `tests/`. A manual evaluation is separate from the offline test suite.

### Controlled experiment

1. Capture the corresponding current single-mode baseline for each anchor on
   identical audio; also save the Bangla fine-tune for Bangla CER comparison.
2. Test the existing turbo model with explicit `bn` and `en` anchors, no LID,
   `task="transcribe"`, and no prompt. Evaluate anchor results separately; do not
   select whichever looks best per test clip.
3. Compare a short, mixed-script example prompt with no prompt. Whisper's
   `initial_prompt` supplies text context; it is not a chat instruction that
   guarantees compliance. Reject variants that echo the example or invent words.
4. Compare 8 s and 12 s maximum clips, then beam sizes 1 and 5 only if needed.
   Change one setting at a time. Keep other decoding/retry settings fixed and recorded.
5. If needed, compare `Systran/faster-whisper-large-v3`, downloaded explicitly
   through `models.py`. Do not make it a mandatory download merely to evaluate it.
6. Lock a profile using the development split; evaluate it on held-out audio
   without using that split for further tuning. A changed profile needs fresh validation.

The [turbo model card](https://huggingface.co/openai/whisper-large-v3-turbo)
describes its smaller decoder and speed/quality tradeoff. The
[currently configured CT2 model](https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2)
and [full large-v3 CT2 model](https://huggingface.co/Systran/faster-whisper-large-v3)
can use the existing runtime. None of these sources establishes accuracy for this
library's Bangla/English speech; that must come from the evaluation above.

### Initial release gate

These are release gates from PRD BT12, not measurements or accuracy promises.
The PRD defines the scorer, the full held-out matrix and per-anchor checks;
this summary is not a replacement for those requirements.

| Check | Initial target on held-out audio |
|---|---|
| English retention | At least 90% pooled and in each anchor group, with English words correctly recognized in Latin script |
| Bangla preservation | Bangla CER no more than 2 percentage points worse than the Bangla-fine-tune baseline, assessed for each anchor group |
| Mixed transcript quality | At least 20% relative WER reduction against the corresponding single-mode baseline for each anchor group |
| Switches | Human audit finds no systematic translation, script conversion or dropped turns at switches |
| Hallucination | No copied prompt text or fabricated whole sentences in the evaluated clips |
| Coverage/timing | No new missing speech spans or duplicated phrases at clip boundaries; valid ordered cue times |
| Cost | Report cold load time, warm RTF, peak RAM/VRAM, retry counts and unresolved truncations on CPU and GPU |

Normalize Unicode to NFC and document punctuation/case handling. Do not transliterate
either script during scoring: doing so hides the defect this feature must fix.
Use reference-span alignment to attribute Bangla CER and English retention, with
manual checks of boundary alignments. Do not score only Latin output tokens:
omitted and Bangla-transliterated English words must count as misses.

Report per-video and per-condition results as well as aggregates, raw counts and
failure examples. A high Latin-character share is not evidence of accurate English.
Existing confidence and gap flags remain useful but cannot certify script fidelity.

If neither anchor passes for a supported conversation type, do not ship that type
as supported. Record the limitation or move to the fallback research below. Do not
relax targets after inspecting held-out results without a new evaluation set.

## Technical design after the evaluation passes

### Configuration and immutable decode profile

Proposed packaged defaults, with the prompt chosen only after the experiment:

```toml
[asr.bilingual]
model = "large-v3-turbo"
max_clip_seconds = 12
initial_prompt = ""
```

These settings do not enable the mode globally. A recorded video mode selects them.
Validate that the model exists and has an empty `AsrModelConfig.language` (an
unpinned multilingual configuration). Also verify the loaded checkpoint supports
multilingual decoding; a misconfigured English-only checkpoint must fail clearly.

Resolve an immutable decode profile per video: model key, base language, mode,
effective clip limit and prompt. Pass it through sampling/transcription internals
as appropriate instead of mutating shared `AsrConfig` or a cached `Transcriber`.
The pool may reuse turbo for an English-only video and a bilingual video, so its
cached model key alone must never determine prompt or clipping behavior.

For the mixed profile:

- Pass explicit `language=video.language`, `task="transcribe"`, `multilingual=False`.
- Keep `condition_on_previous_text=False`, `repetition_penalty=1.0`, and
  `no_repeat_ngram_size=0` as specified in BT3/BT4.
- Apply the mixed profile's clip limit even when the model entry says 15 seconds
  for English. Preserve real offsets and recursive token-limit splitting.
- Do not automatically inherit the English glossary prompt merely because the
  base language is `en`. Start with the tested mixed prompt only; evaluate any
  glossary priming separately. Cleaned-copy replacements continue to work.
- Keep existing repetition cleanup. Inspect generated token counts before cleanup
  when deciding whether a clip was truncated; cleanup can hide a token-cap hit.
  Check the actual installed decoder limit rather than assuming the existing
  224-token heuristic is the runtime's generation maximum.

Reuse `models.local_path/download/missing`; no direct model downloads in transcription.
Include the bilingual model in `required_model_keys()`, deduplicated with existing
routes. Turbo currently adds no distinct model. If full large-v3 wins, enable it
by an explicit configuration override and display its download size before setup.
Do not silently add a large mandatory download for existing users.

### Storage and provenance

Add an additive migration (next schema version; currently v4):

| Field | Values / meaning |
|---|---|
| `videos.transcription_mode` | `single` by default for all existing rows; `bn-en` when explicitly requested |
| `videos.asr_settings_json` | Nullable snapshot of the effective profile and runtime/model provenance |
| `videos.language` | Remains `bn` or `en`, or NULL for existing undecided `auto` queues |
| `videos.asr_model` | Actual model key used, as today |

Record profile version, model source and resolved revision when available, bytx and
faster-whisper versions, task, language anchor, prompt, clip limit, beam/retry
settings, device and compute type. Old rows have unknown provenance; never fill
them using today's settings or imply they were decoded in mixed mode.

Round-trip these fields in `Video`, upserts, metadata refresh, exports and reexport.
Metadata fetches must not reset a queued video's mode to the default. Keep
`TranscribeResult.language` as the explicit anchor and add mode/provenance rather
than pretending that one language describes every output word.

No per-segment language columns are required for v1. One clip can contain both
scripts, and script is not reliable evidence of spoken-word language. Preserve the
current segment schema and approximate clip timestamps; word alignment is separate work.

### Pipeline, subtitles and downstream behavior

- `add_targets` stores mode and base language together. Group stage-1 work by
  resolved model key/profile as needed to avoid repeated model loads.
- Single-language videos keep their subtitle preference. Bilingual mode always
  uses audio ASR in v1: an uploader's `bn`/`en` tag cannot prove that a track
  preserves both languages. This choice is persisted and does not depend on
  `add --force-asr`, which currently only applies to the immediate run.
- Keep missing-model preflight, model unloading, status ladder, retry behavior
  and Ollama-optional stopping semantics. A mixed-mode model failure must never
  silently fall back to a Bangla-only transcript.
- Write mixed-script text unchanged into txt, SRT, VTT, JSON and both export
  locations. Include mode/provenance in JSON, metadata and the library display.
  `reexport` uses stored provenance even if the user's config has changed.
- FTS and embedding chunks already accept Unicode text; verify both scripts in
  the same segment can be found. Q&A continues answering in the question's language.
- Summaries with `summarize.language="auto"` use the explicit base language;
  forced `bn`/`en` settings keep working. Preserve names/acronyms when summarizing.
  The transcript's mixed scripts do not mandate a bilingual summary.
- `compare` must not silently treat a translated caption track as ground truth
  for a bilingual transcript. Require an explicit mixed-script reference for
  this mode in v1; existing single-language caption comparison remains available.
- When the R2 UI is built, add a translated Bangla/English mixed-speech control,
  require an explicit base-language choice, and show the recorded mode. The HTML
  base `lang` can use that language; never put the mode value `bn-en` in `lang`.

## Build sequence

Each item should be a reviewable change. Check boxes describe future work.

| Task | Needs | Deliverable and completion check |
|---|---|---|
| B0: Reference corpus (tools done, corpus not started) | None | Manifest, spelling policy and checked development/held-out references; use a scratch data folder |
| B1: Bench support (done) and model experiment (not started) | B0 | `bench --bilingual` profile path, saved hypotheses/metrics and measured model/anchor decision; release gate passes |
| B2: Persist mode and provenance | B1 passing the quality gate | Typed config, additive migration, store round-trip and stable effective-profile representation |
| B3: Mixed decoding and routing | B2 | Reuse the B1 profile resolver in production, pool reuse, VAD/token recovery and ASR-only subtitle policy; no LID calls |
| B4: CLI and downstream integration | B3 | Persistent add flag, list/show/filter, exports, reexport, compare guard, search and summary behavior |
| B5: End-to-end verification and documentation | B4 | Real held-out and full-video checks, offline suite/lint, README/SOP/conventions updated with measured limits |
| B6: R2 web control | B5 plus distribution U1–U5 | Optional UI integration when that UI exists; not a dependency for the CLI feature |

B1 should use a small reusable profile resolver so production and bench do not
develop different decoding semantics. Initially keep this path accessible only
through bench; B3/B4 expose it to the library after quality has been demonstrated.

Suggested file ownership:

| Files | Planned work |
|---|---|
| `src/bytx/config.py`, `defaults.toml` | Bilingual profile, validation, deduplicated required models |
| `src/bytx/transcribe.py` | Per-call profile, model selection/reuse, clipping, explicit decoding and provenance |
| `src/bytx/bench.py`, `cli.py` | Benchmark artifacts/metrics, mode flags, validation and display |
| `src/bytx/store.py` | Migration, persistent mode/provenance and filtering |
| `src/bytx/pipeline.py` | Queue persistence, profile routing, subtitle policy and resumability |
| `src/bytx/export.py`, `summarize.py` | Metadata propagation and explicit summary policy |
| `tests/test_*.py` | Offline behavior, migration, decoding contract and downstream integration tests |
| `README.md`, `CLAUDE.md`, `AGENTS.md`, transcription SOP | Explain mixed mode and replace the assumption that all speech in one video uses one language |

Keep this feature plan separate from the distribution tracker. That tracker
currently prioritizes T5e (Bangla temperature retries); this proposal neither marks
it complete nor silently changes release scope. Before implementation, branch
the feature from the intended development base and leave unrelated local edits intact.
When sharing decoding code with T5e, record retry settings in comparisons and
recheck the chosen profile if those settings change. Append actual measurements
and decisions to `LOG-distribution.md` or a linked dedicated evaluation log.

## Verification

Offline regression tests must cover:

- CLI rejects ambiguous bilingual choices; queue mode survives a separate process/run.
- Old databases migrate without changing transcripts, language, status or ledger entries.
- Metadata upserts retain mode; provenance survives round trips and reexport.
- A mocked mixed-script result passes unchanged through storage and every export.
- Decoder receives the explicit anchor, transcribe task and disabled multilingual LID;
  neither Whisper LID nor metadata-based selection is invoked.
- Bilingual and ordinary English videos reuse a model without leaking prompts/clip limits.
- Mixed clips preserve offsets, splitting, ordering and truncation warnings.
- Bilingual mode bypasses one-language subtitles; single-language behavior is preserved.
- Models missing leave queues intact; Ollama absent leaves transcripts usable.
- Retry/resume and model cleanup still work after an exception or interruption.
- English/Bangla queries find terms in the same mixed segment; summary and compare
  policies select the intended language/reference.

Mock faster-whisper, downloads, yt-dlp and Ollama. Run `uv run pytest` and
`uv run ruff check .` for implementation changes. Passing mocks establishes the
software contract, not speech recognition accuracy.

Run the manual evaluation and full-video validation in a separate `BYTX_HOME`;
do not overwrite the maintainer's existing transcripts or modify the ledger.
Listen at switch points, compare beginning/middle/end passages, inspect long
English turns, and check every generated format. Test CPU and NVIDIA GPU paths,
plus a run with Ollama absent. Publish measured speed and quality limits.

Existing videos require explicit audio retranscription to benefit. For a requested
redo, back up the old transcript first, then use the established remove/re-add SOP
with the new flag. Installing the feature must never automatically delete or
retranscribe a library. A general non-destructive reprocess command is separate work.

## If general multilingual decoding fails the gate

First try the full multilingual model and tested prompt/context settings. If that
still fails, keep the feature experimental and evaluate a model explicitly trained
on Bangla/English code-switched speech, or fine-tune with correctly mixed-script
references. Recheck license, CPU/GPU cost and distribution format before choosing it.

A two-pass system is a later research option: retain both hypotheses, align them
to the same audio and evaluate an audio-grounded selector with an abstain/review
path. Do not choose between outputs using only average log-probability from
different models, replace whole clips on a short-utterance LID guess, or splice
English tokens into Bangla text without alignment. These shortcuts can delete the
very switches this feature is intended to preserve.

The first implementation deliverable is B0/B1: evidence that the selected local
decoder preserves both scripts on this library's speech. Schema and CLI wiring
follow that result.
