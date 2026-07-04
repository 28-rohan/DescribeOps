# DescribeOps — Build Plan & Tech Stack

Automated audio description + captioning pipeline for video. Takes any video in, produces: word-timestamped captions, an audio description (AD) track placed only in speech gaps, a muxed playable output, and an eval report against professional human AD tracks.

Core thesis: **LLMs decide what to say; deterministic code decides where it fits.** The constraint solver and eval harness are the differentiators — protect them at all costs.

---

## 1. Tech Stack (final decisions, not options)

| Layer | Choice | Why |
|---|---|---|
| Language / runtime | Python 3.11, `uv` for deps | Fast installs, lockfile, Claude Code handles it well |
| Media processing | `ffmpeg` (CLI via subprocess) + `ffmpeg-python` | Extraction, keyframes, muxing AD track. Everything media touches ffmpeg |
| Shot detection | `PySceneDetect` (ContentDetector) | Reliable, no GPU, gives shot boundaries for the VLM layer |
| ASR (word timestamps) | `WhisperX` (large-v3 on GPU / medium on CPU) | Word-level alignment out of the box — you need word precision, not segment precision, for gap mapping |
| VAD | `Silero VAD` (also bundled in WhisperX) | Fast, accurate, 10ms resolution. Run it independently of ASR — ASR misses non-speech vocalizations |
| Audio classification | `AST` (MIT/ast-finetuned-audioset) via HF `transformers` | Classifies each candidate gap: silence vs. footsteps/phone/music sting. Flags "occupied" gaps |
| VLM (scene understanding) | **Qwen2.5-VL-7B-Instruct** (4-bit), local, free — on Colab free-tier T4 or your own GPU | Zero cost, fits in 15GB VRAM. Requires firmer JSON-schema prompting than a frontier model — that's a legitimate writeup section (structured decoding / repair loop), not a downside |
| LLM agents (draft / continuity / compress / critic) | Same Qwen2.5-VL model, text-only prompts | One model, no extra deploy complexity, still free |
| **Optional comparison arm** | Claude API (Sonnet for drafting/vision, Haiku for compression) run on the golden eval set only | A few dollars via free trial credits. This becomes your headline cost/quality table: "10x cheaper on open weights, X% quality delta, here's the eval proving it" — stronger for a resume project than defaulting to a paid API |
| TTS | `Kokoro-82M` (local, fast) | Open, near-instant, and critically: you can measure spoken duration cheaply, which the solver needs in its inner loop |
| Duration estimation | Kokoro synthesis of candidate text → measure length | Don't estimate from char counts — synthesize and measure. It's cheap enough |
| Constraint solver | Pure Python (greedy + local repair; upgrade to `ortools` CP-SAT only if needed) | Deterministic, testable, no ML. This is the interview centerpiece |
| RAG (ACB style guide) | `chromadb` + `sentence-transformers` (bge-small-en-v1.5) | Critic agent retrieves and cites specific AD rules |
| Orchestration | Plain Python pipeline stages + a thin state object. **No LangChain.** | Each stage: pure function, JSON in/JSON out, cached to disk. Debuggable, resumable, CI-friendly |
| Eval | `jiwer` (WER), sentence-transformers (semantic sim), custom timing checks, LLM-as-judge (Claude) | Timing violations are computed, not judged — objective metrics lead |
| Tracing / cost | `Langfuse` (self-hosted, free) or a simple SQLite logger of every LLM call (tokens, cost, latency, stage) | Start with SQLite logger week 1; add Langfuse if time allows |
| Review UI | FastAPI + Next.js 14 (you know this stack) | Accept/edit/reject each description; edits logged as preference pairs |
| CI | GitHub Actions: lint (`ruff`), unit tests, and a 60-second regression clip through the full pipeline | The regression clip in CI is a strong LLMOps signal |
| Storage | Local filesystem, one directory per video, JSON artifacts per stage | No DB until the review UI needs one (SQLite) |

Hardware assumption: your laptop / free Colab for Whisper large; everything else runs CPU or API.

---

## 2. Pipeline Architecture

Each stage reads the previous stage's JSON, writes its own, and is independently re-runnable (`--from-stage N`).

```
video.mp4
  └─ S1 ingest        → media.json        (ffprobe metadata, extracted audio.wav, frames/)
  └─ S2 shots         → shots.json        (shot boundaries, keyframe paths)
  └─ S3 asr           → transcript.json   (words with start/end, captions.srt)
  └─ S4 vad           → speech_map.json   (speech regions, 10ms resolution)
  └─ S5 gaps          → gaps.json         (candidate windows = ¬speech, tagged by audio class)
  └─ S6 scenes        → scenes.json       (per-shot VLM descriptions + entities)
  └─ S7 continuity    → entities.json     (character/object registry across shots, resolved names)
  └─ S8 drafts        → drafts.json       (candidate descriptions w/ priority + anchor time)
  └─ S9 solve         → schedule.json     (placed, compressed, merged, or dropped descriptions)
  └─ S10 tts          → ad_audio/         (rendered clips, verified durations)
  └─ S11 mux          → output.mp4        (original + AD track + captions)
  └─ S12 eval         → report.json/md    (vs. golden human AD track)
```

### The gap map (S4–S5)
- Silero VAD over the full audio → speech intervals.
- Complement = candidate gaps. Filter: min 1.2s usable (after 150ms padding each side).
- Run AST audio classifier on each gap; label `clear`, `occupied` (meaningful sound design — footsteps, phone, sting), or `music` (usable but lower preference).
- Output: list of `{start, end, usable_duration, class, preference_weight}`.

### Scene understanding + continuity (S6–S7)
- Per shot: 1–3 keyframes → Claude vision → structured JSON: `{setting, entities: [{desc, attributes}], actions, on_screen_text, plot_salience: 1-5}`.
- Continuity agent maintains a running entity registry. Each new shot's entities are matched against the registry (Claude call with registry as context + embedding similarity on descriptions as a pre-filter). Output: stable IDs so drafts say "Maria returns," not "a woman appears."
- **This is a known failure mode of naive per-scene VLM pipelines — dedicate a writeup section to it.**

### Drafting (S8)
Each draft description = `{text, anchor_time (must be heard by), priority (1-5, from plot_salience + event type), min_duration (measured via Kokoro), valid_window (earliest..latest placement)}`.
Event types that raise priority: scene change, character entrance/exit, plot-critical action, on-screen text.

### Constraint solver (S9) — the centerpiece
Placement rules (from ACB guidelines):
1. Never overlap speech. Hard constraint.
2. Prefer `clear` gaps over `music`; never use `occupied` gaps.
3. Description must complete before its anchor_time (describe before it matters).
4. Fit: spoken duration ≤ usable gap duration.

Algorithm (v1, keep it explainable):
1. Sort drafts by priority desc, then anchor_time.
2. Greedy assignment to the best-fitting valid gap.
3. On failure, repair moves in order: **compress** (send to compression agent with a hard word/duration budget → re-measure via TTS) → **merge** with an adjacent draft in the same gap → **relocate** earlier within valid_window → **drop** (log why).
4. Emit a solver trace: every decision and repair, human-readable. This trace is demo gold.

Unit-test the solver against synthetic gap maps — no LLM, no audio, pure logic tests. This is where CI has real teeth.

### Critic agent + RAG
- Index the ACB Audio Description Project style guidelines in chromadb.
- Critic reviews each placed description, retrieves relevant rules, returns `{pass | revise, cited_rule, reason}`. One revision loop max.

### Eval harness (S12)
Golden set: Blender shorts (Sintel, Big Buck Bunny, Tears of Steel) — professional human AD tracks exist. Plus hand-label ~200 plot-critical events across the films.
- **Timing violations** (overlap with speech): computed, must be 0. Hard metric.
- **Gap-fit rate**: % of descriptions that fit without compression/drop.
- **Event coverage**: of hand-labeled events, % described before their anchor. 
- **Semantic similarity**: your descriptions vs. human ones aligned by time window (bge embeddings, cosine).
- **Caption WER** vs. reference subtitles (jiwer).
- **LLM-as-judge** (Claude, rubric from ACB guidelines) with a small human-agreement study (you + 1-2 friends rate 50 samples, report agreement %).
- **Cost**: $/video-minute broken down by stage, vs. the $15–75/min human benchmark.

---

## 3. Repo Structure

```
describeops/
├── CLAUDE.md                  # Claude Code instructions (see §5)
├── pyproject.toml             # uv-managed
├── describeops/
│   ├── stages/                # s01_ingest.py ... s12_eval.py (pure functions)
│   ├── solver/                # constraint solver + repair moves (no LLM imports here)
│   ├── agents/                # scene, continuity, compression, critic (Claude API)
│   ├── audio/                 # vad, asr, classify, tts wrappers
│   ├── llm/                   # client, cost logger, tracing
│   └── cli.py                 # describeops run video.mp4 --from-stage 5
├── tests/
│   ├── test_solver.py         # synthetic gap maps, the real test suite
│   └── fixtures/clip_60s.mp4  # CI regression clip
├── eval/
│   ├── golden/                # human AD tracks + hand-labeled events
│   └── run_eval.py
├── review-ui/                 # FastAPI + Next.js (weeks 10-12)
└── docs/writeup.md
```

---

## 4. 12-Week Plan (Claude Code sessions mapped)

**Weeks 1–3: audio spine, end to end on Sintel**
- W1: repo scaffold, CLAUDE.md, ingest + shot detection + WhisperX captions. Deliverable: `captions.srt` for Sintel.
- W2: Silero VAD independent of ASR, gap extraction, AST gap classification. Deliverable: `gaps.json` + a plotted timeline (matplotlib PNG of speech vs. gaps — great for the writeup).
- W3: Kokoro TTS wrapper + duration measurement, cost/trace SQLite logger, CI with the 60s regression clip.

**Weeks 4–6: vision + continuity**
- W4: keyframe extraction per shot, Claude vision structured scene JSON.
- W5–6: entity registry + continuity resolution. Build a tiny eval here: 20 hand-labeled "same entity across shots" pairs, measure resolution accuracy.

**Weeks 7–9: the solver (core)**
- W7: draft generation with priorities + measured durations. Solver v1 (greedy, no repairs) + solver unit tests.
- W8: repair moves (compress → merge → relocate → drop), compression agent with hard budgets, solver trace output.
- W9: TTS render + ffmpeg mux → **playable video with AD track**. This is the demo milestone.

**Weeks 10–12: evals + polish**
- W10: full eval harness against Sintel/BBB human tracks, hand-label events (do this on a weekend, it's tedious).
- W11: review UI (accept/edit/reject, edits → preference JSONL), LLM-judge + mini human-agreement study.
- W12: cost analysis, README with the demo GIF/clip, docs/writeup.md, cut a demo video: 60s human AD vs. your AD side by side + eval table.

**Cut order if behind:** translation (already out of v1) → review UI → LLM-judge. Never cut: solver, timing evals, muxed demo.

---

## 5. Working with Claude Code

Put this in `CLAUDE.md` at repo root (Claude Code reads it every session):

```markdown
# DescribeOps — instructions for Claude Code

## Architecture rules
- Stages are pure functions: JSON in → JSON out, cached under runs/<video_id>/.
  Every stage re-runnable via `describeops run --from-stage N`.
- solver/ must never import from agents/ or llm/. It is deterministic and
  fully unit-tested. LLMs decide WHAT to say; the solver decides WHERE it fits.
- All LLM calls go through llm/client.py which logs tokens, cost, latency,
  and stage name to SQLite. No raw anthropic SDK calls elsewhere.
- All timestamps are float seconds from video start. No ms ints, no strings.

## Workflow
- Before implementing a stage, write its input/output JSON schema in the
  module docstring and get the schema right first.
- Run `pytest tests/ -x` before declaring anything done.
- ffmpeg via subprocess with explicit args; print the command on failure.

## Style
- Python 3.11, ruff, type hints on public functions. No LangChain.
```

Session workflow that works:
1. **One stage per session.** Open with: "Implement S5 gap extraction per DESCRIBEOPS_PLAN.md §2. Schema first, then implementation, then a test with the fixture clip."
2. **Use plan mode** (`shift+tab`) for anything touching the solver — review the plan before it writes code.
3. **Commit per stage.** Ask Claude Code to run the pipeline on the fixture clip and paste the stage output before committing.
4. Keep this file (`DESCRIBEOPS_PLAN.md`) in the repo root — reference it by section number in prompts instead of re-explaining.
5. For the solver: ask for the unit tests *first* (synthetic gap maps covering: no valid gap, gap too short, competing drafts, occupied gaps), then the implementation.

---

## 6. Week-1 checklist (start today)

1. `mkdir describeops && cd describeops && git init && uv init`
2. Drop in `CLAUDE.md` + this plan.
3. Download Sintel + its official audio-described version (Internet Archive / Blender open movie pages) into `eval/golden/`.
4. First Claude Code session: scaffold repo structure (§3), implement S1 ingest (ffprobe metadata + audio extraction + keyframe dump).
5. Second session: PySceneDetect shots + WhisperX captions.
6. Verify: `describeops run sintel.mp4 --to-stage 3` produces a valid `.srt` you can load in VLC.
