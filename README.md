# DescribeOps

DescribeOps generates spoken descriptions of visual events and places them in pauses between lines of dialogue. The CLI can export an MP4 with the original program audio, an alternate audio description mix and captions when available.

**Status** — Experimental, single-machine pipeline. Listen to the result before distribution. Use the studio to export reviewed narration. The CLI renders the original machine schedule.

## Quick start

Run commands from the repository root. Install [uv](https://docs.astral.sh/uv/), Python 3.12 and FFmpeg with both `ffmpeg` and `ffprobe` on PATH. The supplied lockfile targets a CUDA 12.9 PyTorch build. Allow space for the ML packages and model caches.

```sh
uv sync --locked
ffmpeg -version
ffprobe -version
uv run describeops run eval/golden/sintel_clip.mp4 --to-stage 5 --asr-model tiny
```

This CPU smoke test processes the included one-minute clip, detects shots, transcribes speech and writes a list of candidate gaps. Initial runs download model weights. No API key or Kokoro files are required through S5.

### Produce a described video

By default, local inference uses 4-bit Qwen2.5-VL-7B on NVIDIA GPU 0. Memory use depends on image size and context. Close other GPU workloads if memory is tight. The input needs a video stream and an audio track. For the best compatibility use H.264/AAC MP4.

```sh
uv run python -m describeops.models
uv run describeops run path/to/video.mp4
```

The setup command downloads the Kokoro model and voices to `.cache/kokoro` and verifies their SHA-256 checksums. Preflight checks the requested stages before creating a run. Models such as Qwen, Whisper and the embedding model are fetched by their libraries on first use.

### RTX 3050 with 6 GB VRAM

Run `uv run python -m describeops.models --compact` to also download the pinned Qwen2.5-VL-3B weights (about 7.5 GB on disk). Add `DESCRIBEOPS_LOCAL_MODEL=.cache/qwen3b` to the repository's `.env` and start a new run from the repository root. The CLI and Studio pipeline subprocess use the same setting. Remove the setting to restore 7B.

S2 keeps the midpoint and samples three frames per shot, five for shots of at least ten seconds and one for very short shots. Resume old projects from S2 to regenerate these samples. S6 measures visual change between samples after compensating for camera motion. It asks for a visible detail on nearly static shots and a change in pose or movement on dynamic shots. The model sees the current shot and nearby speech. S7 matches the resulting labels against previous people after scene analysis, to avoid suggesting absent characters.

A final fragment shorter than 250 ms joins the preceding narration window. Inspect `motion.intervals` and `review_reason` in `scenes.json`. A speculative phrase can trigger one fresh visual check. If that check is inconclusive, the candidate stays in the scene record for review and is excluded from automatic narration. For a single returning subject whose hair color labels disagree, S7 can compare the last and first sampled frames across the cut. This is appearance-based continuity and can confuse similar-looking people. Check identity, motion and timing in Studio, especially when the scheduler has to move a line. Inspect `scenes.json`, `entities.json` and `timings.json` for details. Timings cover the latest CLI invocation.

### Compare generation runs

Run the same clips in the same order in a fresh process on each revision.

```sh
uv run python -m eval.benchmark first.mp4 second.mp4 third.mp4
```

Each run under `runs/benchmarks` gets a `benchmark.json` with elapsed seconds, peak PyTorch allocation, model calls, scene failures, placements and export status. Compare matching project IDs. The first clip includes model loading and later clips reuse loaded models. A completed run can contain no narration. Check the placed lines against visible events and record unsupported claims separately from missed events.

Local multi-frame inference asks for a plain caption separately from character and setting metadata. This costs an additional visual pass but lets a caption survive malformed metadata. A fresh prompt can recover malformed scene JSON. Names and details from previous shots are excluded from the initial caption request.

### Cloud inference

To use Gemini instead, set `GEMINI_API_KEY` in your environment or local `.env` and run the following command. For Claude use `ANTHROPIC_API_KEY` and replace all four `gemini` values with `claude`. Cloud backends send frames or text, potentially including nearby dialogue, to the selected provider and may incur charges.

```sh
uv run describeops run path/to/video.mp4 --scenes-backend gemini --continuity-backend gemini --drafts-backend gemini --compression-backend gemini
```

Open `runs/<UUID>/output.mp4` in a player that supports alternate tracks and select **Audio Description**. Check `mux.json` for `has_ad_track`. A run without placed descriptions produces an original-audio-only file.

## Run identity and recovery

Each new run prints a UUID. Its `run.json` contains a content-based project ID, run ID and source path. Reusing a filename creates a separate run. Keep the input at the same path and supply the printed UUID to resume.

```sh
uv run describeops run path/to/video.mp4 --from-stage 6 --run-id YOUR-UUID
```

Repeat any backend or model flags you want to keep. Resume checks the original file and earlier artifacts, then invalidates downstream results. Only resume one process per run. A changed source or a reviewed schedule that needs regeneration requires a new run. Older filename-based directories lack a manifest and must be regenerated for the new CLI.

| Stages | Work | Key artifacts |
| --- | --- | --- |
| 1–2 | Probe, extract audio, detect shots and keyframes | `media.json`, `shots.json` |
| 3–5 | Align words, detect speech, classify padded gaps | `transcript.json`, `speech_map.json`, `gaps.json` |
| 6–8 | Describe scenes, resolve entities, measure narration | `scenes.json`, `entities.json`, `drafts.json` |
| 9 | Schedule by priority and try compression, merging or relocation | `schedule.json` with placement trace and drops |
| 10–11 | Synthesize WAVs, validate timing, mix and mux | `ad_audio.json`, `mux.json`, `output.mp4` |

The opening description may play during the opening shot. Later drafts generally finish by their shot start. The solver searches open intervals around existing placements. Export rechecks actual WAV lengths against the padded S5 gaps, video duration and 250 ms narration pauses. Inspect the failing shot and rerun scheduling if timing validation fails.

## Tests and evaluation

```sh
uv run ruff check describeops tests eval review-ui/backend
uv run pytest tests/ -x
uv run python -c "from eval.run_eval import run; print(run('runs/YOUR-UUID'))"
```

Run evaluation after S9. Costs include calls and retries for that run only. Local calls count as zero provider spend and exclude hardware and power costs. Evaluation checks scheduled speech overlap. Export separately checks the rendered audio. The single Sintel fixture is a regression example, not a general quality benchmark.

## Local review tool

Run these in separate terminals after model setup. Use only on a trusted local machine. Job state lives in memory and the API has no authentication.

```sh
uv run uvicorn main:app --app-dir review-ui/backend
```

```sh
cd review-ui/frontend
npm ci
npm run dev
```

Open [the studio](http://127.0.0.1:3000). Use one API worker. If you change the API address, set `NEXT_PUBLIC_API_BASE` before starting or building Next.js. Keep private media, generated artifacts and credentials out of Git.

1. Choose **New video** or open an existing project. H.264/AAC MP4 is recommended. Uploads use local models through S9. The dialog shows progress. You can close it and reopen it while processing.
2. Scrub the filmstrip, waveform or player. Select a narration block, drag it into a gap or enter a precise start time. Arrow keys move a focused selected block by 0.1 seconds. Use **Add line** to cover a missing event at the playhead.
3. Type a correction or choose **Rewrite** for a local Qwen suggestion. **Listen** synthesizes the draft and checks its actual duration. Save or discard changes before changing lines. A new line needs a safe gap and a 250 ms pause from adjacent narration.
4. Approve or reject every line. **Save & approve** commits wording and timing together. Rejected lines can be restored from the review list. **Preview mix** renders all non-rejected lines, including pending ones, for an in-context check.
5. Choose **Export MP4**, then **Download MP4**. The final file requires at least one included line. Select the Audio Description track in your player. The in-browser preview listens to that track directly.

The studio records decisions in `review_preferences.jsonl` without modifying `schedule.json`. Each render uses a distinct revision under `renders/` with its own schedule, WAVs and validated MP4. Export publishes `reviewed_schedule.json`. Later edits invalidate the download and that reviewed schedule. Resuming S10 from the CLI still uses the original schedule. Keep the API running during uploads. Jobs are in memory, completed projects persist on disk. Old previews and auditions consume disk until the project is cleaned up.

For browser test instructions see [the studio guide](review-ui/frontend/README.md).

See [the design plan](DESCRIBEOPS_PLAN.md) for the original roadmap and [reference metadata](eval/golden/sintel_clip_human_ad.json) for Sintel attribution.

## Phase 4 evaluation

Video-only uploads get a silent audio bed. Check **Use as draft** for captions that had no safe narration window. Check subjects, actions and timing against the picture before approval.

Run the same input files with the same model settings on both revisions. Keep the [reference checks](eval/golden/phase4.json) out of generation. Create a local pairs.json mapping each clip key to its two run directories, for example `{"gym":["runs/baseline","runs/candidate"]}`. Run `python -m eval.phase4 pairs.json review.csv` with a fresh output path.

The evaluator checks source IDs, gap containment, overlapping lines and track presence. Score each event once per column. Give one point when the central fact is conveyed, zero for omissions or contradictions. Inspect extra claims separately. Draft candidates overlap the event by shot time. Spoken candidates use narration midpoint. Report both scores and the number of events with no available gap. Compare full pipeline wall times with the same cache order and report silent inputs separately.

## Phase 5 visual evidence

From the repo root, run `uv sync --locked --extra evidence` to install optional CPU pose and OCR engines. Save the [Google MediaPipe Pose Landmarker Lite model](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task) as `.cache/pose_landmarker_lite.task` or set `DESCRIBEOPS_POSE_MODEL` to its path. The tested file has SHA-256 `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`. Keep the extra enabled when invoking uv run, or use the environment's Python directly. Set `DESCRIBEOPS_EVIDENCE=off` before startup to disable these passes.

Local generation samples up to nine frames with pose enabled. It sends up to five to the vision model and stores the supporting observations in scenes.json. Point trajectories describe local movement. Pose tracks use shoulder positions and clothing colors. Track IDs are temporary guesses within a video. Similar clothes, cuts and occlusion can cause incorrect matches. Review them before relying on identities. The system does not perform face identification.

OCR requires repeated text at similar screen locations. Specific foreground alerts take priority over background text. Selected high-risk action phrases trigger a second visual question. An inconclusive answer leaves an editable suggestion outside the automatic voice track. The second check uses the same vision model and can repeat its mistakes. Review every line before release.

## Phase 5.5 visual verification and model comparison

Local experiments are opt-in. Set the following environment variables before starting the CLI or Studio worker. Use local Hugging Face model directories containing the configuration, weights, processor and tokenizer. No model weights are stored in Git.

- `DESCRIBEOPS_CAPTION_MODEL` selects a local SmolVLM Instruct (256M or 500M) or Qwen3-VL 2B Instruct for visual captions. SmolVLM uses FP16, Qwen3-VL uses NF4. The existing text model still handles continuity and compression. Alternative captions skip the separate Qwen metadata pass, so compare the overall caption configurations, including metadata differences.
- `DESCRIBEOPS_VERIFIER` points to a local copy of openai/clip-vit-base-patch32. This enables both CLIP scoring and visual context from the previous four shots within 30 seconds. Only one similar previous frame can enter the prompt. The verifier scores the current shot separately. No future frames are read. CLIP similarities are heuristic and cannot establish a specific action, identity or relationship.
- Missing variables preserve the existing model path. Set the Phase 5 evidence extra and pose asset as described above for dense sampling. On a small GPU, use a separate process per model so cached weights are released.

Inspect `scenes.json` for the source of earlier context, cosine scores, omission checks and review reasons. Weak matches remain editable. S8 and S9 recheck changed wording before it can enter the automatic audio track. Human edits still need review.

To time a local configuration, run `python -m eval.benchmark_vision WARMUP_RUN SOURCE_RUN NEW_OUTPUT 10 11 24 25 40 42 57 58 60 61 81` with a warmup containing shot zero and an existing source run with those shot indices. Select indices appropriate to your footage. The benchmark reads the saved input artifacts, writes a separate output, synchronizes CUDA and reports S6 only. It records wall and awake time separately on Windows. Score missed descriptions as zero even when held for manual review. The benchmark does not read reference text.

### Phase 6 on the RTX 3050

For the benchmark configuration, set `DESCRIBEOPS_CAPTION_MODEL=.cache/qwen32b` and `DESCRIBEOPS_VERIFIER=.cache/clip32` to the local Qwen3-VL and CLIP model directories. Use the Phase 5.5 model dependencies. Keep verification enabled when comparing coverage.

Generation groups four windows per vision pass and splits batches on GPU memory exhaustion. Set `DESCRIBEOPS_BATCH_SIZE` from 1 to 6 to tune this. The caption model also shortens narration. Speech timing uses measured audio and caches up to 96 synthesized results for export. Set `DESCRIBEOPS_ASR_CPU=1` to force CPU transcription or `DESCRIBEOPS_PERFORMANCE=off` to disable the Qwen3 performance path. The audio cache remains enabled.

### Phase 7 character and action checks

The local caption model uses pose changes to focus on hands and body movement. Two visible observations on either side of an arm transition are required. Repeated single-person captions can share an anonymous entity when the appearance matches both the first and latest observations. These IDs are local to a run. Similar clothing can still cause false matches. Uncertain descriptions remain available for review.

For a paired evaluation, use the same original video with the Phase 6 and Phase 7 checkouts, keeping the described soundtrack separate. Run `python -m eval.phase4 pairs.json events.csv` with a manifest mapping each film key to its two run directories in that order. The keys in `eval/golden/phase7.json` refer to Tape Territory editions. Their reference events are paraphrased from transcribed described mixes with approximate timing. Inner Sanctum discloses AI-assisted writing and synthetic speech with manual checking. The Killer Shrews has unverified authorship. Keep these results separate from human-authored AD benchmarks. Score the central action manually and review extra claims separately.

For anonymous local captions, the continuity stage checks for a similar grayscale composition within six shots before reusing an appearance match. A camera angle change can split one character across multiple IDs. The exporter combines validated speech clips into a single PCM file when an FFmpeg command approaches the Windows command length limit. This requires additional temporary disk space in the run directory.

### Phase 7.5 recovery

Use **Resume last video** in Studio after a failed upload job, or use the CLI with the original file and the run UUID printed at startup.

```sh
describeops run movie.mp4 --run-id RUN_UUID --resume
```

Keep the same working directory, model settings, input path and runs root. If the GPU driver stopped responding, restore CUDA availability before resuming. The CLI checks the source hash and reruns the first unfinished stage. Use `--from-stage N` instead for an intentional rebuild. A run lock prevents two workers from overwriting one project. Reviewed schedules stay protected.

The local Qwen3 path saves individual captions, held-object checks and compressed lines under the run's `.checkpoints` directory. Synthesized samples are saved there too. After interruption, the current stage replays its logic and reuses matching cached results. Frame analysis, transcription and gap detection may still repeat within their own stage. The cache contains private descriptions and narration and uses additional disk space. Keep it local. Start a fresh run when changing the generation configuration. Timing totals cover completed attempts, excluding abandoned attempts.

The vision model can still mistake objects, actions and people. The current-frame check asks about held objects without the original caption or earlier frame. When CLIP is configured, a specific object also needs stronger visual support than a generic object. Ambiguous results stay in review. Listen to the mix and check the video before approving export.
