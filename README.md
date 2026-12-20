# DescribeOps

DescribeOps generates spoken descriptions of visual events and places them in pauses between lines of dialogue. The CLI can export an MP4 with the original program audio, an alternate audio description mix and captions when available.

**Status** — Experimental, single-machine pipeline. Listen to the result before distribution. The web review tool records feedback separately. Its edits and rejections do **not** change CLI exports yet.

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

Local inference uses 4-bit Qwen2.5-VL-7B on NVIDIA GPU 0. Memory use depends on image size and context. Close other GPU workloads if memory is tight. The input needs a video stream and an audio track. For the best compatibility use H.264/AAC MP4.

```sh
uv run python -m describeops.models
uv run describeops run path/to/video.mp4
```

The setup command downloads the Kokoro model and voices to `.cache/kokoro` and verifies their SHA-256 checksums. Preflight checks the requested stages before creating a run. Models such as Qwen, Whisper and the embedding model are fetched by their libraries on first use.

To use Gemini instead, set `GEMINI_API_KEY` in your environment or local `.env` and run the following command. For Claude use `ANTHROPIC_API_KEY` and replace all four `gemini` values with `claude`. Cloud backends send frames or text to the selected provider and may incur charges.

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

Open [localhost:3000](http://localhost:3000). Upload processing stops at S9. Decisions are appended to `review_preferences.jsonl`. Keep private media, generated artifacts and credentials out of Git.

See [the design plan](DESCRIBEOPS_PLAN.md) for the original roadmap and [reference metadata](eval/golden/sintel_clip_human_ad.json) for Sintel attribution.
