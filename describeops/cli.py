"""describeops CLI.

Usage::

    describeops run VIDEO [--from-stage N --run-id UUID] [--to-stage M] [--runs-root DIR]

Runs pipeline stages in order over VIDEO, caching each stage's JSON output
under ``<runs-root>/<video_id>/`` (video_id = a unique run UUID).
``--from-stage N`` skips earlier stages and relies on their cached outputs
being present in the run directory; each stage validates its own inputs
and fails with a clear error if a required upstream artifact is missing.

Stage modules are imported lazily so that listing stages or running early
stages doesn't pay the import cost of heavy ML dependencies used by later
ones.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import uuid
import sys
from importlib import import_module
from pathlib import Path

from describeops import checkpoints, preflight

# (stage number, name, module, output artifact). Order defines the pipeline.
STAGES: list[tuple[int, str, str, str]] = [
    (1, "ingest", "describeops.stages.s01_ingest", "media.json"),
    (2, "shots", "describeops.stages.s02_shots", "shots.json"),
    (3, "asr", "describeops.stages.s03_asr", "transcript.json"),
    (4, "vad", "describeops.stages.s04_vad", "speech_map.json"),
    (5, "gaps", "describeops.stages.s05_gaps", "gaps.json"),
    (6, "scenes", "describeops.stages.s06_scenes", "scenes.json"),
    (7, "continuity", "describeops.stages.s07_continuity", "entities.json"),
    (8, "drafts", "describeops.stages.s08_drafts", "drafts.json"),
    (9, "solve", "describeops.stages.s09_solve", "schedule.json"),
    (10, "tts", "describeops.stages.s10_tts", "ad_audio.json"),
    (11, "mux", "describeops.stages.s11_mux", "output.mp4"),
]

_MAX_STAGE = STAGES[-1][0]

# Stage numbers whose stage.run() takes backend=/model= (all LLM/VLM-calling
# stages), keyed to the STAGES name used for their CLI flags/dict entries.
_LLM_STAGE_NAMES: dict[int, str] = {6: "scenes", 7: "continuity", 8: "drafts"}


def _run_stage(
    number: int,
    module_name: str,
    video_path: Path,
    run_dir: Path,
    asr_model: str,
    llm_backends: dict[str, tuple[str, str | None]],
    compression_backend: str,
    compression_model: str | None,
) -> None:
    module = import_module(module_name)
    if number == 1:
        module.run(video_path, run_dir, video_id=run_dir.name, fill_silence=True)
    elif number == 3:
        module.run(run_dir, model_name=asr_model)
    elif number == 9:
        # S9's run() takes compression_backend=/compression_model= (only the
        # solver's compress repair move needs an LLM), not backend=/model=
        # like the other LLM-calling stages -- doesn't fit _LLM_STAGE_NAMES'
        # dict shape, same reason S3 gets its own elif above.
        module.run(run_dir, compression_backend=compression_backend, compression_model=compression_model,
                   db_path=run_dir / "llm_costs.sqlite3")
    elif number in _LLM_STAGE_NAMES:
        backend, model = llm_backends[_LLM_STAGE_NAMES[number]]
        module.run(run_dir, backend=backend, model=model, db_path=run_dir / "llm_costs.sqlite3")
    else:
        module.run(run_dir)


def run_pipeline(
    video_path: str | Path,
    from_stage: int = 1,
    to_stage: int = _MAX_STAGE,
    runs_root: str | Path = "runs",
    asr_model: str = "medium",
    scenes_backend: str = "local",
    scenes_model: str | None = None,
    continuity_backend: str = "local",
    continuity_model: str | None = None,
    drafts_backend: str = "local",
    drafts_model: str | None = None,
    compression_backend: str = "local",
    compression_model: str | None = None,
    run_id: str | None = None,
    resume: bool = False,
) -> Path:
    """Run pipeline stages [from_stage, to_stage] over a video.

    Args:
        asr_model: WhisperX model name for S3 (default "medium" per plan §1;
            CI uses a smaller model for speed).
        scenes_backend: "local" (default, Qwen2.5-VL), "claude", or "gemini"
            for S6 scene understanding (comparison arms; never the default).
        scenes_model: model name for S6; defaults per scenes_backend if not given.
        continuity_backend: "local" (default), "claude", or "gemini" for S7
            continuity resolution (comparison arms; never the default).
        continuity_model: model name for S7; defaults per continuity_backend
            if not given.
        drafts_backend: "local" (default), "claude", or "gemini" for S8
            draft generation (comparison arms; never the default).
        drafts_model: model name for S8; defaults per drafts_backend if not given.
        compression_backend: "local" (default), "claude", or "gemini" for
            S9's compress repair move (comparison arms; never the default).
        compression_model: model name for S9; defaults per
            compression_backend if not given.

    Returns the run directory the stage artifacts were written to.
    """
    if resume:
        if from_stage != 1:
            raise ValueError("choose either --resume or --from-stage")
        if not run_id:
            raise ValueError("automatic recovery requires --run-id")
        folder = Path(runs_root).resolve() / str(uuid.UUID(run_id))
        saved = json.loads((folder / "timings.json").read_text())
        from_stage = saved["last_completed"] + 1
        if from_stage > to_stage:
            raise ValueError("requested stages already completed")
    if not 1 <= from_stage <= to_stage <= _MAX_STAGE:
        raise ValueError(
            f"invalid stage range {from_stage}..{to_stage}; "
            f"stages are 1..{_MAX_STAGE}"
        )

    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"video not found: {video_path}")

    if from_stage > 1 and not run_id:
        raise ValueError("resume requires --run-id from the original run")
    run_id = str(uuid.UUID(run_id)) if run_id else str(uuid.uuid4())
    run_dir = Path(runs_root).resolve() / run_id
    preflight.check(from_stage, to_stage, {
        6: scenes_backend, 7: continuity_backend, 8: drafts_backend, 9: compression_backend,
    })
    with video_path.open("rb") as source:
        project_id = hashlib.file_digest(source, "sha256").hexdigest()
    manifest = run_dir / "run.json"
    if from_stage == 1 and not resume:
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps({
            "project_id": project_id, "run_id": run_id, "source": str(video_path.resolve()),
        }, indent=2))
    else:
        saved = json.loads(manifest.read_text())
        if saved["project_id"] != project_id or Path(saved["source"]) != video_path.resolve():
            raise ValueError("source changed since ingestion, start a new run")
        if from_stage <= 9 and (run_dir / "review_preferences.jsonl").exists():
            raise ValueError("schedule already reviewed, start a new run to preserve decisions")
        for _, _, _, artifact in STAGES[:from_stage - 1]:
            if not (run_dir / artifact).is_file():
                raise FileNotFoundError(f"missing {artifact}, resume from an earlier stage")
    print(f"Run ID: {run_id} ({run_dir})", flush=True)

    llm_backends: dict[str, tuple[str, str | None]] = {
        "scenes": (scenes_backend, scenes_model),
        "continuity": (continuity_backend, continuity_model),
        "drafts": (drafts_backend, drafts_model),
    }

    with checkpoints.exclusive(run_dir):
        state = run_dir / "timings.json"
        old = json.loads(state.read_text()) if state.exists() else {}
        if resume and old.get("last_completed") != from_stage - 1:
            raise RuntimeError("Run progressed while waiting. Refresh before resuming.")
        timings = {name: old["stages_sec"][name] for i, name, _, _ in STAGES
                   if i < from_stage and name in old.get("stages_sec", {})}
        if from_stage > 3 and not (run_dir / "captions.srt").exists():
            from describeops.stages.s03_asr import _write_srt
            segments = json.loads((run_dir / "transcript.json").read_text()).get("segments")
            if segments:
                _write_srt(segments, run_dir / "captions.srt")

        def record(last, active=None):
            checkpoints.write(state, json.dumps({
                "from_stage": from_stage, "last_completed": last, "active_stage": active,
                "stages_sec": timings, "elapsed_sec": round(sum(timings.values()), 3),
            }, indent=2).encode())

        record(from_stage - 1)
        # A failed or partial rerun must not leave old downstream outputs live.
        for _, _, _, artifact in STAGES[from_stage - 1:]:
            (run_dir / artifact).unlink(missing_ok=True)
        for artifact in ("mux.json", "eval.json"):
            (run_dir / artifact).unlink(missing_ok=True)

        for number, name, module_name, artifact in STAGES:
            if not from_stage <= number <= to_stage:
                continue
            print(f"[S{number} {name}] running...", flush=True)
            stage_started = time.perf_counter()
            record(number - 1, name)
            with checkpoints.scope(run_dir):
                _run_stage(
                    number,
                    module_name,
                    video_path,
                    run_dir,
                    asr_model,
                    llm_backends,
                    compression_backend,
                    compression_model,
                )
            timings[name] = round(time.perf_counter() - stage_started, 3)
            record(number)
            print(f"[S{number} {name}] wrote {run_dir / artifact}", flush=True)

    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="describeops")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="run pipeline stages over a video")
    run_parser.add_argument("--resume", action="store_true", help="continue after last committed stage")
    run_parser.add_argument("--run-id", help="UUID of the run to resume")
    run_parser.add_argument("video", help="path to the source video file")
    run_parser.add_argument(
        "--from-stage", type=int, default=1, help="first stage to run (default: 1)"
    )
    run_parser.add_argument(
        "--to-stage",
        type=int,
        default=_MAX_STAGE,
        help=f"last stage to run (default: {_MAX_STAGE})",
    )
    run_parser.add_argument(
        "--runs-root",
        default="runs",
        help="directory holding per-video run directories (default: runs)",
    )
    run_parser.add_argument(
        "--asr-model",
        default="medium",
        help="WhisperX model name for S3 asr (default: medium)",
    )
    run_parser.add_argument(
        "--scenes-backend",
        default="local",
        choices=["local", "claude", "gemini"],
        help="VLM backend for S6 scenes (default: local)",
    )
    run_parser.add_argument(
        "--scenes-model",
        default=None,
        help="model name for S6 scenes (default: per-backend default)",
    )
    run_parser.add_argument(
        "--continuity-backend",
        default="local",
        choices=["local", "claude", "gemini"],
        help="LLM backend for S7 continuity (default: local)",
    )
    run_parser.add_argument(
        "--continuity-model",
        default=None,
        help="model name for S7 continuity (default: per-backend default)",
    )
    run_parser.add_argument(
        "--drafts-backend",
        default="local",
        choices=["local", "claude", "gemini"],
        help="LLM backend for S8 drafts (default: local)",
    )
    run_parser.add_argument(
        "--drafts-model",
        default=None,
        help="model name for S8 drafts (default: per-backend default)",
    )
    run_parser.add_argument(
        "--compression-backend",
        default="local",
        choices=["local", "claude", "gemini"],
        help="LLM backend for S9's compress repair move (default: local)",
    )
    run_parser.add_argument(
        "--compression-model",
        default=None,
        help="model name for S9 compression (default: per-backend default)",
    )

    args = parser.parse_args(argv)

    try:
        run_pipeline(
            args.video,
            run_id=args.run_id,
            from_stage=args.from_stage,
            resume=args.resume,
            to_stage=args.to_stage,
            runs_root=args.runs_root,
            asr_model=args.asr_model,
            scenes_backend=args.scenes_backend,
            scenes_model=args.scenes_model,
            continuity_backend=args.continuity_backend,
            continuity_model=args.continuity_model,
            drafts_backend=args.drafts_backend,
            drafts_model=args.drafts_model,
            compression_backend=args.compression_backend,
            compression_model=args.compression_model,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
