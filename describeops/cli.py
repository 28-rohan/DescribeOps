"""describeops CLI.

Usage::

    describeops run VIDEO [--from-stage N] [--to-stage M] [--runs-root DIR]

Runs pipeline stages in order over VIDEO, caching each stage's JSON output
under ``<runs-root>/<video_id>/`` (video_id = the video filename stem).
``--from-stage N`` skips earlier stages and relies on their cached outputs
being present in the run directory; each stage validates its own inputs
and fails with a clear error if a required upstream artifact is missing.

Stage modules are imported lazily so that listing stages or running early
stages doesn't pay the import cost of heavy ML dependencies used by later
ones.
"""

from __future__ import annotations

import argparse
import sys
from importlib import import_module
from pathlib import Path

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
        module.run(video_path, run_dir)
    elif number == 3:
        module.run(run_dir, model_name=asr_model)
    elif number == 9:
        # S9's run() takes compression_backend=/compression_model= (only the
        # solver's compress repair move needs an LLM), not backend=/model=
        # like the other LLM-calling stages -- doesn't fit _LLM_STAGE_NAMES'
        # dict shape, same reason S3 gets its own elif above.
        module.run(run_dir, compression_backend=compression_backend, compression_model=compression_model)
    elif number in _LLM_STAGE_NAMES:
        backend, model = llm_backends[_LLM_STAGE_NAMES[number]]
        module.run(run_dir, backend=backend, model=model)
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
    if not 1 <= from_stage <= to_stage <= _MAX_STAGE:
        raise ValueError(
            f"invalid stage range {from_stage}..{to_stage}; "
            f"stages are 1..{_MAX_STAGE}"
        )

    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"video not found: {video_path}")

    run_dir = Path(runs_root) / video_path.stem

    llm_backends: dict[str, tuple[str, str | None]] = {
        "scenes": (scenes_backend, scenes_model),
        "continuity": (continuity_backend, continuity_model),
        "drafts": (drafts_backend, drafts_model),
    }

    for number, name, module_name, artifact in STAGES:
        if not from_stage <= number <= to_stage:
            continue
        print(f"[S{number} {name}] running...")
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
        print(f"[S{number} {name}] wrote {run_dir / artifact}")

    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="describeops")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="run pipeline stages over a video")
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
            from_stage=args.from_stage,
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
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
