"""Check only the tools, models and providers needed for the requested stages."""

import os
import shutil
import subprocess
from importlib.util import find_spec

from dotenv import load_dotenv


def check(first: int, last: int, providers: dict[int, str]) -> None:
    stages = range(first, last + 1)
    errors = []
    if any(s in stages for s in (1, 2, 3, 11)):
        for tool in ("ffmpeg", "ffprobe"):
            path = shutil.which(tool)
            try:
                if not path or subprocess.run(
                    [path, "-version"], capture_output=True, timeout=10
                ).returncode:
                    errors.append(f"install {tool} and add it to PATH")
            except (OSError, subprocess.TimeoutExpired):
                errors.append(f"cannot execute {tool} -version")

    requirements = {
        2: ["scenedetect", "cv2"], 3: ["whisperx"], 4: ["silero_vad"],
        5: ["transformers"], 7: ["sentence_transformers"],
    }
    modules = {m for s in stages for m in requirements.get(s, [])}
    if any(s in stages for s in (8, 9, 10)):
        from describeops.models import ASSETS, verified

        modules.add("kokoro_onnx")
        for asset, digest in ASSETS.items():
            if not verified(asset, digest):
                errors.append(f"missing or invalid Kokoro file {asset} (run uv run python -m describeops.models)")

    load_dotenv()
    for provider in sorted({v for s, v in providers.items() if s in stages}):
        if provider == "local":
            modules.update(["transformers", "bitsandbytes", "accelerate", "qwen_vl_utils"])
            try:
                import torch
                if not torch.cuda.is_available():
                    errors.append("local Qwen requires CUDA on GPU 0, or select cloud backends")
            except (ImportError, OSError) as exc:
                errors.append(f"cannot load torch: {exc}")
        else:
            module, key = {"claude": ("anthropic", "ANTHROPIC_API_KEY"),
                           "gemini": ("google.genai", "GEMINI_API_KEY")}[provider]
            modules.add(module)
            if not os.getenv(key):
                errors.append(f"set {key} for {provider}")

    for module in sorted(modules):
        try:
            found = find_spec(module)
        except ModuleNotFoundError:
            found = None
        if found is None:
            errors.append(f"missing {module} (run uv sync --locked)")
    if errors:
        raise ValueError("preflight failed:\n- " + "\n- ".join(errors))
