"""Provision the two pinned Kokoro assets without publishing partial downloads."""

import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
ASSETS = {
    Path(".cache/kokoro/kokoro-v1.0.int8.onnx"): "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb",
    Path(".cache/kokoro/voices-v1.0.bin"): "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}


def verified(path: Path, digest: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == digest


def install() -> None:
    for path, digest in ASSETS.items():
        if verified(path, digest):
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            tmp = Path(folder) / path.name
            with urlopen(f"{BASE}/{path.name}", timeout=120) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if not verified(tmp, digest):
                raise ValueError(f"Checksum mismatch for {path.name}")
            tmp.replace(path)


if __name__ == "__main__":
    install()
