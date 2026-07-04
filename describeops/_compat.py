"""Windows compatibility shims for broken optional native dependencies."""

from __future__ import annotations

import importlib.machinery
import sys
import types


def stub_broken_torchcodec() -> None:
    """Several libraries (transformers' audio pipeline, sentence-transformers'
    multi-modality support) unconditionally import torchcodec if it's
    installed, but torchcodec's native DLLs don't load on Windows (a known
    upstream issue). This project never uses torchcodec's decoder directly,
    so stub the module rather than requiring a working torchcodec build to
    satisfy an unused import.
    """
    if "torchcodec" in sys.modules:
        return
    try:
        import torchcodec  # noqa: F401
    except Exception:
        stub = types.ModuleType("torchcodec")
        # A module manually placed in sys.modules needs a __spec__, or
        # importlib.util.find_spec() (used by transformers' feature-detection)
        # raises ValueError instead of treating it as a normal module.
        stub.__spec__ = importlib.machinery.ModuleSpec("torchcodec", loader=None)
        decoders = types.ModuleType("torchcodec.decoders")
        decoders.__spec__ = importlib.machinery.ModuleSpec("torchcodec.decoders", loader=None)
        decoders.AudioDecoder = type("AudioDecoder", (), {})
        decoders.VideoDecoder = type("VideoDecoder", (), {})
        stub.decoders = decoders
        sys.modules["torchcodec"] = stub
        sys.modules["torchcodec.decoders"] = decoders
