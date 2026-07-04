"""Shared PCM16 mono WAV reader for stages consuming S1's extracted audio.

Avoids torchaudio/soundfile backends entirely (torchaudio's sox/soundfile
backends aren't available on Windows) since S1 always extracts audio as
16-bit PCM mono, a format Python's stdlib `wave` module reads natively.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def load_pcm16_mono(audio_path: Path) -> np.ndarray:
    """Read a 16-bit PCM mono WAV file as float32 samples in [-1, 1]."""
    with wave.open(str(audio_path), "rb") as wav_file:
        n_frames = wav_file.getnframes()
        raw = wav_file.readframes(n_frames)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
