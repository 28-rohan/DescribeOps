import wave

import pytest

from describeops.audio import tts

_MODELS_AVAILABLE = tts._DEFAULT_MODEL_PATH.is_file() and tts._DEFAULT_VOICES_PATH.is_file()

pytestmark = pytest.mark.skipif(
    not _MODELS_AVAILABLE,
    reason="Kokoro model files not downloaded; see describeops/audio/tts.py docstring",
)


def test_measure_duration_returns_positive_float():
    duration = tts.measure_duration("The dragon flies over the mountains.")
    assert isinstance(duration, float)
    assert duration > 0.0


def test_longer_text_takes_longer():
    short_duration = tts.measure_duration("Hello.")
    long_duration = tts.measure_duration(
        "The dragon soared high above the mountains, its wings casting "
        "long shadows across the valley below as the sun began to set."
    )
    assert long_duration > short_duration


def test_synthesize_to_file_writes_valid_wav(tmp_path):
    output_path = tmp_path / "clip.wav"
    duration = tts.synthesize_to_file("A short test sentence.", output_path)

    assert output_path.is_file()

    with wave.open(str(output_path), "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        n_frames = wav_file.getnframes()
        sample_rate = wav_file.getframerate()

    wav_duration = n_frames / sample_rate
    assert wav_duration == pytest.approx(duration, abs=0.01)


def test_missing_model_files_raises_tts_error(tmp_path):
    with pytest.raises(tts.TTSError):
        tts.measure_duration(
            "hello",
            model_path=tmp_path / "missing.onnx",
            voices_path=tmp_path / "missing.bin",
        )
