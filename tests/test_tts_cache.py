from describeops.audio import tts


class _FakeKokoro:
    instances = 0

    def __init__(self, model_path, voices_path):
        _FakeKokoro.instances += 1

    def create(self, text, voice, speed, lang):
        return [0.0] * 16000, 16000  # 1 second of silence at 16kHz


def test_kokoro_model_is_cached_across_calls(tmp_path, monkeypatch):
    import kokoro_onnx

    _FakeKokoro.instances = 0
    monkeypatch.setattr(kokoro_onnx, "Kokoro", _FakeKokoro)

    model_path = tmp_path / "model.onnx"
    voices_path = tmp_path / "voices.bin"
    model_path.write_bytes(b"fake")
    voices_path.write_bytes(b"fake")

    tts.measure_duration("first call", model_path=model_path, voices_path=voices_path)
    tts.measure_duration("second call", model_path=model_path, voices_path=voices_path)
    tts.measure_duration("third call", model_path=model_path, voices_path=voices_path)

    assert _FakeKokoro.instances == 1


def test_kokoro_cache_is_keyed_by_path(tmp_path, monkeypatch):
    import kokoro_onnx

    _FakeKokoro.instances = 0
    monkeypatch.setattr(kokoro_onnx, "Kokoro", _FakeKokoro)

    model_path_a = tmp_path / "a" / "model.onnx"
    voices_path_a = tmp_path / "a" / "voices.bin"
    model_path_a.parent.mkdir()
    model_path_a.write_bytes(b"fake")
    voices_path_a.write_bytes(b"fake")

    model_path_b = tmp_path / "b" / "model.onnx"
    voices_path_b = tmp_path / "b" / "voices.bin"
    model_path_b.parent.mkdir()
    model_path_b.write_bytes(b"fake")
    voices_path_b.write_bytes(b"fake")

    tts.measure_duration("text", model_path=model_path_a, voices_path=voices_path_a)
    tts.measure_duration("text", model_path=model_path_b, voices_path=voices_path_b)

    assert _FakeKokoro.instances == 2


def test_render_reuses_measured_samples(tmp_path, monkeypatch):
    calls = []

    class Voice:
        def create(self, text, voice, speed, lang):
            import numpy as np
            calls.append(speed)
            return np.zeros(16000), 16000

    monkeypatch.setattr(tts, "_load_kokoro", lambda *args: Voice())
    args = {"model_path": tmp_path / "model.onnx"}
    assert tts.measure_duration("A tree.", **args) == 1
    tts.synthesize_to_file("A tree.", tmp_path / "out.wav", **args)
    tts.measure_duration("A tree.", speed=1.2, **args)
    assert calls == [1.0, 1.2]
