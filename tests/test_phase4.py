from pathlib import Path

import pytest

from eval.phase4 import candidates, compare


def test_event_candidates_include_blocked_text_but_no_unrelated_speech():
    run = {
        "drafts": [{"text": "review only", "start": 8, "end": 10}],
        "spoken": [{"text": "premature", "start": 1, "duration": 2},
                   {"text": "right time", "start": 7.99, "duration": 1.5}],
    }
    assert candidates(run, 8, 10) == {"drafts": ["review only"], "spoken": ["right time"]}


def test_rejects_different_content():
    with pytest.raises(ValueError, match="mismatched"):
        compare("name", {}, {"project": "one"}, {"project": "two"})


def test_silent_track_does_not_load_asr(tmp_path, monkeypatch):
    import json
    import wave

    import whisperx

    from describeops.stages import s03_asr

    path = tmp_path / "silent.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(32000))
    (tmp_path / "media.json").write_text(json.dumps({
        "video_id": "test", "audio_path": str(path), "source_path": "clip.mp4", "has_audio": True,
    }))
    monkeypatch.setattr(whisperx, "load_model", lambda *a, **kw: pytest.fail("loaded ASR"))
    result = s03_asr.run(tmp_path)
    assert result["digital_silence"] and not result["segments"]
    assert Path(result["captions_path"]).read_text() == ""


def test_long_window_fallback_is_contiguous(monkeypatch):
    from describeops.stages import s02_shots

    class Capture:
        def set(self, *args):
            return False

        def release(self):
            pass

    monkeypatch.setattr(s02_shots.cv2, "VideoCapture", lambda path: Capture())
    parts = s02_shots._long_windows(Path("test"), [(0, 61)], 30)
    assert len(parts) == 4
    assert parts[0][0] == 0 and parts[-1][1] == 61
    assert all(a[1] == b[0] for a, b in zip(parts, parts[1:]))
    assert all(0 < end - start <= 20 for start, end in parts)
    assert s02_shots._cut_points([(3, 1), (50, 5), (40, 5.2), (2, 7), (1, 8)], 0, 10) == [0, 5, 10]


def test_echo_and_appearance_guards():
    from describeops.stages.s06_scenes import _echoes_dialogue
    from describeops.stages.s07_continuity import _compatible

    assert _echoes_dialogue("Time to go!", ["Now it's time to go."])
    assert not _echoes_dialogue("She moves.", ["She moves."])
    assert not _compatible("long-haired man", "bald man")

