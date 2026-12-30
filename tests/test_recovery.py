import json
import numpy as np
import pytest

from describeops import checkpoints as cp, cli
from describeops.audio import tts
from describeops.stages import grounding, s06_scenes
from describeops.llm import vision


def test_resume_restores_srt_and_keeps_times(tmp_path, monkeypatch):
    video = tmp_path / "clip"
    video.write_bytes(b"clip")
    monkeypatch.setattr(cli.preflight, "check", lambda *args: None)
    calls = []

    def stage(i, module, video, folder, *args):
        calls.append(i)
        if i == 4 and calls.count(i) == 1:
            raise RuntimeError("CUDA lost")
        data = {"segments": [{"start": 0, "end": 1, "text": "Hello"}]} if i == 3 else {}
        (folder / cli.STAGES[i-1][3]).write_text(json.dumps(data))

    monkeypatch.setattr(cli, "_run_stage", stage)
    root = tmp_path / "runs"
    with pytest.raises(RuntimeError):
        cli.run_pipeline(video, runs_root=root, to_stage=4)
    folder = next(root.iterdir())
    assert json.loads((folder / "timings.json").read_text())["last_completed"] == 3
    cli.run_pipeline(video, runs_root=root, to_stage=4, run_id=folder.name, resume=True)
    assert calls == [1, 2, 3, 4, 4]
    assert "Hello" in (folder / "captions.srt").read_text()
    assert len(json.loads((folder / "timings.json").read_text())["stages_sec"]) == 4
    with pytest.raises(ValueError, match="already completed"):
        cli.run_pipeline(video, runs_root=root, to_stage=4, run_id=folder.name, resume=True)


def test_recover_caption_and_miss_changed_frame(tmp_path, monkeypatch):
    calls = []
    model = tmp_path / "model"
    frame = tmp_path / "frame"
    frame.write_bytes(b"one")

    def generate(directory, requests):
        calls.append(requests)
        return [("A child runs.", 2, 3)]

    monkeypatch.setattr(vision, "generate_many", generate)
    for data in [None, None, b"changed"]:
        if data:
            frame.write_bytes(data)
        with cp.scope(tmp_path):
            shot = {}
            s06_scenes._prefetch(str(model), [(shot, [str(frame)], None)], tmp_path / "db")
            assert shot["generated_caption"] == "A child runs."
    assert len(calls) == 2


def test_recover_pcm_after_process_cache_loss(tmp_path, monkeypatch):
    calls = []

    class Voice:
        def create(self, text, **kwargs):
            calls.append(text)
            return np.zeros(300, dtype=np.float32), 300

    monkeypatch.setattr(tts, "_load_kokoro", lambda *args: Voice())
    with cp.scope(tmp_path):
        for i in range(3):
            tts._synthesize_samples.cache_clear()
            assert tts.measure_duration("Recovery sample") == 1
            if i == 1:
                next((tmp_path / ".checkpoints/speech-v1").iterdir()).write_bytes(b"corrupt")
    tts._synthesize_samples.cache_clear()
    assert len(calls) == 2


def test_claim_filter():
    scene = {"description": "In the sequence, a man walks with a serious expression."}
    grounding.ground(scene, {})
    assert scene["description"] == "A man walks."
    scene = {"description": "A man reaches toward her as he."}
    grounding.ground(scene, {})
    assert scene["review_only"]


def test_current_only_object_check(monkeypatch, tmp_path):
    calls = []

    def answer(directory, requests, max_tokens):
        calls.extend(requests)
        return [("A newspaper", 11, 2)]

    monkeypatch.setattr(vision, "generate_many", answer)
    scene = {"description": "A woman holds a film camera, examining it."}
    s06_scenes._check_held_object(scene, "model", ["current"], tmp_path / "db")
    assert scene["review_only"]
    assert calls[0][0] == ["current"] and "camera" not in calls[0][1]
    assert grounding.confirms("camera", "A camera")
    assert not grounding.confirms("camera", "No camera")
    assert grounding.held_object("A man holds a baby, while two women watch.") == "baby"


def test_gpu_failure_is_not_a_dropped_line():
    from describeops.solver import scheduler

    draft = dict(shot_index=0, text="A girl waves.", priority=2, anchor_time=0,
                 valid_window=dict(earliest=0, latest=2), min_duration=None,
                 in_shot_only=True, compress_first=True)
    gap = {"start": 0, "end": 2, "class": "clear", "preference_weight": 1.,
           "usable_duration": 2}

    def fail(*args):
        raise RuntimeError("CUDA device lost")

    with pytest.raises(RuntimeError, match="CUDA"):
        scheduler.solve([draft], [gap], fail, lambda t: 1.)


def test_single_worker_lock_released_on_exit(tmp_path):
    with cp.exclusive(tmp_path):
        with pytest.raises(RuntimeError, match="Another process"):
            with cp.exclusive(tmp_path):
                pytest.fail("second worker admitted")
    with cp.exclusive(tmp_path):
        pass
