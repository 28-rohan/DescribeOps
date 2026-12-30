import pytest
import torch

from describeops.stages import verification as check


def test_current_support_is_required_even_with_visually_similar_history():
    assert check.decision([.23, .29, .28])["review_reason"] is None
    assert check.decision([.19, .30, .18])["review_reason"] == "weak current-frame support"
    assert check.decision([.25, .24], .35)["review_reason"] == "stronger match to previous shot"
    assert check.decision([.22])["review_reason"] is None
    with pytest.raises(ValueError):
        check.decision([])


def test_history_is_bounded_and_never_reads_a_future_frame():
    items = [{"end": t} for t in [3, 9, 15, 20, 22, 24, 38, 42]]
    assert [s["end"] for s in check.history(items, 40)] == [20, 22, 24, 38]
    assert check.history(items, 80) == []


def test_memory_prefers_a_related_earlier_shot(monkeypatch):
    frames = iter([torch.tensor([[1., 0.]]), torch.tensor([[0., 1.]]), torch.tensor([[1., 0.]])])
    monkeypatch.setattr(check, "encode", lambda _: next(frames))
    memory = check.Memory()
    for i in range(3):
        _, previous = memory.observe({"shot_index": i, "start": i*5, "end": i*5+5}, [str(i)])
        if i < 2:
            assert previous is None
    assert previous["shot_index"] == 0


def test_solver_cannot_bypass_verification(monkeypatch):
    drafts = [{"shot_index": 1, "text": "A woman walks.", "verification_frames": ["x"]},
              {"shot_index": 2, "text": "Rain."}]
    result = {"placements": [{"shot_index": 1, "text": "Running."},
                             {"shot_index": 2, "text": "Rain."}], "trace": [], "dropped": []}
    monkeypatch.setenv("DESCRIBEOPS_VERIFIER", "test")
    monkeypatch.setattr(check, "encode", lambda _: None)
    monkeypatch.setattr(check, "verify", lambda *_: check.decision([.13]))
    check.check_repairs(result, drafts)
    assert result["placements"] == [{"shot_index": 2, "text": "Rain."}]
    assert result["dropped"] == [{"shot_index": 1, "reason": "weak current-frame support"}]


def test_missing_verifier_holds_only_changed_lines(monkeypatch):
    monkeypatch.delenv("DESCRIBEOPS_VERIFIER", raising=False)
    drafts = [{"shot_index": 0, "text": "They run.", "verification_frames": ["x"]}]
    result = {"placements": [{"shot_index": 0, "text": "Run."}], "trace": [], "dropped": []}
    check.check_repairs(result, drafts)
    assert not result["placements"]
    assert "unavailable" in result["dropped"][0]["reason"]


def test_fragment_and_omission_probes():
    assert check.caption_issues("Picture.")
    assert check.caption_issues("www.example.com")
    assert check.caption_issues("Two cyclists race.") is None
    assert "A rider crosses the bridge" in check.probes("A rider crosses the wooden bridge.")
    assert check.probes("Rain falls.") == []


def test_frozen_benchmark_preserves_inputs_and_sampling(tmp_path):
    import json
    from eval.benchmark_vision import prepare

    source = tmp_path / "input"
    source.mkdir()
    for name in ("gaps", "transcript"):
        (source / f"{name}.json").write_text("{}")
    shots = {"shots": [{"shot_index": 4, "frame_paths": list("abcdefghi"),
                        "sample_times": list(range(9))}]}
    original = source / "shots.json"
    original.write_text(json.dumps(shots))
    output = tmp_path / "test"
    prepare(source, output, [4], True)
    assert json.loads((output / "shots.json").read_text())["shots"][0]["frame_paths"] == list("acegi")
    assert json.loads(original.read_text()) == shots
    with pytest.raises(ValueError):
        prepare(source, tmp_path / "invalid", [1])


def test_local_candidate_gets_one_context_frame_but_verification_uses_current(monkeypatch, tmp_path):
    import json
    from describeops.llm import vision
    from describeops.stages import s06_scenes

    shots = [{"shot_index": i, "start": i*4, "end": i*4+4, "keyframe_path": f"{i}.jpg",
              "frame_paths": [f"{i}-a.jpg", f"{i}-b.jpg", f"{i}-c.jpg"]}
             for i in range(2)]
    (tmp_path / "shots.json").write_text(json.dumps({
        "source_path": "demo", "video_id": "test", "shots": shots,
    }))
    monkeypatch.setenv("DESCRIBEOPS_VERIFIER", "fake")
    monkeypatch.setenv("DESCRIBEOPS_CAPTION_MODEL", "fake")
    sent, checked = [], []

    def candidate(model, paths, task):
        sent.append(paths)
        return "A horse runs.", 12, 4

    def verify(line, frames, previous=None):
        checked.append((len(frames), previous is not None))
        return check.decision([.1, .11, .19])

    monkeypatch.setattr(vision, "generate", candidate)
    monkeypatch.setattr(check, "encode", lambda paths: torch.ones((len(paths), 1)))
    monkeypatch.setattr(check, "verify", verify)
    scenes = s06_scenes.run(tmp_path, db_path=tmp_path / "db")["scenes"]
    assert sent == [shots[0]["frame_paths"], ["0-b.jpg", *shots[1]["frame_paths"]]]
    assert checked == [(3, False), (3, True)]
    assert scenes[1]["context_shot"] == 0
    assert all(s["review_only"] for s in scenes)


def test_independent_held_object_support(monkeypatch):
    class Processor:
        def __call__(self, text, **kwargs):
            assert text == ["a person holding a camera", "a person holding an object"]
            return self

        def to(self, device):
            return {}

    class Model:
        device = "cpu"

        def get_text_features(self):
            return torch.eye(2)

    monkeypatch.setattr(check, "_load", lambda path: (Model(), Processor()))
    assert check.held_margin("camera", torch.tensor([[1., 0.], [0.8, 0.2]])) > 0
    assert check.held_margin("camera", torch.tensor([[0., 1.]])) < 0
