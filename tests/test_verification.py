import numpy as np
import pytest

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
    frames = iter([np.array([[1., 0.]]), np.array([[0., 1.]]), np.array([[1., 0.]])])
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
