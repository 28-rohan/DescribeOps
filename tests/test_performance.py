import json

import pytest
import torch

from describeops.agents import compression
from describeops.llm import vision
from describeops.solver import scheduler
from describeops.stages import s06_scenes


def test_oom_split_preserves_order_and_reports_single_failure(monkeypatch):
    def decode(_, requests, budget):
        if len(requests) > 2 or requests == [42]:
            raise torch.cuda.OutOfMemoryError("test")
        return [(r, budget) for r in requests]

    monkeypatch.setattr(vision, "_decode", decode)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    assert vision.generate_many("fake", list(range(5)), 8) == [(i, 8) for i in range(5)]
    assert vision.generate_many("fake", []) == []
    with pytest.raises(torch.cuda.OutOfMemoryError):
        vision.generate_many("fake", [42])


def test_shared_model_requires_supported_local_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("DESCRIBEOPS_CAPTION_MODEL", str(tmp_path))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model_type": "idefics3"}))
    assert vision.shared_model() is None
    config.write_text(json.dumps({"model_type": "qwen3_vl"}))
    assert vision.shared_model() == str(tmp_path)
    monkeypatch.setenv("DESCRIBEOPS_PERFORMANCE", "off")
    assert vision.shared_model() is None


def test_shared_compression_uses_text_only_and_respects_model_override(monkeypatch, tmp_path):
    monkeypatch.setattr(vision, "shared_model", lambda: "local-vision")

    def generate(directory, requests, max_tokens):
        assert directory == "local-vision" and requests[0][0] == []
        assert "A child waves." in requests[0][1]
        return [("Child waves.", 30, 3)]

    monkeypatch.setattr(vision, "generate_many", generate)
    monkeypatch.setattr(compression.llm_client, "complete", lambda **kw: kw["model"])
    assert compression.compress_text("A child waves.", 1, db_path=tmp_path / "db") == "Child waves."
    assert compression.compress_text("A child waves.", 1, model="override") == "override"


def test_batch_keeps_ocr_and_context_separate(monkeypatch, tmp_path):
    shots = [{"previous": {"path": "earlier"}},
             {"evidence": {"text": ["Software Update", "Install now"]}}, {}]

    def generate(directory, requests):
        assert [r[0] for r in requests] == [["earlier", "0"], ["2"]]
        assert "earlier" in requests[0][1] and "earlier" not in requests[1][1]
        return [("A.", 1, 2), ("B.", 3, 4)]

    monkeypatch.setattr(vision, "generate_many", generate)
    s06_scenes._prefetch("test", [(s, [str(i)], None) for i, s in enumerate(shots)], tmp_path / "db")
    assert [s.get("generated_caption") for s in shots] == ["A.", None, "B."]


def test_deferred_synthesis_checks_real_duration_and_keeps_original():
    draft = {"shot_index": 0, "text": "A child waves to a friend.", "priority": 2,
             "valid_window": {"earliest": 0, "latest": 2}, "anchor_time": 0,
             "min_duration": None, "in_shot_only": True, "compress_first": True}
    gaps = [{"start": 0, "end": 2, "class": "clear", "preference_weight": 1.,
             "usable_duration": 2}]
    measured = []

    def solve(seconds):
        return scheduler.solve([draft], gaps, lambda *_: "Child waves.",
                               lambda t: measured.append(t) or seconds)

    result = solve(1)
    assert measured == ["Child waves."]
    assert result["placements"][0]["duration"] == 1
    assert solve(3)["placements"] == []
    assert measured[-1] == draft["text"]
    result = scheduler.solve([draft], gaps, lambda *_: "Too long.",
                             lambda t: 3 if t == "Too long." else 1.9)
    assert result["placements"][0]["text"] == draft["text"]
    draft["compress_first"] = False
    assert solve(1)["placements"] == []


def test_preserve_two_actions_without_inventing_words():
    original = "A cyclist is turning, passing the yellow building, while cars wait."
    assert compression.preserve_actions(original, 5) == "A cyclist is turning, while cars wait."
    assert compression.preserve_actions(original, 1) is None
    assert compression.preserve_actions("A cyclist, dressed in blue, while cars wait.", 7) is None
    assert compression.preserve_actions("A woman is waiting, but no one arrives.", 7) is None
