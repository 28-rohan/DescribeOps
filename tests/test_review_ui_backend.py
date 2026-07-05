import importlib.util
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_BACKEND_MAIN = Path(__file__).parent.parent / "review-ui" / "backend" / "main.py"


def _load_app_module(runs_root: Path):
    spec = importlib.util.spec_from_file_location("review_ui_backend_main", _BACKEND_MAIN)
    module = importlib.util.module_from_spec(spec)
    # pydantic/FastAPI resolve `from __future__ import annotations` string
    # annotations by looking the module up in sys.modules -- must register
    # before exec_module, or model validation fails with "not fully defined".
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.RUNS_ROOT = runs_root
    return module


def _placement(shot_index, start, duration, text, gap_class="clear"):
    return {
        "shot_index": shot_index,
        "text": text,
        "start": start,
        "duration": duration,
        "gap_class": gap_class,
        "merged_shot_indices": None,
        "repairs_applied": [],
    }


@pytest.fixture
def run_dir(tmp_path):
    run_dir = tmp_path / "demo_video"
    run_dir.mkdir()
    schedule = {
        "video_id": "demo_video",
        "source_path": "demo_video.mp4",
        "placements": [
            _placement(0, 1.0, 2.0, "A person walks into the room."),
            _placement(1, 5.0, 1.5, "A dog barks."),
        ],
        "dropped": [{"shot_index": 2, "reason": "no gaps available"}],
        "trace": [],
    }
    (run_dir / "schedule.json").write_text(json.dumps(schedule))
    return run_dir


@pytest.fixture
def client(run_dir):
    module = _load_app_module(run_dir.parent)
    return TestClient(module.app)


def test_list_runs_finds_directories_with_schedule_json(client, run_dir):
    response = client.get("/api/runs")
    assert response.status_code == 200
    assert response.json() == ["demo_video"]


def test_list_runs_empty_when_no_runs_root(tmp_path):
    module = _load_app_module(tmp_path / "does_not_exist")
    client = TestClient(module.app)
    assert client.get("/api/runs").json() == []


def test_get_placements_returns_schedule_and_dropped(client):
    response = client.get("/api/runs/demo_video/placements")
    assert response.status_code == 200
    body = response.json()
    assert body["video_id"] == "demo_video"
    assert len(body["placements"]) == 2
    assert body["dropped"] == [{"shot_index": 2, "reason": "no gaps available"}]

    p0 = body["placements"][0]
    assert p0["review_action"] is None
    assert p0["review_edited_text"] is None
    assert p0["has_audio"] is False


def test_get_placements_unknown_video_id_404s(client):
    response = client.get("/api/runs/nonexistent/placements")
    assert response.status_code == 404


def test_submit_accept_review(client, run_dir):
    response = client.post("/api/runs/demo_video/placements/0/review", json={"action": "accept"})
    assert response.status_code == 200
    record = response.json()
    assert record["action"] == "accept"
    assert record["original_text"] == "A person walks into the room."
    assert record["edited_text"] is None

    prefs_path = run_dir / "review_preferences.jsonl"
    assert prefs_path.is_file()
    lines = prefs_path.read_text().splitlines()
    assert len(lines) == 1


def test_submit_edit_review_requires_edited_text(client):
    response = client.post("/api/runs/demo_video/placements/0/review", json={"action": "edit"})
    assert response.status_code == 400


def test_submit_edit_review_records_edited_text(client):
    response = client.post(
        "/api/runs/demo_video/placements/0/review",
        json={"action": "edit", "edited_text": "A woman enters the room."},
    )
    assert response.status_code == 200
    record = response.json()
    assert record["action"] == "edit"
    assert record["edited_text"] == "A woman enters the room."
    assert record["original_text"] == "A person walks into the room."


def test_submit_review_unknown_shot_404s(client):
    response = client.post("/api/runs/demo_video/placements/99/review", json={"action": "accept"})
    assert response.status_code == 404


def test_get_placements_reflects_latest_review_decision(client):
    client.post("/api/runs/demo_video/placements/0/review", json={"action": "reject"})
    client.post(
        "/api/runs/demo_video/placements/0/review",
        json={"action": "edit", "edited_text": "final version"},
    )

    body = client.get("/api/runs/demo_video/placements").json()
    p0 = body["placements"][0]
    # latest record wins, not the first
    assert p0["review_action"] == "edit"
    assert p0["review_edited_text"] == "final version"


def test_get_audio_without_ad_audio_json_404s(client):
    response = client.get("/api/runs/demo_video/audio/0")
    assert response.status_code == 404


def test_get_placements_has_audio_true_when_ad_audio_json_present(client, run_dir, tmp_path):
    clip_path = tmp_path / "clip0.wav"
    clip_path.write_bytes(b"fake wav bytes")
    ad_audio = {
        "video_id": "demo_video",
        "source_path": "demo_video.mp4",
        "audio_dir": str(tmp_path),
        "clips": [
            {
                "shot_index": 0,
                "text": "A person walks into the room.",
                "audio_path": str(clip_path),
                "start": 1.0,
                "expected_duration": 2.0,
                "actual_duration": 2.0,
                "gap_class": "clear",
                "merged_shot_indices": None,
            }
        ],
        "duration_mismatches": [],
    }
    (run_dir / "ad_audio.json").write_text(json.dumps(ad_audio))

    body = client.get("/api/runs/demo_video/placements").json()
    assert body["placements"][0]["has_audio"] is True
    assert body["placements"][1]["has_audio"] is False

    audio_response = client.get("/api/runs/demo_video/audio/0")
    assert audio_response.status_code == 200
