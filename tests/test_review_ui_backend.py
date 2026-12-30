import importlib.util
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_BACKEND_MAIN = Path(__file__).parent.parent / "review-ui" / "backend" / "main.py"


def _load_app_module(runs_root: Path, upload_dir: Path | None = None):
    spec = importlib.util.spec_from_file_location(
        "review_ui_backend_main", _BACKEND_MAIN
    )
    module = importlib.util.module_from_spec(spec)
    # pydantic/FastAPI resolve `from __future__ import annotations` string
    # annotations by looking the module up in sys.modules -- must register
    # before exec_module, or model validation fails with "not fully defined".
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.RUNS_ROOT = runs_root
    module.UPLOAD_DIR = (
        upload_dir if upload_dir is not None else runs_root.parent / "uploads"
    )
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
    response = client.post(
        "/api/runs/demo_video/placements/0/review", json={"action": "accept"}
    )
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
    response = client.post(
        "/api/runs/demo_video/placements/0/review", json={"action": "edit"}
    )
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
    response = client.post(
        "/api/runs/demo_video/placements/99/review", json={"action": "accept"}
    )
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


def test_get_placements_has_audio_true_when_ad_audio_json_present(
    client, run_dir, tmp_path
):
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


# --- upload + background pipeline job ---


class _FakeProcess:
    """Stands in for subprocess.Popen: fixed stdout lines, a returncode."""

    def __init__(self, lines: list[str], returncode: int = 0):
        self.stdout = iter(lines)
        self.returncode = returncode
        self._waited = False

    def wait(self):
        self._waited = True
        return self.returncode


def test_parse_progress_tracks_current_and_completed_stages():
    module = _load_app_module(Path("unused"))
    log = (
        "[S1 ingest] running...\n"
        "[S1 ingest] wrote runs/demo/media.json\n"
        "[S2 shots] running...\n"
        "[S2 shots] wrote runs/demo/shots.json\n"
        "[S3 asr] running...\n"
    )
    current, completed = module._parse_progress(log)
    assert current == 3
    assert completed == [1, 2]


def test_parse_progress_no_stages_yet():
    module = _load_app_module(Path("unused"))
    current, completed = module._parse_progress("")
    assert current is None
    assert completed == []


def test_run_pipeline_job_success_updates_status_and_writes_log(tmp_path, monkeypatch):
    module = _load_app_module(tmp_path, tmp_path / "uploads")
    module.UPLOAD_DIR.mkdir()
    job_id = "job-1"
    log_path = module.UPLOAD_DIR / f"{job_id}.log"
    module._jobs[job_id] = {
        "video_id": "demo",
        "status": "running",
        "log_path": str(log_path),
    }

    fake_lines = ["[S1 ingest] running...\n", "[S1 ingest] wrote x\n"]
    monkeypatch.setattr(
        module, "_launch", lambda cmd: _FakeProcess(fake_lines, returncode=0)
    )

    module.run_pipeline_job(job_id, tmp_path / "demo.mp4")

    assert module._jobs[job_id]["status"] == "done"
    assert log_path.read_text() == "".join(fake_lines)


def test_run_pipeline_job_failure_marks_job_failed(tmp_path, monkeypatch):
    module = _load_app_module(tmp_path, tmp_path / "uploads")
    module.UPLOAD_DIR.mkdir()
    job_id = "job-2"
    log_path = module.UPLOAD_DIR / f"{job_id}.log"
    module._jobs[job_id] = {
        "video_id": "demo",
        "status": "running",
        "log_path": str(log_path),
    }

    monkeypatch.setattr(
        module, "_launch", lambda cmd: _FakeProcess(["boom\n"], returncode=1)
    )

    module.run_pipeline_job(job_id, tmp_path / "demo.mp4")

    assert module._jobs[job_id]["status"] == "failed"


@pytest.fixture
def upload_client(tmp_path, monkeypatch):
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    module = _load_app_module(runs_root, tmp_path / "uploads")

    def fake_launch(cmd):
        return _FakeProcess(
            ["[S1 ingest] running...\n", "[S1 ingest] wrote runs/demo/media.json\n"],
            returncode=0,
        )

    monkeypatch.setattr(module, "_launch", fake_launch)
    return TestClient(module.app), module


def test_upload_rejects_unsupported_file_type(upload_client):
    client, _module = upload_client
    response = client.post(
        "/api/upload", files={"file": ("notes.txt", b"hello", "text/plain")}
    )
    assert response.status_code == 400


def test_upload_saves_file_and_starts_job(upload_client):
    client, module = upload_client
    response = client.post(
        "/api/upload", files={"file": ("my_clip.mp4", b"fake video bytes", "video/mp4")}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["video_id"] != "my_clip"
    assert "job_id" in body

    saved_path = module.UPLOAD_DIR / (body["video_id"] + ".mp4")
    another = client.post("/api/upload", files={"file": ("my_clip.mp4", b"another")})
    assert another.json()["video_id"] != body["video_id"]
    assert saved_path.read_bytes() == b"fake video bytes"


def test_get_job_unknown_id_404s(upload_client):
    client, _module = upload_client
    response = client.get("/api/jobs/does-not-exist")
    assert response.status_code == 404


def test_get_job_reports_status_after_completion(upload_client):
    client, module = upload_client
    job_id = client.post(
        "/api/upload", files={"file": ("clip.mp4", b"bytes", "video/mp4")}
    ).json()["job_id"]

    # background thread runs the fake (synchronous, instant) job; give it
    # a moment to finish rather than asserting on an inherent race
    import time

    for _ in range(50):
        if module._jobs[job_id]["status"] != "running":
            break
        time.sleep(0.01)

    response = client.get(f"/api/jobs/{job_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "done"
    assert body["video_id"] == module._jobs[job_id]["video_id"]
    assert body["current_stage"] is None
    assert 1 in body["completed_stages"]


@pytest.fixture
def studio(run_dir, client, monkeypatch):
    import wave
    from describeops import review

    def speak(text, path):
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", ""))
            wav.writeframes(bytes(16000))
        return 1.0

    monkeypatch.setattr(review.tts, "synthesize_to_file", speak)
    (run_dir / "gaps.json").write_text(
        json.dumps(
            {
                "duration_sec": 10,
                "gaps": [{"start": 0.15, "end": 7, "class": "music"}],
            }
        )
    )
    return client


ROOT = "/api/runs/demo_video"


def test_studio_timing_and_stale_edits(studio, run_dir):
    line = {"shot_index": 0, "start": 4, "text": "She stands."}
    sample = studio.post(ROOT + "/audition", json=line).json()
    assert sample["duration"] == 1 and "pause" in sample["warning"]
    assert studio.get(ROOT + "/audition/" + sample["key"]).content.startswith(b"RIFF")
    url = ROOT + "/placements/0/review"
    rev = studio.get(ROOT + "/placements").json()["revision"]
    edit = {"action": "edit", "edited_text": line["text"], "revision": rev}
    for start in (0, 4, 6.5):
        assert studio.post(url, json={**edit, "start": start}).status_code == 422
    assert not (run_dir / "review_preferences.jsonl").exists()
    assert studio.post(url, json={**edit, "start": 1.25}).status_code == 200
    assert studio.post(url, json=edit).status_code == 409
    assert (
        studio.post(
            ROOT + "/render", json={"revision": rev, "final": False}
        ).status_code
        == 422
    )


def test_custom_line_survives_rejection_and_restore(studio):
    url = ROOT + "/placements/"
    item = studio.post(
        url + "-1/review",
        json={"action": "edit", "start": 3.5, "edited_text": "A window opens."},
    ).json()
    assert item["shot_index"] == 3
    for decision in ("reject", "accept"):
        response = studio.post(url + "3/review", json={"action": decision})
        assert response.status_code == 200
    line = studio.get(ROOT + "/placements").json()["placements"][1]
    assert line["shot_index"] == 3 and line["review_action"] == "accept"
    assert (line["review_edited_text"] or line["text"]) == "A window opens."


def test_reviewed_export_excludes_rejections_and_preserves_original(
    studio, run_dir, monkeypatch
):
    from describeops import review

    video = run_dir / "original.mp4"
    video.write_bytes(b"test")
    path = run_dir / "schedule.json"
    schedule = json.loads(path.read_text())
    schedule["source_path"] = str(video)
    path.write_text(json.dumps(schedule))
    original = path.read_bytes()

    def mux(target):
        data = review.read(target / "ad_audio.json")
        assert [(clip["text"], clip["start"]) for clip in data["clips"]] == [
            ("She stands.", 2)
        ]
        (target / "output.mp4").write_bytes(b"export")

    monkeypatch.setattr(review.s11_mux, "run", mux)
    monkeypatch.setattr(
        review.subprocess,
        "run",
        lambda cmd, **kw: Path(cmd[-1]).write_bytes(b"preview"),
    )
    rev = studio.get(ROOT + "/placements").json()["revision"]
    assert (
        studio.post(ROOT + "/render", json={"revision": rev, "final": True}).status_code
        == 422
    )
    studio.post(
        ROOT + "/placements/0/review",
        json={"action": "edit", "edited_text": "She stands.", "start": 2},
    )
    studio.post(ROOT + "/placements/1/review", json={"action": "reject"})
    rev = studio.get(ROOT + "/placements").json()["revision"]
    url = ROOT + "/renders/" + rev
    assert studio.post(
        ROOT + "/render", json={"revision": rev, "final": False}
    ).is_success
    assert studio.get(url + "/preview").content == b"preview"
    assert studio.get(url + "/export").status_code == 404
    assert studio.post(
        ROOT + "/render", json={"revision": rev, "final": True}
    ).is_success
    assert studio.get(url + "/export").content == b"export"
    assert path.read_bytes() == original
    assert len(review.read(run_dir / "reviewed_schedule.json")["placements"]) == 1
    studio.post(ROOT + "/placements/1/review", json={"action": "accept"})
    assert studio.get(url + "/export").status_code == 409


def test_resume_after_backend_restart(tmp_path, monkeypatch):
    import uuid
    module = _load_app_module(tmp_path / "runs", tmp_path / "uploads")
    client = TestClient(module.app)
    uid = str(uuid.uuid4())
    folder = module.RUNS_ROOT / uid
    folder.mkdir(parents=True)
    module.UPLOAD_DIR.mkdir()
    (module.UPLOAD_DIR / f"{uid}.mp4").write_bytes(b"video")
    (folder / "timings.json").write_text('{"last_completed": 5}')
    monkeypatch.setattr(module, "queued_job", lambda *args: None)
    path = f"/api/runs/{uid}/resume"
    jid = client.post(path).json()["job_id"]
    assert module._jobs[jid]["resume"]
    assert client.post(path).json()["job_id"] == jid
    assert client.post("/api/runs/bad-id/resume").status_code == 404
