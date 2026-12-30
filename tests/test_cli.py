import pytest

from describeops import cli


def test_stage_numbers_are_contiguous():
    numbers = [s[0] for s in cli.STAGES]
    assert numbers == list(range(1, len(numbers) + 1))


def test_run_pipeline_missing_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        cli.run_pipeline(tmp_path / "does_not_exist.mp4", runs_root=tmp_path / "runs")


def test_run_pipeline_invalid_stage_range_raises(tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"not a real video")

    with pytest.raises(ValueError):
        cli.run_pipeline(video_path, from_stage=3, to_stage=1)

    with pytest.raises(ValueError):
        cli.run_pipeline(video_path, from_stage=0, to_stage=2)

    with pytest.raises(ValueError):
        cli.run_pipeline(video_path, from_stage=1, to_stage=cli._MAX_STAGE + 1)


def test_main_returns_1_on_missing_video(tmp_path, capsys):
    exit_code = cli.main(["run", str(tmp_path / "does_not_exist.mp4")])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "error:" in captured.err


def test_runs_are_isolated_and_resume_checks_source(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(cli.preflight, "check", lambda *args: None)
    def stage(number, module, video, directory, *args):
        (directory / cli.STAGES[number - 1][3]).write_text("{}")
    monkeypatch.setattr(cli, "_run_stage", stage)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"original")
    root = tmp_path / "runs"
    a = cli.run_pipeline(video, runs_root=root, to_stage=3)
    b = cli.run_pipeline(video, runs_root=root, to_stage=1)
    assert a != b
    assert json.loads((a / "run.json").read_text())["project_id"] == json.loads(
        (b / "run.json").read_text())["project_id"]
    cli.run_pipeline(video, 2, 2, root, run_id=a.name)
    assert not (a / "transcript.json").exists()
    video.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="source changed"):
        cli.run_pipeline(video, 2, 2, root, run_id=a.name)
    with pytest.raises(ValueError, match="run-id"):
        cli.run_pipeline(video, 2, 2, root)


def test_model_stages_write_costs_to_their_own_run(tmp_path, monkeypatch):
    from types import SimpleNamespace

    calls = []
    def run(directory, **kwargs):
        calls.append(kwargs["db_path"])
    monkeypatch.setattr(cli, "import_module", lambda name: SimpleNamespace(run=run))
    backends = {name: ("local", None) for name in cli._LLM_STAGE_NAMES.values()}
    for number in range(6, 10):
        cli._run_stage(number, "stage", tmp_path / "v.mp4", tmp_path, "tiny", backends, "local", None)
    assert calls == [tmp_path / "llm_costs.sqlite3"] * 4


def test_preflight_only_checks_requested_stages(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli.preflight.shutil, "which", lambda name: None)
    monkeypatch.setattr(cli.preflight, "load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    providers = {6: "gemini"}
    with pytest.raises(ValueError, match="ffmpeg"):
        cli.preflight.check(1, 1, providers)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        cli.preflight.check(6, 6, providers)
    with pytest.raises(ValueError, match="Kokoro"):
        cli.preflight.check(10, 10, providers)
