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
