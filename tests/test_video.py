"""Tests for bboy_pose.video."""

import pytest

from bboy_pose import video
from tests import conftest


def test_probe_reads_properties(tmp_path):
    path = conftest.write_test_video(tmp_path / "clip.avi", 5, fps=10.0)
    info = video.probe(path)
    assert info.fps == pytest.approx(10.0)
    assert (info.width, info.height) == (64, 64)
    assert info.num_frames == 5


def test_iter_frames_yields_all_frames_with_timestamps(tmp_path):
    path = conftest.write_test_video(tmp_path / "clip.avi", 5, fps=10.0)
    frames = list(video.iter_frames(path))
    assert [f.index for f in frames] == [0, 1, 2, 3, 4]
    assert [f.timestamp_ms for f in frames] == [0, 100, 200, 300, 400]
    assert frames[0].image.shape == (64, 64, 3)


def test_iter_frames_applies_stride_and_limit(tmp_path):
    path = conftest.write_test_video(tmp_path / "clip.avi", 10, fps=10.0)
    frames = list(video.iter_frames(path, stride=3, max_frames=3))
    assert [f.index for f in frames] == [0, 3, 6]
    assert [f.timestamp_ms for f in frames] == [0, 300, 600]


@pytest.mark.parametrize("kwargs", [{"stride": 0}, {"max_frames": 0}])
def test_iter_frames_rejects_bad_arguments(tmp_path, kwargs):
    path = conftest.write_test_video(tmp_path / "clip.avi", 2)
    with pytest.raises(ValueError):
        list(video.iter_frames(path, **kwargs))


def test_missing_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        video.probe(tmp_path / "missing.mp4")
    with pytest.raises(FileNotFoundError):
        list(video.iter_frames(tmp_path / "missing.mp4"))
