"""Tests for bboy_pose.pose."""

import pathlib

import numpy as np
import pytest

from bboy_pose import pose


def _pose_at(x: float, y: float, visibility: float = 1.0) -> pose.Pose:
    """Returns a pose with every landmark at the same point."""
    return [
        pose.Landmark(x=x, y=y, z=0.0, visibility=visibility)
    ] * pose.NUM_LANDMARKS


def test_connections_cover_all_landmarks():
    indices = {i for pair in pose.POSE_CONNECTIONS for i in pair}
    assert max(indices) == pose.NUM_LANDMARKS - 1


def test_draw_poses_draws_on_a_copy():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    annotated = pose.draw_poses(image, [_pose_at(0.5, 0.5)])
    assert annotated[50, 50].any()
    assert not image.any()


def test_draw_poses_without_poses_is_unchanged():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    np.testing.assert_array_equal(pose.draw_poses(image, []), image)


def test_draw_poses_skips_low_visibility():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    annotated = pose.draw_poses(
        image, [_pose_at(0.5, 0.5, visibility=0.1)], min_visibility=0.5
    )
    assert not annotated.any()


def test_ensure_model_keeps_existing_file(tmp_path):
    model_path = tmp_path / "model.task"
    model_path.write_bytes(b"existing")
    assert pose.ensure_model(model_path, url="http://unused") == model_path
    assert model_path.read_bytes() == b"existing"


def test_ensure_model_downloads_missing_file(tmp_path, monkeypatch):
    def fake_urlretrieve(url, filename):
        del url
        pathlib.Path(filename).write_bytes(b"downloaded")

    monkeypatch.setattr(pose.urllib.request, "urlretrieve", fake_urlretrieve)
    model_path = tmp_path / "sub" / "model.task"
    pose.ensure_model(model_path, url="http://example.invalid/model.task")
    assert model_path.read_bytes() == b"downloaded"
    assert not (tmp_path / "sub" / "model.task.part").exists()


@pytest.mark.integration
def test_detect_poses_on_blank_image_finds_nobody(model_path):
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    with pose.create_landmarker(model_path) as landmarker:
        assert not pose.detect_poses(image, landmarker)


@pytest.mark.integration
def test_detect_poses_in_video_mode_needs_timestamps(model_path):
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    with pose.create_landmarker(model_path, video=True) as landmarker:
        assert not pose.detect_poses(image, landmarker, timestamp_ms=0)
        assert not pose.detect_poses(image, landmarker, timestamp_ms=33)


def test_landmark_names_match_mediapipe_order():
    assert len(pose.LANDMARK_NAMES) == pose.NUM_LANDMARKS
    assert pose.LANDMARK_NAMES[0] == "nose"
    assert pose.LANDMARK_NAMES[23] == "left_hip"
