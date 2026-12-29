"""Shared pytest fixtures."""

import os
import pathlib

import cv2
import numpy as np
import pytest

from bboy_pose import pose


def write_test_video(
    path: pathlib.Path, num_frames: int, fps: float = 10.0, size: int = 64
) -> pathlib.Path:
    """Writes a small MJPG video whose frame i is filled with gray level i."""
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (size, size)
    )
    assert writer.isOpened(), "OpenCV can't write MJPG video here."
    for i in range(num_frames):
        writer.write(np.full((size, size, 3), i * 10 % 256, dtype=np.uint8))
    writer.release()
    return path


@pytest.fixture
def model_path() -> pathlib.Path:
    """Path to the pose model; skips the test if it isn't available."""
    path = pathlib.Path(
        os.environ.get("BBOY_POSE_MODEL", str(pose.DEFAULT_MODEL_PATH))
    )
    if not path.exists():
        pytest.skip(f"Model not found at {path}.")
    return path
