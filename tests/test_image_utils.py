"""Tests for bboy_pose.image_utils."""

import cv2
import numpy as np
import pytest

from bboy_pose import image_utils


@pytest.mark.parametrize(
    "shape, box, expected",
    [
        ((480, 640, 3), (960, 960), (720, 960)),  # landscape, upscaled
        ((1920, 1080, 3), (960, 960), (960, 540)),  # portrait, downscaled
        ((500, 500, 3), (960, 960), (960, 960)),  # square
        ((1000, 1000, 3), (400, 200), (200, 200)),  # height is the limit
    ],
)
def test_resize_to_fit_keeps_aspect_ratio(shape, box, expected):
    image = np.zeros(shape, dtype=np.uint8)
    resized = image_utils.resize_to_fit(image, *box)
    assert resized.shape[:2] == expected


def test_resize_to_fit_rejects_empty_box():
    with pytest.raises(ValueError):
        image_utils.resize_to_fit(np.zeros((10, 10, 3), np.uint8), 0, 10)


def test_read_image_round_trips(tmp_path):
    image = np.full((8, 12, 3), 128, dtype=np.uint8)
    path = tmp_path / "img.png"
    cv2.imwrite(str(path), image)
    np.testing.assert_array_equal(image_utils.read_image(path), image)


def test_read_image_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        image_utils.read_image(tmp_path / "missing.png")
