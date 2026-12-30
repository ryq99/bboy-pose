"""Tests for bboy_pose.features."""

import numpy as np
import pytest

from bboy_pose import features
from bboy_pose import pose

# A symmetric upright stick figure in normalized image coordinates (y down):
# arms straight out to the sides, legs straight down.
_STANDING = {
    "nose": (0.50, 0.15),
    "left_ear": (0.53, 0.15),
    "right_ear": (0.47, 0.15),
    "left_shoulder": (0.60, 0.30),
    "right_shoulder": (0.40, 0.30),
    "left_elbow": (0.75, 0.30),
    "right_elbow": (0.25, 0.30),
    "left_wrist": (0.90, 0.30),
    "right_wrist": (0.10, 0.30),
    "left_index": (0.95, 0.30),
    "right_index": (0.05, 0.30),
    "left_pinky": (0.95, 0.31),
    "right_pinky": (0.05, 0.31),
    "left_hip": (0.55, 0.60),
    "right_hip": (0.45, 0.60),
    "left_knee": (0.55, 0.75),
    "right_knee": (0.45, 0.75),
    "left_ankle": (0.55, 0.90),
    "right_ankle": (0.45, 0.90),
    "left_heel": (0.55, 0.92),
    "right_heel": (0.45, 0.92),
    "left_foot_index": (0.58, 0.93),
    "right_foot_index": (0.42, 0.93),
}


def _standing() -> np.ndarray:
    # Landmarks not listed sit on the midline, keeping the figure symmetric.
    points = np.full((pose.NUM_LANDMARKS, 2), 0.5)
    for name, xy in _STANDING.items():
        points[features.landmark_index(name)] = xy
    return points


def _rotate(points: np.ndarray, degrees: float) -> np.ndarray:
    """Rotates points clockwise on screen around (0.5, 0.5)."""
    theta = np.radians(degrees)
    # Clockwise on screen with y down is the standard rotation matrix.
    rotation = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )
    return (points - 0.5) @ rotation.T + 0.5


def test_joint_angles_of_standing_figure():
    points = _standing()
    assert features.joint_angle(
        points, "left_hip", "left_knee", "left_ankle"
    ) == pytest.approx(180.0)
    assert features.joint_angle(
        points, *features.JOINT_ANGLES["left_elbow"]
    ) == pytest.approx(180.0)
    # Arm straight out, trunk straight down: shoulder angle near 90.
    angle = features.joint_angle(
        points, *features.JOINT_ANGLES["left_shoulder"]
    )
    assert 80.0 < angle < 100.0


def test_joint_angle_of_bent_knee():
    points = _standing()
    points[features.landmark_index("left_ankle")] = (0.70, 0.75)
    assert features.joint_angle(
        points, "left_hip", "left_knee", "left_ankle"
    ) == pytest.approx(90.0)


@pytest.mark.parametrize("rotation", [0.0, 45.0, 90.0, 180.0, -90.0])
def test_torso_angle_follows_rotation(rotation):
    points = _rotate(_standing(), rotation)
    expected = 180.0 if rotation == 180.0 else rotation
    assert features.torso_angle(points) == pytest.approx(expected, abs=1e-6)


def test_is_inverted():
    upright = _standing()
    inverted = _rotate(upright, 180.0)
    sideways = _rotate(upright, 80.0)
    flags = features.is_inverted(np.stack([upright, inverted, sideways]))
    assert flags.tolist() == [False, True, False]


def test_segment_angle_directions():
    points = _standing()
    assert features.segment_angle(
        points, "right_shoulder", "left_shoulder"
    ) == pytest.approx(90.0)
    assert features.segment_angle(
        points, "left_hip", "left_knee"
    ) == pytest.approx(180.0)


def test_normalize_centers_and_scales():
    points = _standing()
    far_away = (points - 0.5) * 0.25 + 0.5  # same pose, 4x smaller
    np.testing.assert_allclose(
        features.normalize(points), features.normalize(far_away), atol=1e-9
    )
    normalized = features.normalize(points)
    assert features.torso_length(normalized) == pytest.approx(1.0)


def test_center_of_mass_of_symmetric_figure_is_on_midline():
    com = features.center_of_mass(_standing())
    assert com[0] == pytest.approx(0.5)
    # Between the shoulders and the knees, near the hips.
    assert 0.40 < com[1] < 0.65


def test_center_of_mass_weights_sum_to_one():
    points = np.zeros((pose.NUM_LANDMARKS, 2))
    points[:, 0] = 1.0  # every landmark at x == 1
    assert features.center_of_mass(points)[0] == pytest.approx(1.0)


def test_nan_landmark_propagates():
    points = _standing()
    points[features.landmark_index("left_knee")] = np.nan
    assert np.isnan(
        features.joint_angle(points, "left_hip", "left_knee", "left_ankle")
    )
    assert not np.isnan(features.torso_angle(points))


def test_time_derivative_handles_uneven_spacing():
    timestamps_ms = np.array([0, 100, 300, 400])
    values = 2.0 * timestamps_ms / 1000.0  # 2 units per second
    np.testing.assert_allclose(
        features.time_derivative(values, timestamps_ms), 2.0
    )


@pytest.mark.parametrize(
    "values, timestamps_ms",
    [
        (np.zeros(3), np.array([0, 100])),
        (np.zeros(1), np.array([0])),
        (np.zeros(3), np.array([0, 100, 100])),
    ],
)
def test_time_derivative_rejects_bad_input(values, timestamps_ms):
    with pytest.raises(ValueError):
        features.time_derivative(values, timestamps_ms)


def test_compute_features_shapes():
    points = np.stack([_standing(), _rotate(_standing(), 180.0)])
    result = features.compute_features(points)
    assert set(result) >= {"left_knee_angle", "torso_angle", "com_x", "com_y"}
    assert all(value.shape == (2,) for value in result.values())
    assert result["is_inverted"].tolist() == [False, True]


def test_bad_shape_raises():
    with pytest.raises(ValueError):
        features.torso_angle(np.zeros((10, 2)))
    with pytest.raises(ValueError):
        features.torso_angle(np.zeros((pose.NUM_LANDMARKS, 4)))


def test_to_pixels_scales_x_and_z_by_width_and_y_by_height():
    points = np.full((pose.NUM_LANDMARKS, 3), 0.5)
    pixels = features.to_pixels(points, width=200, height=100)
    np.testing.assert_allclose(pixels[0], [100.0, 50.0, 100.0])


def test_angles_in_pixels_differ_from_normalized_on_wide_frames():
    # 45 degrees on screen in a 2:1 frame reads as about 27 in normalized units.
    points = np.full((pose.NUM_LANDMARKS, 2), 0.5)
    points[features.landmark_index("left_hip")] = (0.5, 0.5)
    points[features.landmark_index("left_shoulder")] = (0.55, 0.4)
    assert features.segment_angle(
        points, "left_hip", "left_shoulder"
    ) == pytest.approx(26.565, abs=1e-3)
    pixels = features.to_pixels(points, width=200, height=100)
    assert features.segment_angle(
        pixels, "left_hip", "left_shoulder"
    ) == pytest.approx(45.0)
