"""Body features computed from pose landmarks.

All functions take landmark coordinates as an array of shape
(..., NUM_LANDMARKS, D), where the leading axes are usually frames and D is 2
(x, y) or 3 (x, y, z). x grows to the right and y grows downward, as in image
coordinates. Missing landmarks should be NaN; NaN propagates to every feature
that uses them.

MediaPipe's normalized coordinates divide x by the image width and y by its
height, so on a non-square frame they stretch the body and skew every angle.
Convert them with `to_pixels` before computing features.

Angles are in degrees. These features feed the freeze detector, rotation
counter and move classifier (README questions Q1 to Q5 and Q8).
"""

from mediapipe.tasks.python import vision
import numpy as np

from bboy_pose import pose

# Lowercase landmark name, e.g. "left_knee" -> MediaPipe landmark index.
_INDEX = {lm.name.lower(): lm.value for lm in vision.PoseLandmark}

# Joint angle name -> (proximal landmark, joint landmark, distal landmark).
JOINT_ANGLES: dict[str, tuple[str, str, str]] = {
    "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"),
    "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
    "left_shoulder": ("left_elbow", "left_shoulder", "left_hip"),
    "right_shoulder": ("right_elbow", "right_shoulder", "right_hip"),
    "left_hip": ("left_shoulder", "left_hip", "left_knee"),
    "right_hip": ("right_shoulder", "right_hip", "right_knee"),
    "left_knee": ("left_hip", "left_knee", "left_ankle"),
    "right_knee": ("right_hip", "right_knee", "right_ankle"),
}

# Body segments for the center of mass: name -> (proximal landmarks, distal
# landmarks, mass fraction of the whole body, CoM position from proximal end
# as a fraction of segment length). Endpoints given as several landmarks use
# their mean. Mass fractions and CoM positions follow Winter, "Biomechanics and
# Motor Control of Human Movement" (2009), Table 4.1, simplified to the
# landmarks MediaPipe provides.
_SEGMENTS: dict[str, tuple[tuple[str, ...], tuple[str, ...], float, float]] = {
    "head": (("left_ear", "right_ear"), ("left_ear", "right_ear"), 0.081, 0.5),
    "trunk": (
        ("left_shoulder", "right_shoulder"),
        ("left_hip", "right_hip"),
        0.497,
        0.5,
    ),
    "left_upper_arm": (("left_shoulder",), ("left_elbow",), 0.028, 0.436),
    "right_upper_arm": (("right_shoulder",), ("right_elbow",), 0.028, 0.436),
    "left_forearm": (("left_elbow",), ("left_wrist",), 0.016, 0.430),
    "right_forearm": (("right_elbow",), ("right_wrist",), 0.016, 0.430),
    "left_hand": (
        ("left_wrist",),
        ("left_index", "left_pinky"),
        0.006,
        0.506,
    ),
    "right_hand": (
        ("right_wrist",),
        ("right_index", "right_pinky"),
        0.006,
        0.506,
    ),
    "left_thigh": (("left_hip",), ("left_knee",), 0.100, 0.433),
    "right_thigh": (("right_hip",), ("right_knee",), 0.100, 0.433),
    "left_shank": (("left_knee",), ("left_ankle",), 0.0465, 0.433),
    "right_shank": (("right_knee",), ("right_ankle",), 0.0465, 0.433),
    "left_foot": (("left_heel",), ("left_foot_index",), 0.0145, 0.5),
    "right_foot": (("right_heel",), ("right_foot_index",), 0.0145, 0.5),
}


def landmark_index(name: str) -> int:
    """Returns the MediaPipe index of a landmark name such as "left_knee".

    Raises:
        KeyError: If the name isn't a MediaPipe pose landmark.
    """
    return _INDEX[name]


def to_pixels(points: np.ndarray, width: int, height: int) -> np.ndarray:
    """Converts MediaPipe normalized landmarks to pixel units.

    MediaPipe scales z roughly like x, so z is multiplied by the width.

    Args:
        points: Normalized landmarks of shape (..., NUM_LANDMARKS, D).
        width: Frame width in pixels.
        height: Frame height in pixels.

    Returns:
        Landmarks in pixels, same shape as `points`.
    """
    points = _check_points(points)
    scale = np.array([width, height, width][: points.shape[-1]], dtype=float)
    return points * scale


def _point(points: np.ndarray, names: tuple[str, ...] | str) -> np.ndarray:
    """Returns one landmark, or the mean of several, for every frame."""
    if isinstance(names, str):
        names = (names,)
    return points[..., [_INDEX[n] for n in names], :].mean(axis=-2)


def _check_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim < 2 or points.shape[-2] != pose.NUM_LANDMARKS:
        raise ValueError(
            f"Expected shape (..., {pose.NUM_LANDMARKS}, D), "
            f"got {points.shape}."
        )
    if points.shape[-1] not in (2, 3):
        raise ValueError(f"Expected D of 2 or 3, got {points.shape[-1]}.")
    return points


def joint_angle(
    points: np.ndarray, proximal: str, joint: str, distal: str
) -> np.ndarray:
    """Returns the angle at a joint between two adjacent segments.

    Args:
        points: Landmarks of shape (..., NUM_LANDMARKS, D).
        proximal: Landmark on the segment closer to the body, e.g. "left_hip".
        joint: Landmark at the joint, e.g. "left_knee".
        distal: Landmark on the far segment, e.g. "left_ankle".

    Returns:
        Angles in [0, 180] of shape (...): 180 is a straight limb.
    """
    points = _check_points(points)
    a = _point(points, proximal) - _point(points, joint)
    b = _point(points, distal) - _point(points, joint)
    cosine = np.sum(a * b, axis=-1) / (
        np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    )
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def segment_angle(points: np.ndarray, start: str, end: str) -> np.ndarray:
    """Returns the image-plane direction from one landmark to another.

    Args:
        points: Landmarks of shape (..., NUM_LANDMARKS, D); only x and y are
            used.
        start: Landmark at the tail of the vector.
        end: Landmark at the head of the vector.

    Returns:
        Angles in (-180, 180] of shape (...), measured clockwise on screen
        from straight up: 0 points up, 90 right, 180 down, -90 left.
    """
    points = _check_points(points)
    vector = _point(points, end)[..., :2] - _point(points, start)[..., :2]
    # Image y grows downward, so "up" is -y.
    return np.degrees(np.arctan2(vector[..., 0], -vector[..., 1]))


def torso_angle(points: np.ndarray) -> np.ndarray:
    """Returns the image-plane tilt of the torso, from mid-hip to mid-shoulder.

    0 is upright, 180 is fully inverted (as in a headspin or handstand freeze)
    and +-90 is horizontal. Unwrapping this over time (`np.unwrap` in radians)
    counts in-plane rotations such as flares seen from the front.

    Args:
        points: Landmarks of shape (..., NUM_LANDMARKS, D).

    Returns:
        Angles in (-180, 180] of shape (...).
    """
    points = _check_points(points)
    hips = _point(points, ("left_hip", "right_hip"))
    shoulders = _point(points, ("left_shoulder", "right_shoulder"))
    vector = shoulders[..., :2] - hips[..., :2]
    return np.degrees(np.arctan2(vector[..., 0], -vector[..., 1]))


def is_inverted(points: np.ndarray, threshold: float = 90.0) -> np.ndarray:
    """Returns whether the torso tilts more than `threshold` from upright.

    Args:
        points: Landmarks of shape (..., NUM_LANDMARKS, D).
        threshold: Tilt in degrees beyond which the body counts as inverted.

    Returns:
        Booleans of shape (...).
    """
    return np.abs(torso_angle(points)) > threshold


def torso_length(points: np.ndarray) -> np.ndarray:
    """Returns the distance from mid-hip to mid-shoulder, shape (...)."""
    points = _check_points(points)
    hips = _point(points, ("left_hip", "right_hip"))
    shoulders = _point(points, ("left_shoulder", "right_shoulder"))
    return np.linalg.norm(shoulders - hips, axis=-1)


def normalize(points: np.ndarray) -> np.ndarray:
    """Centers landmarks on the mid-hip and scales them by torso length.

    Normalized coordinates don't change with camera distance or image size,
    so features from different clips can be compared.

    Args:
        points: Landmarks of shape (..., NUM_LANDMARKS, D).

    Returns:
        Normalized landmarks of the same shape.
    """
    points = _check_points(points)
    hips = _point(points, ("left_hip", "right_hip"))[..., np.newaxis, :]
    scale = torso_length(points)[..., np.newaxis, np.newaxis]
    return (points - hips) / scale


def center_of_mass(points: np.ndarray) -> np.ndarray:
    """Estimates the whole-body center of mass from segment weights.

    This is an approximation: segment endpoints are MediaPipe landmarks, not
    joint centers, and the weights are population averages.

    Args:
        points: Landmarks of shape (..., NUM_LANDMARKS, D).

    Returns:
        Center of mass of shape (..., D), in the same units as `points`.
    """
    points = _check_points(points)
    total = np.zeros(points.shape[:-2] + points.shape[-1:])
    for proximal, distal, mass, com_ratio in _SEGMENTS.values():
        start = _point(points, proximal)
        end = _point(points, distal)
        total += mass * (start + com_ratio * (end - start))
    return total


def time_derivative(
    values: np.ndarray, timestamps_ms: np.ndarray
) -> np.ndarray:
    """Returns the per-second rate of change along the first (time) axis.

    Uses central differences inside the series and one-sided differences at
    its ends, so uneven frame spacing (for example after dropping frames) is
    handled correctly.

    Args:
        values: Array of shape (T, ...) with T >= 2.
        timestamps_ms: Strictly increasing times of shape (T,).

    Returns:
        Rates of change per second, same shape as `values`.

    Raises:
        ValueError: If shapes disagree, T < 2 or times don't increase.
    """
    values = np.asarray(values, dtype=np.float64)
    seconds = np.asarray(timestamps_ms, dtype=np.float64) / 1000.0
    if seconds.ndim != 1 or len(seconds) != len(values):
        raise ValueError(
            "timestamps_ms must be 1-D and match values in length."
        )
    if len(seconds) < 2:
        raise ValueError("Need at least two time steps.")
    if np.any(np.diff(seconds) <= 0):
        raise ValueError("timestamps_ms must be strictly increasing.")
    return np.gradient(values, seconds, axis=0)


def compute_features(points: np.ndarray) -> dict[str, np.ndarray]:
    """Computes the standard per-frame features.

    Args:
        points: Landmarks of shape (T, NUM_LANDMARKS, D).

    Returns:
        Feature name -> array of shape (T,): one entry per joint angle in
        `JOINT_ANGLES` (suffixed "_angle"), "torso_angle", "is_inverted",
        "torso_length", and "com_x" and "com_y" in torso lengths from the
        mid-hip.
    """
    points = _check_points(points)
    features = {
        f"{name}_angle": joint_angle(points, *triple)
        for name, triple in JOINT_ANGLES.items()
    }
    features["torso_angle"] = torso_angle(points)
    features["is_inverted"] = is_inverted(points)
    features["torso_length"] = torso_length(points)
    com = center_of_mass(normalize(points))
    features["com_x"] = com[..., 0]
    features["com_y"] = com[..., 1]
    return features
