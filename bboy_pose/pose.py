"""Pose landmark extraction and drawing with MediaPipe Pose Landmarker."""

import dataclasses
import pathlib
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options as base_options_lib
import numpy as np

# The "full" model matches the legacy Pose solution's model_complexity=1.
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
DEFAULT_MODEL_PATH = pathlib.Path("models/pose_landmarker_full.task")

# Pairs of landmark indices that form the BlazePose skeleton.
POSE_CONNECTIONS: tuple[tuple[int, int], ...] = tuple(
    (c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS
)
NUM_LANDMARKS = 33
# Lowercase landmark names indexed by landmark id, e.g. LANDMARK_NAMES[0] is
# "nose".
LANDMARK_NAMES: tuple[str, ...] = tuple(
    lm.name.lower() for lm in sorted(vision.PoseLandmark, key=lambda m: m.value)
)


@dataclasses.dataclass(frozen=True)
class Landmark:
    """One body landmark in normalized image coordinates.

    Attributes:
        x: Horizontal position, 0 at the left edge and 1 at the right edge.
        y: Vertical position, 0 at the top edge and 1 at the bottom edge.
        z: Depth relative to the hips; smaller is closer to the camera.
        visibility: Model's likelihood, in [0, 1], that the landmark is
            visible and not occluded.
    """

    x: float
    y: float
    z: float
    visibility: float


Pose = list[Landmark]


def ensure_model(
    model_path: str | pathlib.Path = DEFAULT_MODEL_PATH,
    url: str = MODEL_URL,
) -> pathlib.Path:
    """Downloads the pose model if it isn't already on disk.

    Args:
        model_path: Where the `.task` model file should live.
        url: URL to download the model from when it's missing.

    Returns:
        The path to the model file.
    """
    model_path = pathlib.Path(model_path)
    if model_path.exists():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = model_path.with_name(model_path.name + ".part")
    urllib.request.urlretrieve(url, partial_path)
    partial_path.replace(model_path)
    return model_path


def create_landmarker(
    model_path: str | pathlib.Path,
    num_poses: int = 1,
    min_detection_confidence: float = 0.5,
    video: bool = False,
) -> vision.PoseLandmarker:
    """Creates a Pose Landmarker.

    Args:
        model_path: Path to a Pose Landmarker `.task` model file.
        num_poses: Maximum number of people to detect per image.
        min_detection_confidence: Minimum score for a person detection.
        video: If true, the landmarker runs in VIDEO mode: it tracks people
            from frame to frame instead of detecting them from scratch, and
            each call needs a strictly increasing timestamp.

    Returns:
        A landmarker in IMAGE or VIDEO mode. Use it as a context manager or
        call `close()` when done.
    """
    options = vision.PoseLandmarkerOptions(
        base_options=base_options_lib.BaseOptions(
            model_asset_path=str(model_path)
        ),
        running_mode=(
            vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
        ),
        num_poses=num_poses,
        min_pose_detection_confidence=min_detection_confidence,
    )
    return vision.PoseLandmarker.create_from_options(options)


def detect_poses(
    image_bgr: np.ndarray,
    landmarker: vision.PoseLandmarker,
    timestamp_ms: int | None = None,
) -> list[Pose]:
    """Detects body poses in one image or video frame.

    Args:
        image_bgr: BGR image array of shape (height, width, 3).
        landmarker: A landmarker from `create_landmarker`.
        timestamp_ms: Frame time in milliseconds. Required if and only if
            the landmarker was created with `video=True`.

    Returns:
        One list of 33 landmarks per detected person; empty if nobody was
        found.
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    if timestamp_ms is None:
        result = landmarker.detect(mp_image)
    else:
        result = landmarker.detect_for_video(mp_image, timestamp_ms)
    return [
        [
            Landmark(
                x=lm.x,
                y=lm.y,
                z=lm.z,
                visibility=lm.visibility if lm.visibility is not None else 0.0,
            )
            for lm in pose
        ]
        for pose in result.pose_landmarks
    ]


def draw_poses(
    image_bgr: np.ndarray,
    poses: list[Pose],
    line_thickness: int = 3,
    point_radius: int = 4,
    min_visibility: float = 0.0,
) -> np.ndarray:
    """Draws pose skeletons on a copy of an image.

    Args:
        image_bgr: BGR image array; it isn't modified.
        poses: Poses from `detect_poses`.
        line_thickness: Thickness in pixels of skeleton lines.
        point_radius: Radius in pixels of landmark points.
        min_visibility: Landmarks below this visibility aren't drawn, nor are
            the lines that touch them.

    Returns:
        The annotated image.
    """
    annotated = image_bgr.copy()
    height, width = annotated.shape[:2]

    def to_pixel(landmark: Landmark) -> tuple[int, int]:
        return round(landmark.x * width), round(landmark.y * height)

    for pose in poses:
        visible = [lm.visibility >= min_visibility for lm in pose]
        for start, end in POSE_CONNECTIONS:
            if start < len(pose) and end < len(pose):
                if visible[start] and visible[end]:
                    cv2.line(
                        annotated,
                        to_pixel(pose[start]),
                        to_pixel(pose[end]),
                        color=(255, 255, 255),
                        thickness=line_thickness,
                    )
        for landmark, is_visible in zip(pose, visible):
            if is_visible:
                cv2.circle(
                    annotated,
                    to_pixel(landmark),
                    point_radius,
                    color=(0, 0, 255),
                    thickness=-1,
                )
    return annotated
