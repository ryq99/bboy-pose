"""Video decoding with frame timestamps."""

import collections.abc
import dataclasses
import pathlib

import cv2
import numpy as np

# Used when a container doesn't report a usable frame rate.
DEFAULT_FPS = 30.0


@dataclasses.dataclass(frozen=True)
class VideoInfo:
    """Basic properties of a video file.

    Attributes:
        fps: Frames per second; `DEFAULT_FPS` if the file doesn't report one.
        num_frames: Frame count reported by the container. Some containers
            report an estimate, so the number of frames actually decoded can
            differ.
        width: Frame width in pixels.
        height: Frame height in pixels.
    """

    fps: float
    num_frames: int
    width: int
    height: int


@dataclasses.dataclass(frozen=True)
class Frame:
    """One decoded video frame.

    Attributes:
        index: Zero-based position of the frame in the video.
        timestamp_ms: Frame time in milliseconds, derived from the index and
            the frame rate. Strictly increasing across frames.
        image: BGR image array of shape (height, width, 3).
    """

    index: int
    timestamp_ms: int
    image: np.ndarray


def _open(path: str | pathlib.Path) -> cv2.VideoCapture:
    """Opens a video file, raising if OpenCV can't read it."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise FileNotFoundError(f"Could not open video: {path}")
    return capture


def _info(capture: cv2.VideoCapture) -> VideoInfo:
    fps = capture.get(cv2.CAP_PROP_FPS)
    return VideoInfo(
        fps=fps if fps and fps > 0 else DEFAULT_FPS,
        num_frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )


def probe(path: str | pathlib.Path) -> VideoInfo:
    """Reads a video's properties without decoding its frames.

    Args:
        path: Path to a video file that OpenCV can decode.

    Returns:
        The video's properties.

    Raises:
        FileNotFoundError: If the file is missing or can't be opened.
    """
    capture = _open(path)
    try:
        return _info(capture)
    finally:
        capture.release()


def iter_frames(
    path: str | pathlib.Path,
    stride: int = 1,
    max_frames: int | None = None,
) -> collections.abc.Iterator[Frame]:
    """Yields frames of a video in order.

    Args:
        path: Path to a video file that OpenCV can decode.
        stride: Yield every `stride`-th frame, starting with the first. Skipped
            frames are still decoded, since most codecs can't seek cheaply.
        max_frames: Stop after yielding this many frames; no limit if None.

    Yields:
        Decoded frames with their original indices and timestamps.

    Raises:
        FileNotFoundError: If the file is missing or can't be opened.
        ValueError: If `stride` or `max_frames` is not positive.
    """
    if stride < 1:
        raise ValueError(f"stride must be at least 1, got {stride}.")
    if max_frames is not None and max_frames < 1:
        raise ValueError(f"max_frames must be at least 1, got {max_frames}.")
    capture = _open(path)
    try:
        fps = _info(capture).fps
        index = 0
        yielded = 0
        last_timestamp_ms = -1
        while max_frames is None or yielded < max_frames:
            ok, image = capture.read()
            if not ok:
                break
            if index % stride == 0:
                # Max with the previous value keeps timestamps strictly
                # increasing, which MediaPipe's VIDEO mode requires.
                timestamp_ms = max(
                    round(index * 1000 / fps), last_timestamp_ms + 1
                )
                yield Frame(index=index, timestamp_ms=timestamp_ms, image=image)
                last_timestamp_ms = timestamp_ms
                yielded += 1
            index += 1
    finally:
        capture.release()
