"""Per-frame landmark tables: extraction from video and Parquet storage.

A landmark table is long ("tidy") format, one row per detected landmark:

    clip_id, frame, timestamp_ms, person, landmark, landmark_name,
    x, y, z, visibility

Frames where nobody was detected have no rows; the number of frames read is
stored in the file metadata so gaps can be recovered. Long format keeps the
schema fixed when the number of people or landmarks changes, and pivots to a
(frames, landmarks, values) array cheaply when features need it.
"""

import collections.abc
import pathlib

from mediapipe.tasks.python import vision
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from bboy_pose import pose
from bboy_pose import video

# Bump when columns, their meaning or the metadata keys change.
SCHEMA_VERSION = 1

COLUMNS: tuple[str, ...] = (
    "clip_id",
    "frame",
    "timestamp_ms",
    "person",
    "landmark",
    "landmark_name",
    "x",
    "y",
    "z",
    "visibility",
)

_DTYPES = {
    "clip_id": "string",
    "frame": "int32",
    "timestamp_ms": "int64",
    "person": "int8",
    "landmark": "int8",
    "landmark_name": "string",
    "x": "float32",
    "y": "float32",
    "z": "float32",
    "visibility": "float32",
}

_METADATA_PREFIX = "bboy_pose."


def poses_to_records(
    clip_id: str, frame: int, timestamp_ms: int, poses: list[pose.Pose]
) -> list[tuple]:
    """Flattens the poses of one frame into landmark table rows.

    Args:
        clip_id: Identifier of the clip the frame belongs to.
        frame: Index of the frame in the clip.
        timestamp_ms: Frame time in milliseconds.
        poses: Poses detected in the frame, as returned by
            `pose.detect_poses`.

    Returns:
        One tuple per landmark, with values in `COLUMNS` order.
    """
    return [
        (
            clip_id,
            frame,
            timestamp_ms,
            person,
            landmark_id,
            pose.LANDMARK_NAMES[landmark_id],
            landmark.x,
            landmark.y,
            landmark.z,
            landmark.visibility,
        )
        for person, person_pose in enumerate(poses)
        for landmark_id, landmark in enumerate(person_pose)
    ]


def records_to_dataframe(
    records: collections.abc.Iterable[tuple],
) -> pd.DataFrame:
    """Builds a landmark table with the standard columns and dtypes.

    Args:
        records: Rows as produced by `poses_to_records`.

    Returns:
        The landmark table.
    """
    df = pd.DataFrame.from_records(list(records), columns=list(COLUMNS))
    return df.astype(_DTYPES)


def extract_video_landmarks(
    video_path: str | pathlib.Path,
    landmarker: vision.PoseLandmarker,
    clip_id: str | None = None,
    stride: int = 1,
    max_frames: int | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Runs pose detection on every sampled frame of a video.

    Args:
        video_path: Path to a video file that OpenCV can decode.
        landmarker: A landmarker created with `pose.create_landmarker(...,
            video=True)`. Use a fresh one per video, since it tracks state
            across frames.
        clip_id: Identifier stored in every row; defaults to the file stem.
        stride: Process every `stride`-th frame.
        max_frames: Stop after this many processed frames; no limit if None.

    Returns:
        The landmark table and metadata describing how it was made.
    """
    video_path = pathlib.Path(video_path)
    clip_id = clip_id or video_path.stem
    info = video.probe(video_path)
    records = []
    frames_read = 0
    frames_with_pose = 0
    for frame in video.iter_frames(
        video_path, stride=stride, max_frames=max_frames
    ):
        poses = pose.detect_poses(
            frame.image, landmarker, timestamp_ms=frame.timestamp_ms
        )
        records.extend(
            poses_to_records(clip_id, frame.index, frame.timestamp_ms, poses)
        )
        frames_read += 1
        frames_with_pose += bool(poses)
    metadata = {
        "clip_id": clip_id,
        "source_name": video_path.name,
        "fps": f"{info.fps:g}",
        "width": str(info.width),
        "height": str(info.height),
        "stride": str(stride),
        "frames_read": str(frames_read),
        "frames_with_pose": str(frames_with_pose),
        "backend": "mediapipe_pose_landmarker",
    }
    return records_to_dataframe(records), metadata


def write_parquet(
    df: pd.DataFrame,
    path: str | pathlib.Path,
    metadata: dict[str, str] | None = None,
) -> None:
    """Writes a landmark table to Parquet with its metadata.

    Args:
        df: Landmark table with the standard columns.
        path: Output file path; parent directories are created.
        metadata: Extra string metadata to store with the file. The schema
            version is always added.

    Raises:
        ValueError: If `df` doesn't have exactly the standard columns.
    """
    if tuple(df.columns) != COLUMNS:
        raise ValueError(
            f"Expected columns {COLUMNS}, got {tuple(df.columns)}."
        )
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    all_metadata = dict(metadata or {})
    all_metadata["schema_version"] = str(SCHEMA_VERSION)
    existing = table.schema.metadata or {}
    table = table.replace_schema_metadata(
        {
            **existing,
            **{
                f"{_METADATA_PREFIX}{key}".encode(): value.encode()
                for key, value in all_metadata.items()
            },
        }
    )
    pq.write_table(table, path)


def read_parquet(
    path: str | pathlib.Path,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Reads a landmark table written by `write_parquet`.

    Args:
        path: Parquet file path.

    Returns:
        The landmark table and its metadata.

    Raises:
        ValueError: If the file has a different schema version.
    """
    table = pq.read_table(path)
    raw = table.schema.metadata or {}
    metadata = {
        key.decode()[len(_METADATA_PREFIX) :]: value.decode()
        for key, value in raw.items()
        if key.decode().startswith(_METADATA_PREFIX)
    }
    version = metadata.get("schema_version")
    if version != str(SCHEMA_VERSION):
        raise ValueError(
            f"Unsupported landmark table schema version {version!r}; "
            f"expected {SCHEMA_VERSION}."
        )
    return table.to_pandas().astype(_DTYPES), metadata
