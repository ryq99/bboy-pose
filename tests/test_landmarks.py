"""Tests for bboy_pose.landmarks."""

import pyarrow.parquet as pq
import pytest

from bboy_pose import landmarks
from bboy_pose import pose
from tests import conftest


def _pose(offset: float) -> pose.Pose:
    return [
        pose.Landmark(x=offset + i / 100, y=0.5, z=0.0, visibility=0.9)
        for i in range(pose.NUM_LANDMARKS)
    ]


def test_poses_to_records_flattens_people_and_landmarks():
    records = landmarks.poses_to_records(
        "clip", 7, 700, [_pose(0.1), _pose(0.2)]
    )
    assert len(records) == 2 * pose.NUM_LANDMARKS
    first = dict(zip(landmarks.COLUMNS, records[0]))
    assert first["clip_id"] == "clip"
    assert (first["frame"], first["timestamp_ms"]) == (7, 700)
    assert (first["person"], first["landmark"]) == (0, 0)
    assert first["landmark_name"] == "nose"
    last = dict(zip(landmarks.COLUMNS, records[-1]))
    assert (last["person"], last["landmark"]) == (1, 32)


def test_records_to_dataframe_has_schema_even_when_empty():
    df = landmarks.records_to_dataframe([])
    assert tuple(df.columns) == landmarks.COLUMNS
    assert str(df["x"].dtype) == "float32"
    assert df.empty


def test_parquet_round_trip_keeps_rows_and_metadata(tmp_path):
    df = landmarks.records_to_dataframe(
        landmarks.poses_to_records("clip", 0, 0, [_pose(0.1)])
    )
    path = tmp_path / "out" / "clip.parquet"
    landmarks.write_parquet(df, path, {"fps": "30"})
    read_df, metadata = landmarks.read_parquet(path)
    assert read_df.equals(df)
    assert metadata["fps"] == "30"
    assert metadata["schema_version"] == str(landmarks.SCHEMA_VERSION)


def test_read_parquet_rejects_other_schema_versions(tmp_path):
    df = landmarks.records_to_dataframe([])
    path = tmp_path / "clip.parquet"
    landmarks.write_parquet(df, path)
    table = pq.read_table(path)
    meta = dict(table.schema.metadata)
    meta[b"bboy_pose.schema_version"] = b"999"
    pq.write_table(table.replace_schema_metadata(meta), path)
    with pytest.raises(ValueError, match="schema version"):
        landmarks.read_parquet(path)


def test_write_parquet_rejects_wrong_columns(tmp_path):
    df = landmarks.records_to_dataframe([]).drop(columns=["z"])
    with pytest.raises(ValueError):
        landmarks.write_parquet(df, tmp_path / "bad.parquet")


class _FakeLandmarker:
    """Stands in for a landmarker; records the timestamps it is called with."""

    def __init__(self):
        self.timestamps = []


def test_extract_video_landmarks_with_fake_detector(tmp_path, monkeypatch):
    path = conftest.write_test_video(tmp_path / "clip.avi", 4, fps=10.0)
    fake = _FakeLandmarker()

    def fake_detect(image, landmarker, timestamp_ms=None):
        del image
        landmarker.timestamps.append(timestamp_ms)
        return [_pose(0.1)] if timestamp_ms % 200 == 0 else []

    monkeypatch.setattr(landmarks.pose, "detect_poses", fake_detect)
    df, metadata = landmarks.extract_video_landmarks(path, fake)
    assert fake.timestamps == [0, 100, 200, 300]
    assert sorted(df["frame"].unique()) == [0, 2]
    assert len(df) == 2 * pose.NUM_LANDMARKS
    assert (df["clip_id"] == "clip").all()
    assert metadata["frames_read"] == "4"
    assert metadata["frames_with_pose"] == "2"
    assert metadata["source_name"] == "clip.avi"


@pytest.mark.integration
def test_extract_video_landmarks_runs_real_model(tmp_path, model_path):
    path = conftest.write_test_video(tmp_path / "blank.avi", 3, size=128)
    with pose.create_landmarker(model_path, video=True) as landmarker:
        df, metadata = landmarks.extract_video_landmarks(path, landmarker)
    assert df.empty
    assert metadata["frames_read"] == "3"
