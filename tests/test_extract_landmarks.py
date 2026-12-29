"""Tests for the extract_landmarks.py command-line interface."""

import pathlib

import extract_landmarks


def test_parse_args_defaults():
    args = extract_landmarks.parse_args(["clip.mp4"])
    assert args.video == pathlib.Path("clip.mp4")
    assert args.output is None
    assert (args.stride, args.max_frames, args.num_poses) == (1, None, 1)


def test_default_output_path():
    path = extract_landmarks.default_output_path(
        pathlib.Path("data/inputs/windmill.mp4")
    )
    assert path == pathlib.Path("data/landmarks/windmill.parquet")
