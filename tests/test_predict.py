"""Tests for the predict.py command-line interface."""

import pathlib

import predict


def test_parse_args_defaults():
    args = predict.parse_args(["a.png", "b.jpg"])
    assert args.images == [pathlib.Path("a.png"), pathlib.Path("b.jpg")]
    assert args.output_dir == pathlib.Path("data/outputs")
    assert (args.max_width, args.max_height) == (960, 960)
    assert not args.show


def test_output_path_uses_png_stem():
    path = predict.output_path(
        pathlib.Path("data/inputs/airbaby-roxrite.jpg"), pathlib.Path("out")
    )
    assert path == pathlib.Path("out/airbaby-roxrite.png")
