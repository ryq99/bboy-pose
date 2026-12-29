"""Extracts per-frame pose landmarks from a video into a Parquet table.

Example:

    python extract_landmarks.py data/inputs/windmill.mp4
"""

import argparse
import pathlib
from collections.abc import Sequence

from bboy_pose import landmarks
from bboy_pose import pose


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses command-line arguments.

    Args:
        argv: Arguments without the program name; defaults to `sys.argv`.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=pathlib.Path, help="Input video path.")
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Output Parquet path; defaults to data/landmarks/<stem>.parquet.",
    )
    parser.add_argument(
        "--model_path",
        type=pathlib.Path,
        default=pose.DEFAULT_MODEL_PATH,
        help="Pose Landmarker model; downloaded here if missing.",
    )
    parser.add_argument(
        "--clip_id", default=None, help="Clip id; defaults to the file stem."
    )
    parser.add_argument(
        "--stride", type=int, default=1, help="Process every n-th frame."
    )
    parser.add_argument(
        "--max_frames", type=int, default=None, help="Stop after n frames."
    )
    parser.add_argument("--num_poses", type=int, default=1)
    parser.add_argument("--min_detection_confidence", type=float, default=0.5)
    return parser.parse_args(argv)


def default_output_path(video_path: pathlib.Path) -> pathlib.Path:
    """Returns the default Parquet path for a video."""
    return pathlib.Path("data/landmarks") / f"{video_path.stem}.parquet"


def main(argv: Sequence[str] | None = None) -> None:
    """Extracts landmarks from one video and writes them to Parquet.

    Args:
        argv: Arguments without the program name; defaults to `sys.argv`.
    """
    args = parse_args(argv)
    output = args.output or default_output_path(args.video)
    model_path = pose.ensure_model(args.model_path)
    with pose.create_landmarker(
        model_path,
        num_poses=args.num_poses,
        min_detection_confidence=args.min_detection_confidence,
        video=True,
    ) as landmarker:
        df, metadata = landmarks.extract_video_landmarks(
            args.video,
            landmarker,
            clip_id=args.clip_id,
            stride=args.stride,
            max_frames=args.max_frames,
        )
    landmarks.write_parquet(df, output, metadata)
    frames_read = int(metadata["frames_read"])
    frames_with_pose = int(metadata["frames_with_pose"])
    rate = frames_with_pose / frames_read if frames_read else 0.0
    print(
        f"{args.video}: {frames_with_pose}/{frames_read} frames with a pose "
        f"({rate:.0%}), {len(df)} rows -> {output}"
    )


if __name__ == "__main__":
    main()
