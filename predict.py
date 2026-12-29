"""Detects poses in images and saves annotated copies.

Example:

    python predict.py data/inputs/airbaby-roxrite.png --output_dir data/outputs
"""

import argparse
import pathlib
from collections.abc import Sequence

import cv2

from bboy_pose import image_utils
from bboy_pose import pose


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses command-line arguments.

    Args:
        argv: Arguments without the program name; defaults to `sys.argv`.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "images", nargs="+", type=pathlib.Path, help="Input image paths."
    )
    parser.add_argument(
        "--output_dir",
        type=pathlib.Path,
        default=pathlib.Path("data/outputs"),
        help="Directory for annotated images.",
    )
    parser.add_argument(
        "--model_path",
        type=pathlib.Path,
        default=pose.DEFAULT_MODEL_PATH,
        help="Pose Landmarker model; downloaded here if missing.",
    )
    parser.add_argument("--max_width", type=int, default=960)
    parser.add_argument("--max_height", type=int, default=960)
    parser.add_argument("--line_thickness", type=int, default=3)
    parser.add_argument("--min_detection_confidence", type=float, default=0.5)
    parser.add_argument(
        "--show", action="store_true", help="Display each annotated image."
    )
    return parser.parse_args(argv)


def output_path(
    image_path: pathlib.Path, output_dir: pathlib.Path
) -> pathlib.Path:
    """Returns where the annotated copy of an image is written."""
    return output_dir / f"{image_path.stem}.png"


def main(argv: Sequence[str] | None = None) -> None:
    """Runs pose detection on every input image.

    Args:
        argv: Arguments without the program name; defaults to `sys.argv`.
    """
    args = parse_args(argv)
    model_path = pose.ensure_model(args.model_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with pose.create_landmarker(
        model_path, min_detection_confidence=args.min_detection_confidence
    ) as landmarker:
        for image_path in args.images:
            image = image_utils.read_image(image_path)
            poses = pose.detect_poses(image, landmarker)
            annotated = pose.draw_poses(
                image, poses, line_thickness=args.line_thickness
            )
            annotated = image_utils.resize_to_fit(
                annotated, args.max_width, args.max_height
            )
            out_path = output_path(image_path, args.output_dir)
            cv2.imwrite(str(out_path), annotated)
            print(f"{image_path}: {len(poses)} pose(s) -> {out_path}")
            if args.show:
                image_utils.show_image(annotated)


if __name__ == "__main__":
    main()
