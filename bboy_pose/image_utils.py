"""Image loading, resizing and display helpers."""

import pathlib

import cv2
import numpy as np


def read_image(path: str | pathlib.Path) -> np.ndarray:
    """Reads an image from disk.

    Args:
        path: Path to an image file that OpenCV can decode.

    Returns:
        The image as a BGR array of shape (height, width, 3).

    Raises:
        FileNotFoundError: If the file is missing or can't be decoded.
    """
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def resize_to_fit(
    image: np.ndarray, max_width: int, max_height: int
) -> np.ndarray:
    """Resizes an image to fit a box while keeping its aspect ratio.

    The image is scaled up or down so that it touches the box on at least
    one side and fits inside it on the other.

    Args:
        image: Image array of shape (height, width) or (height, width, c).
        max_width: Width of the bounding box in pixels.
        max_height: Height of the bounding box in pixels.

    Returns:
        The resized image.

    Raises:
        ValueError: If the box or the image has a non-positive side.
    """
    if max_width <= 0 or max_height <= 0:
        raise ValueError(f"Box must be positive, got {max_width}x{max_height}.")
    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError(f"Image must be non-empty, got {width}x{height}.")
    scale = min(max_width / width, max_height / height)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, new_size)


def show_image(image: np.ndarray) -> None:
    """Displays a BGR image with matplotlib.

    Args:
        image: BGR image array.
    """
    # Imported lazily so headless runs never need a display backend.
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel

    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.show()
