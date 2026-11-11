"""Image loading for figure consumers."""

from PIL import Image


def read_figure(image_path):
    """Decode an image into an independent RGB image and close its source file."""
    with Image.open(image_path) as image:
        return image.convert("RGB")
