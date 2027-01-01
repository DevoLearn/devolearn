import numpy as np
import pytest
from PIL import Image

from devolearn.base_inference_engine import InferenceEngine


def _make_images():
    """Returns an 8-bit gradient and the same image in 16 bits."""
    image = np.tile(np.arange(256, dtype=np.uint8), (8, 1))
    return image, image.astype(np.uint16) * 256 + 100


def _as_input(image, kind, folder):
    if kind == "array":
        return image
    if kind == "big endian array":
        return image.astype(">u2")
    path = folder / f"image.{kind.split()[0]}"
    Image.fromarray(image).save(path)
    return Image.open(path) if "PIL" in kind else path


@pytest.mark.parametrize(
    "kind", ["png", "tif", "png PIL", "tif PIL", "array", "big endian array"]
)
def test_16_bit_images_are_scaled(tmp_path, kind):
    """A 16-bit image must give the same result as its 8-bit version."""
    expected, image_16_bit = _make_images()
    image = _as_input(image_16_bit, kind, tmp_path)

    gray = InferenceEngine.load_image(image)
    color = InferenceEngine.load_image(image, to_grayscale=False)

    assert gray.dtype == np.uint8
    np.testing.assert_array_equal(gray, expected)
    np.testing.assert_array_equal(color, np.dstack([expected] * 3))


@pytest.mark.parametrize("kind", ["png", "tif", "tif PIL", "array"])
def test_16_bit_images_with_8_bit_values_are_unchanged(tmp_path, kind):
    """Values from 0 to 255 stored in 16 bits must not be scaled."""
    expected, _ = _make_images()
    image = _as_input(expected.astype(np.uint16), kind, tmp_path)

    np.testing.assert_array_equal(InferenceEngine.load_image(image), expected)
