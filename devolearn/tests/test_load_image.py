import numpy as np
import pytest

from devolearn.base_inference_engine import InferenceEngine


def test_load_image_rejects_empty_array():
    """Empty numpy arrays raise a clear ValueError instead of failing in im.max()."""
    with pytest.raises(ValueError, match="Empty image array"):
        InferenceEngine.load_image(np.empty((0, 0), dtype=np.float32))


def test_load_image_scales_unit_float_array():
    """Float arrays in [0, 1] scale to [0, 255] uint8."""
    arr = np.array([[0.0, 0.5], [1.0, 0.0]], dtype=np.float32)
    out = InferenceEngine.load_image(arr, to_grayscale=True)
    assert out.dtype == np.uint8
    assert out.tolist() == [[0, 127], [255, 0]]


def test_load_image_clips_out_of_range_float_array():
    """Out-of-range float arrays clip to [0, 255] instead of wrapping modulo 256."""
    arr = np.array([[-0.5, 0.5], [1.0, 0.0]], dtype=np.float32)
    out = InferenceEngine.load_image(arr, to_grayscale=True)
    assert out.dtype == np.uint8
    assert out.tolist() == [[0, 127], [255, 0]]


def test_load_image_clips_out_of_range_integer_array():
    """Out-of-range integer arrays clip to [0, 255] instead of wrapping modulo 256."""
    arr = np.array([[-10, 100], [260, 300]], dtype=np.int32)
    out = InferenceEngine.load_image(arr, to_grayscale=True)
    assert out.dtype == np.uint8
    assert out.tolist() == [[0, 100], [255, 255]]


def test_load_image_rejects_invalid_shape():
    """Arrays with unsupported dimensions or channel counts raise ValueError."""
    with pytest.raises(ValueError, match="Unsupported array dimensions"):
        InferenceEngine.load_image(np.zeros((10,), dtype=np.uint8))

    with pytest.raises(ValueError, match="Unsupported number of channels"):
        InferenceEngine.load_image(np.zeros((4, 4, 2), dtype=np.uint8))
