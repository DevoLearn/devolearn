import torch

from devolearn.base_inference_engine import InferenceEngine
from devolearn.embryo_generator_model.embryo_generator_model import (
    embryo_generator_model,
)


def _make_stub_generator():
    """Build an embryo_generator_model instance without loading the weights."""
    instance = object.__new__(embryo_generator_model)
    instance.device = "cpu"
    instance.generator = lambda _: torch.zeros((1, 1, 256, 256))
    return instance


def test_generate_n_images_uses_image_size(tmp_path):
    folder = tmp_path / "generated"
    _make_stub_generator().generate_n_images(
        n=2, foldername=str(folder), image_size=(320, 200)
    )

    saved = sorted(folder.iterdir())
    assert [p.name for p in saved] == ["0.jpg", "1.jpg"]
    for path in saved:
        assert InferenceEngine.load_image(path).shape == (200, 320)


def test_generate_n_images_default_size(tmp_path):
    folder = tmp_path / "generated"
    _make_stub_generator().generate_n_images(n=1, foldername=str(folder))
    assert InferenceEngine.load_image(folder / "0.jpg").shape == (500, 700)
