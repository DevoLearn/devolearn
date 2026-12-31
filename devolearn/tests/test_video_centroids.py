from unittest.mock import patch

import numpy as np
import pytest
import torch

from devolearn.cell_membrane_segmentor.cell_membrane_segmentor import (
    cell_membrane_segmentor,
)


class _StubModel:
    """Returns the same mask every time: one cell in a 256x256 output."""

    def __init__(self):
        self.segmentation_head = [None, torch.nn.Identity()]

    def __call__(self, _):
        mask = torch.zeros((1, 1, 256, 256))
        mask[0, 0, 40:80, 180:220] = 1.0
        return mask


def _make_stub_segmentor():
    """Build a cell_membrane_segmentor instance without loading the weights."""
    instance = object.__new__(cell_membrane_segmentor)
    instance.device = "cpu"
    instance.model = _StubModel()
    instance.mini_transform = lambda _: torch.zeros((1, 256, 256))
    return instance


@pytest.mark.parametrize("pred_size", [(350, 250), (700, 500), (256, 256)])
@pytest.mark.parametrize("color_mode", [False, True])
def test_video_centroids_match_image_centroids(tmp_path, pred_size, color_mode):
    segmentor = _make_stub_segmentor()
    frame = np.zeros((64, 64), dtype=np.uint8)

    image, expected = segmentor.predict(
        image=frame, pred_size=pred_size, centroid_mode=True, color_mode=color_mode
    )
    assert len(expected) == 1

    with patch.object(
        cell_membrane_segmentor, "load_video_frames", return_value=[frame, frame]
    ):
        df = segmentor.predict_from_video(
            "dummy.mov",
            pred_size=pred_size,
            save_folder=str(tmp_path / "preds"),
            centroid_mode=True,
            color_mode=color_mode,
        )

    assert df["centroids"].tolist() == [expected, expected]

    saved = segmentor.load_image(df["filenames"][0])
    assert saved.shape == image.shape[:2]
