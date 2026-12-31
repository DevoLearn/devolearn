from unittest.mock import MagicMock, patch

import numpy as np
import torch

from devolearn.cell_membrane_segmentor.cell_membrane_segmentor import (
    cell_membrane_segmentor,
)


def _make_stub_segmentor():
    segmentor = cell_membrane_segmentor.__new__(cell_membrane_segmentor)
    segmentor.device = "cpu"
    segmentor.mini_transform = lambda img: torch.zeros((1, 16, 16), dtype=torch.float32)

    upsample = MagicMock()
    model = MagicMock()
    model.segmentation_head = [MagicMock(), upsample]

    pred_map = np.zeros((16, 16), dtype=np.float32)
    pred_map[4:12, 4:12] = 1.0
    model.return_value = torch.from_numpy(pred_map).unsqueeze(0).unsqueeze(0)
    segmentor.model = model
    return segmentor, upsample


def test_predict_from_video_sets_recompute_scale_factor_and_skips_double_scaling(tmp_path):
    """Centroid images are already in [0, 255] and must not be multiplied by 255 again."""
    segmentor, upsample = _make_stub_segmentor()
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    saved = []

    def fake_save(save_path, image):
        saved.append((save_path, np.asarray(image)))

    with patch.object(segmentor, "load_video_frames", return_value=[frame]), patch.object(
        segmentor, "save_image", side_effect=fake_save
    ):
        df = segmentor.predict_from_video(
            "dummy.mov",
            pred_size=(32, 24),
            save_folder=str(tmp_path / "out"),
            centroid_mode=True,
        )

    assert upsample.recompute_scale_factor is None
    assert len(df) == 1
    assert len(saved) == 1
    assert saved[0][1].max() == 255.0
    assert saved[0][1].shape == (24, 32)


def test_predict_from_video_scales_probability_map_when_centroid_mode_false(tmp_path):
    """Probability maps in [0, 1] are still scaled to [0, 255] when centroid_mode=False."""
    segmentor, upsample = _make_stub_segmentor()
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    saved = []

    def fake_save(save_path, image):
        saved.append((save_path, np.asarray(image)))

    with patch.object(segmentor, "load_video_frames", return_value=[frame]), patch.object(
        segmentor, "save_image", side_effect=fake_save
    ):
        segmentor.predict_from_video(
            "dummy.mov",
            pred_size=(32, 24),
            save_folder=str(tmp_path / "out"),
            centroid_mode=False,
        )

    assert upsample.recompute_scale_factor is None
    assert len(saved) == 1
    assert saved[0][1].max() == 255.0
    assert saved[0][1].shape == (24, 32)
