from unittest.mock import MagicMock, patch

import numpy as np
import torch

from devolearn.lineage_population_model.lineage_population_model import (
    lineage_population_model,
)


def _make_stub_model(a_values):
    """Build a lineage_population_model instance without downloading weights."""
    instance = object.__new__(lineage_population_model)
    instance.device = "cpu"
    instance.transforms = lambda img: torch.zeros((3, 256, 256))

    preds = iter(a_values)
    instance.model = lambda _: torch.tensor([[next(preds), 0, 0, 0, 0, 0, 0]])

    instance.scaler = MagicMock()
    instance.scaler.inverse_transform.side_effect = np.asarray
    return instance


def _predict_from_video(a_values):
    frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in a_values]
    model = _make_stub_model(a_values)
    with patch.object(
        lineage_population_model, "load_video_frames", return_value=frames
    ):
        return model.predict_from_video("dummy.mov")["A"].tolist()


def test_predict_negative_count_is_zero():
    pred = _make_stub_model([-2.8]).predict(image=np.zeros((16, 16), dtype=np.uint8))
    assert pred["A"] == 0


def test_predict_count_above_255_does_not_wrap():
    pred = _make_stub_model([292.4]).predict(image=np.zeros((16, 16), dtype=np.uint8))
    assert pred["A"] == 292


def test_video_with_negative_first_prediction_is_not_truncated():
    assert _predict_from_video([-2.8, 10.0, 20.0]) == [0, 10, 20]


def test_video_stops_when_count_goes_past_255():
    assert _predict_from_video([200.0, 240.0, 292.0, 230.0]) == [200, 240]
