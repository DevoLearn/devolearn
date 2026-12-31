from unittest.mock import MagicMock, patch

import numpy as np
import torch

from devolearn.lineage_population_model.lineage_population_model import (
    lineage_population_model,
)


def _make_stub_model(a_values):
    """Build a lineage_population_model instance without downloading weights.

    An image filled with i gets the count a_values[i].
    """
    instance = object.__new__(lineage_population_model)
    instance.device = "cpu"
    instance.transforms = lambda img: torch.tensor(int(img[0, 0, 0]))
    instance.model = lambda x: torch.tensor([[a_values[x.item()], 0, 0, 0, 0, 0, 0]])

    instance.scaler = MagicMock()
    instance.scaler.inverse_transform.side_effect = np.asarray
    return instance


def _predict_from_video(a_values, **kwargs):
    frames = [np.full((16, 16, 3), i, dtype=np.uint8) for i in range(len(a_values))]
    model = _make_stub_model(a_values)
    with patch.object(
        lineage_population_model, "load_video_frames", return_value=frames
    ):
        return model.predict_from_video("dummy.mov", **kwargs)["A"].tolist()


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


def test_ignored_frames_do_not_affect_postprocessing():
    # the first frame is noise, and postprocessing never lets a count go down
    counts = [90.0, 4.0, 6.0, 5.0, 8.0]
    assert _predict_from_video(
        counts, ignore_first_n_frames=1, postprocess=True
    ) == [4, 6, 6, 8]
    assert _predict_from_video(
        counts, ignore_first_n_frames=1, ignore_last_n_frames=1, postprocess=True
    ) == [4, 6, 6]


def test_ignoring_more_frames_than_the_video_has():
    assert _predict_from_video([4.0, 6.0], ignore_first_n_frames=5) == []
    assert _predict_from_video([4.0, 6.0], ignore_last_n_frames=5) == []
