from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import torch

from devolearn.lineage_population_model.lineage_population_model import (
    lineage_population_model,
)


def _make_stub_model(a_values):
    """Build a lineage_population_model instance without downloading weights."""
    instance = object.__new__(lineage_population_model)
    instance.device = "cpu"
    instance.transforms = lambda img: torch.zeros((3, 256, 256), dtype=torch.float32)

    preds = iter(a_values)

    def _forward(_tensor):
        val = next(preds)
        return torch.tensor([[val, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)

    instance.model = _forward

    scaler = MagicMock()
    scaler.inverse_transform.side_effect = lambda arr: np.asarray(arr, dtype=np.float32)
    instance.scaler = scaler
    return instance


def _make_fake_capture(n_frames):
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    cap = MagicMock()
    cap.read.side_effect = [(True, frame.copy()) for _ in range(n_frames)] + [
        (False, None)
    ]
    return cap


def test_predict_from_video_empty_returns_empty_df_and_releases():
    model = _make_stub_model([])
    cap = _make_fake_capture(0)

    with patch("cv2.VideoCapture", return_value=cap):
        df = model.predict_from_video("dummy.mov", save_csv=False)

    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["A", "E", "M", "P", "C", "D", "Z"]
    assert len(df) == 0
    cap.release.assert_called_once()


def test_predict_from_video_keeps_last_frame_below_limit():
    model = _make_stub_model([10, 20, 30])
    cap = _make_fake_capture(3)

    with patch("cv2.VideoCapture", return_value=cap):
        df = model.predict_from_video("dummy.mov", save_csv=False)

    assert df["A"].tolist() == [10, 20, 30]
    cap.release.assert_called_once()


def test_predict_from_video_stops_at_upper_limit():
    model = _make_stub_model([10, 200, 250, 255])
    cap = _make_fake_capture(4)

    with patch("cv2.VideoCapture", return_value=cap):
        df = model.predict_from_video("dummy.mov", save_csv=False)

    assert df["A"].tolist() == [10, 200]
    cap.release.assert_called_once()


def test_predict_from_video_ignore_exceeds_frame_count():
    model = _make_stub_model([10, 20])
    cap = _make_fake_capture(2)

    with patch("cv2.VideoCapture", return_value=cap):
        df = model.predict_from_video(
            "dummy.mov",
            save_csv=False,
            ignore_first_n_frames=5,
            ignore_last_n_frames=5,
        )

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    cap.release.assert_called_once()


def test_predict_from_video_negative_ignore_counts():
    model = _make_stub_model([10, 20, 30])
    cap = _make_fake_capture(3)

    with patch("cv2.VideoCapture", return_value=cap):
        df = model.predict_from_video(
            "dummy.mov",
            save_csv=False,
            ignore_first_n_frames=-2,
            ignore_last_n_frames=-1,
        )

    assert df["A"].tolist() == [10, 20, 30]
    cap.release.assert_called_once()


def test_predict_from_video_releases_capture_on_exception():
    model = _make_stub_model([10])
    cap = MagicMock()
    cap.read.side_effect = RuntimeError("decode failure")

    with patch("cv2.VideoCapture", return_value=cap):
        try:
            model.predict_from_video("dummy.mov", save_csv=False)
            assert False, "Expected RuntimeError"
        except RuntimeError:
            pass

    cap.release.assert_called_once()
