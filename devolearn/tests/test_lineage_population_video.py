from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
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


def _patch_frames(n_frames):
    """Replace the video reader with one that returns n_frames black frames."""
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    return patch.object(
        lineage_population_model,
        "load_video_frames",
        return_value=[frame.copy() for _ in range(n_frames)],
    )


def test_predict_from_video_empty_returns_empty_df():
    model = _make_stub_model([])

    with _patch_frames(0):
        df = model.predict_from_video("dummy.mov", save_csv=False)

    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["A", "E", "M", "P", "C", "D", "Z"]
    assert len(df) == 0


def test_predict_from_video_keeps_last_frame_below_limit():
    model = _make_stub_model([10, 20, 30])

    with _patch_frames(3):
        df = model.predict_from_video("dummy.mov", save_csv=False)

    assert df["A"].tolist() == [10, 20, 30]


def test_predict_from_video_stops_at_upper_limit():
    model = _make_stub_model([10, 200, 250, 255])

    with _patch_frames(4):
        df = model.predict_from_video("dummy.mov", save_csv=False)

    assert df["A"].tolist() == [10, 200]


def test_predict_from_video_ignore_exceeds_frame_count():
    model = _make_stub_model([10, 20])

    with _patch_frames(2):
        df = model.predict_from_video(
            "dummy.mov",
            save_csv=False,
            ignore_first_n_frames=5,
            ignore_last_n_frames=5,
        )

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0


def test_predict_from_video_negative_ignore_counts():
    model = _make_stub_model([10, 20, 30])

    with _patch_frames(3):
        df = model.predict_from_video(
            "dummy.mov",
            save_csv=False,
            ignore_first_n_frames=-2,
            ignore_last_n_frames=-1,
        )

    assert df["A"].tolist() == [10, 20, 30]


def test_predict_from_video_missing_file_raises():
    model = _make_stub_model([10])

    with pytest.raises(FileNotFoundError):
        model.predict_from_video("does_not_exist.mov", save_csv=False)


def test_load_video_frames_opencv_fallback_releases_capture(tmp_path):
    video = tmp_path / "video.mov"
    video.touch()
    cap = MagicMock()
    cap.read.side_effect = RuntimeError("decode failure")

    with patch.dict("sys.modules", {"decord": None}), patch(
        "devolearn.base_inference_engine.imageio.get_reader",
        side_effect=ValueError("no backend"),
    ), patch("cv2.VideoCapture", return_value=cap):
        with pytest.raises(RuntimeError):
            lineage_population_model.load_video_frames(video)

    cap.release.assert_called_once()
