import os
from unittest.mock import MagicMock, patch

import pytest

from devolearn.cell_membrane_segmentor.cell_membrane_segmentor import cell_membrane_segmentor
from devolearn.cell_nucleus_segmentor.cell_nucleus_segmentor import cell_nucleus_segmentor


@pytest.mark.parametrize(
    "cls,model_name",
    [
        (cell_membrane_segmentor, "cell_membrane_segmentation_model.pth"),
        (cell_nucleus_segmentor, "cell_nucleus_segmentation_model.pth"),
    ],
)
def test_download_checkpoint_does_not_redownload_on_load_error(tmp_path, cls, model_name):
    """When checkpoint already exists on disk, torch.load errors must propagate instead of re-downloading."""
    model_file = tmp_path / model_name
    model_file.write_bytes(b"corrupt")

    instance = cls.__new__(cls)
    instance.model_dir = str(tmp_path)
    instance.model_name = model_name
    instance.model_url = "https://example.com/model.pth"
    instance.device = "cpu"

    calls = []

    def fake_load(f, map_location=None, weights_only=None):
        calls.append((f, map_location, weights_only))
        raise RuntimeError("unpickling failed")

    with patch("torch.load", new=fake_load), patch("wget.download") as mock_download:
        with pytest.raises(RuntimeError, match="unpickling failed"):
            instance.download_checkpoint()

    mock_download.assert_not_called()
    assert len(calls) == 1
    assert calls[0][1] == "cpu"
    assert calls[0][2] is False


@pytest.mark.parametrize(
    "cls,model_name",
    [
        (cell_membrane_segmentor, "cell_membrane_segmentation_model.pth"),
        (cell_nucleus_segmentor, "cell_nucleus_segmentation_model.pth"),
    ],
)
def test_download_checkpoint_downloads_when_missing(tmp_path, cls, model_name):
    """When checkpoint is missing, wget.download is invoked once and torch.load uses weights_only=False."""
    instance = cls.__new__(cls)
    instance.model_dir = str(tmp_path)
    instance.model_name = model_name
    instance.model_url = "https://example.com/model.pth"
    instance.device = "cpu"

    sentinel = MagicMock()
    calls = []

    def fake_load(f, map_location=None, weights_only=None):
        calls.append((f, map_location, weights_only))
        return sentinel

    with patch("torch.load", new=fake_load), patch("wget.download") as mock_download:
        instance.download_checkpoint()

    mock_download.assert_called_once_with(instance.model_url, out=str(tmp_path))
    assert instance.model is sentinel
    assert calls == [(os.path.join(str(tmp_path), model_name), "cpu", False)]
