"""The requested CPU path must not let PyCOLMAP auto-select CUDA."""

import logging

import numpy as np
import pycolmap
import pytest
import torch
from PIL import Image

from gluemap.utils.colmap import prepare_sift_database


def _check_sift_database(tmp_path, device):
    images = tmp_path / "images"
    images.mkdir()
    pixels = np.random.default_rng(0).integers(
        0, 256, (256, 256, 3), dtype=np.uint8
    )
    for name in ("a.jpg", "b.jpg"):
        Image.fromarray(pixels).save(images / name)

    assert prepare_sift_database(
        str(tmp_path),
        str(images),
        ["a.jpg", "b.jpg"],
        {0: 0, 1: 1},
        np.array([[0, 1]], dtype=int),
        device=device,
    )
    database = pycolmap.Database.open(str(tmp_path / "database_sift.db"))
    assert database.num_images() == 2
    assert database.num_keypoints() > 0


def test_prepare_sift_database_on_cpu(tmp_path):
    _check_sift_database(tmp_path, "cpu")


@pytest.mark.parametrize("missing", ["pycolmap_cuda", "gpu"])
def test_prepare_sift_database_falls_back_to_cpu(
    tmp_path, monkeypatch, caplog, missing
):
    monkeypatch.setattr(pycolmap, "has_cuda", missing != "pycolmap_cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: missing != "gpu")

    with caplog.at_level(logging.WARNING, logger="gluemap.utils.colmap"):
        _check_sift_database(tmp_path, "cuda")
    assert "falling back to CPU" in caplog.text
