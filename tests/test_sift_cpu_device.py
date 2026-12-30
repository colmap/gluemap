"""The requested CPU path must not let PyCOLMAP auto-select CUDA."""

import numpy as np
import pycolmap
from PIL import Image

from gluemap.utils.colmap import prepare_sift_database


def test_prepare_sift_database_on_cpu(tmp_path):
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
        device="cpu",
    )
    database = pycolmap.Database.open(str(tmp_path / "database_sift.db"))
    assert database.num_images() == 2
    assert database.num_keypoints() > 0
