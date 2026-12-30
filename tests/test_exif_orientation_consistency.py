"""Regression tests: every pipeline stage must know which frame it is in.

An EXIF Orientation tag can specify how to turn the stored pixels for
display. The models receive the upright pixels. The probed dimensions,
camera groups and SIFT results must agree with the stored pixel grid.

The scene mixes a portrait phone-style photo stored landscape with
Orientation=6 with an untagged landscape and an untagged portrait image.
"""

import argparse

import numpy as np
import pycolmap
import pytest
import torch
from PIL import Image, ImageFilter

from gluemap.controllers.star_collection import StarCollector
from gluemap.datasets.base import DemoBaseDataset
from gluemap.utils.colmap import prepare_sift_database
from gluemap.utils.frame_conversion import points_to_stored

VIEW_W, VIEW_H = 240, 320  # portrait, as viewed
TAGGED = "a_tagged.jpg"  # sorted first, so its camera seeds its group
NAMES = [TAGGED, "b_landscape.jpg", "c_portrait.jpg"]


def _textured_image(width, height, seed):
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, (height // 8, width // 8), dtype=np.uint8)
    image = Image.fromarray(noise, mode="L").resize(
        (width, height), Image.BICUBIC
    )
    return image.filter(ImageFilter.GaussianBlur(1.5)).convert("RGB")


@pytest.fixture
def scene(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    # Orientation 6 = "rotate 90 deg clockwise to view": the stored bitmap is
    # the upright image rotated counter-clockwise.
    exif = Image.Exif()
    exif[274] = 6
    _textured_image(VIEW_W, VIEW_H, 0).transpose(Image.ROTATE_90).save(
        image_dir / TAGGED, exif=exif.tobytes(), quality=95
    )
    _textured_image(VIEW_H, VIEW_W, 1).save(image_dir / NAMES[1], quality=95)
    _textured_image(VIEW_W, VIEW_H, 2).save(image_dir / NAMES[2], quality=95)
    return tmp_path, str(image_dir)


def _dataset(images_path, mode):
    args = argparse.Namespace(
        images_path=images_path,
        intrinsics_mode="SHARED",
        camera_model="SIMPLE_RADIAL",
        orientation_mode=mode,
    )
    dataset = DemoBaseDataset(args, patch_size=14)
    dataset.images_list = list(NAMES)
    dataset.images_path = [images_path] * len(NAMES)
    dataset._preload_images(args)
    return dataset


def _sift_database(dataset, images_path, write_dir):
    prepare_sift_database(
        str(write_dir),
        images_path,
        dataset.images_list,
        dataset.intrinsics_mapping,
        np.zeros((0, 2), dtype=int),
        device="cpu",
        camera_model=dataset.camera_model,
        skip_matching=True,
    )
    return pycolmap.Database.open(str(write_dir / "database_sift.db"))


@pytest.mark.parametrize("mode", ["EXIF", "NONE"])
def test_probed_sizes_match_their_frames(scene, mode):
    """The upright shape is that of the pixels the models see; the stored
    shape is the file's. The tagged image is portrait only when upright."""
    _, images_path = scene
    dataset = _dataset(images_path, mode)

    loaded = [tuple(img.shape[1:]) for img in dataset.images_unresized]
    assert loaded == list(dataset.images_shape_upright)
    assert list(dataset.images_shape_ori) == [
        (VIEW_W, VIEW_H),
        (VIEW_W, VIEW_H),
        (VIEW_H, VIEW_W),
    ]
    tagged_upright = (VIEW_H, VIEW_W) if mode == "EXIF" else (VIEW_W, VIEW_H)
    assert loaded[0] == tagged_upright


def test_rectangular_star_restores_from_actual_canvas(tmp_path, monkeypatch):
    # 240 * 518 / 324 rounds to 384 before patch alignment, versus the
    # actual 378-pixel height. There is no padding on the rectangular canvas.
    exif = Image.Exif()
    exif[274] = 6
    _textured_image(240, 324, 0).save(tmp_path / "tagged.jpg", exif=exif)
    _textured_image(324, 240, 1).save(tmp_path / "upright.jpg")
    args = argparse.Namespace(valid_dg_threshold=0.5)

    class NoExtractor:
        def eval(self):
            return self

        def to(self, device):
            return self

    monkeypatch.setattr(
        "gluemap.datasets.star.ALIKED", lambda **_: NoExtractor()
    )
    dataset = DemoBaseDataset(args)
    dataset.images_list = ["tagged.jpg", "upright.jpg"]
    dataset.images_path = [str(tmp_path)] * 2
    dataset._preload_images(args)
    star = StarCollector(args).run(
        dataset,
        {"pairs": torch.tensor([[0, 1]]), "scores": torch.ones(1)},
    )

    images, _, changes, _ = star.load_images([0, 1])
    assert images.shape[-2:] == (378, 518)
    assert star.images_change == changes
    assert all(change[2:] == [0, 0] for change in changes)

    monkeypatch.setattr(
        "gluemap.datasets.star.get_query_points_from_extractors",
        lambda *args, **kwargs: (torch.zeros(0, 2),),
    )
    batch = star[0]
    stored_shapes = np.array([(324, 240), (240, 324)])
    np.testing.assert_array_equal(
        batch["images_shape_ori"], stored_shapes[batch["indexes"]]
    )
    np.testing.assert_array_equal(
        batch["images_shape_upright"], [(240, 324), (240, 324)]
    )


@pytest.mark.parametrize("mode", ["EXIF", "NONE"])
def test_sift_cameras_match_stored_size(scene, mode):
    """Every image's database camera must describe its stored frame.

    With SHARED intrinsics a camera is reused by every image of the same
    shape, so a wrong-frame camera from the tagged image would also land on
    an untagged image.
    """
    tmp_path, images_path = scene
    dataset = _dataset(images_path, mode)
    database = _sift_database(dataset, images_path, tmp_path)

    mismatches = {}
    for i, name in enumerate(NAMES):
        image = database.read_image_with_name(name)
        camera = database.read_camera(image.camera_id)
        height, width = dataset.images_shape_ori[i]
        got = (camera.height, camera.width)
        pp = (camera.principal_point_y, camera.principal_point_x)
        if got != (height, width) or not np.allclose(
            pp, (height / 2, width / 2)
        ):
            mismatches[name] = {
                "probed (H, W)": (height, width),
                "camera (H, W)": got,
                "principal point (y, x)": pp,
            }
    assert not mismatches, mismatches


@pytest.mark.parametrize("mode", ["EXIF", "NONE"])
def test_sift_keypoints_match_loaded_pixels(scene, mode):
    """Keypoints of the tagged image must be in its stored frame.

    Reference: SIFT run on an untagged copy of exactly the pixels the
    loader returns, mapped to the stored frame.
    """
    tmp_path, images_path = scene
    dataset = _dataset(images_path, mode)
    database = _sift_database(dataset, images_path, tmp_path)
    image = database.read_image_with_name(TAGGED)
    keypoints = database.read_keypoints(image.image_id)[:, :2]

    ref_dir = tmp_path / "reference"
    ref_dir.mkdir()
    pixels = dataset.images_unresized[0].permute(1, 2, 0).numpy()
    Image.fromarray((pixels * 255).round().astype(np.uint8)).save(
        ref_dir / "ref.png"
    )
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    pycolmap.extract_features(
        str(tmp_path / "ref.db"),
        str(ref_dir),
        ["ref.png"],
        "PER_IMAGE",
        reader,
        extraction_options=pycolmap.FeatureExtractionOptions(use_gpu=False),
        device=pycolmap.Device.cpu,
    )
    ref_db = pycolmap.Database.open(str(tmp_path / "ref.db"))
    ref = ref_db.read_keypoints(
        ref_db.read_image_with_name("ref.png").image_id
    )[:, :2]
    ref = points_to_stored(
        torch.from_numpy(ref).double(),
        dataset.quarter_turns_ccw[0],
        dataset.images_shape_ori[0],
    ).numpy()

    assert len(keypoints) > 100 and len(ref) > 100
    nearest = np.linalg.norm(keypoints[:, None] - ref[None], axis=2).min(1)
    assert np.mean(nearest < 1.0) > 0.8, (
        f"only {np.mean(nearest < 1.0):.0%} of keypoints within 1 px of "
        "SIFT on the loaded pixels"
    )
