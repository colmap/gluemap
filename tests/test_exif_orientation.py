"""Tests for EXIF orientation handling (:mod:`gluemap.utils.frame_conversion`).

GLUEMAP keeps all geometry in the stored image frame, as COLMAP does, and
only turns the images upright for the feed-forward models. These tests pin
the conventions to PIL and pycolmap, check that the quarter-turn maps of
pixels, points, intrinsics, poses and world points agree with each other,
and check that ``restore_image_shape`` brings predictions made on upright,
resized images back to the stored frame.
"""

import argparse

import numpy as np
import pycolmap
import pytest
import torch
from PIL import Image, ImageFilter, ImageOps

from gluemap.controllers.gluemap_impl import GluemapPipeline
from gluemap.controllers.image_retrieval import SaladRetrievalPipeline
from gluemap.controllers.star_inference import StarInferencePipeline
from gluemap.datasets.utils import load_retrieval_descriptors
from gluemap.estimators.covisibility_extraction import CovisibilityExtraction
from gluemap.utils.frame_conversion import (
    extrinsics_to_stored,
    intrinsics_to_stored,
    points_to_stored,
    read_image_size_and_rotation,
    read_upright_rot90,
    rot90_camera_rotation,
    rot90_image,
    rot90_pixel_transform,
    rotated_hw,
    world_points_to_stored,
)
from gluemap.utils.load_fn import (
    calculate_image_shapes,
    exif_orientation_enabled,
    load_and_preprocess_images,
)

ROTATIONS = {1: 0, 3: 2, 6: 3, 8: 1}  # EXIF orientation -> CCW turns
RAW_W, RAW_H = 7, 5


def _save_with_orientation(image, path, orientation):
    exif = Image.Exif()
    exif[274] = orientation
    image.save(path, exif=exif.tobytes(), quality=95)


def _tagged(raw, orientation):
    image = Image.fromarray(raw, mode="L")
    exif = image.getexif()
    exif[274] = orientation
    image.info["exif"] = exif.tobytes()
    return image


def _project(K, cam_from_world, points):
    cam = points @ cam_from_world[:3, :3].T + cam_from_world[:3, 3]
    pix = cam @ K.T
    return pix[:, :2] / pix[:, 2:]


@pytest.mark.parametrize("orientation", [2, 4, 5, 7, 9])
def test_unsupported_orientation_returns_zero_turns(tmp_path, orientation):
    path = tmp_path / "img.jpg"
    _save_with_orientation(_textured_image(64, 48), path, orientation)
    assert read_upright_rot90(path) == 0


def test_malformed_orientation_preserves_stored_pixels(tmp_path, caplog):
    path = tmp_path / "img.jpg"
    image = _textured_image(64, 48)
    exif = Image.Exif()
    exif[274] = 6
    # Replace the integer TIFF entry with a four-byte ASCII value.
    integer_entry = bytes.fromhex("011200030000000100060000")
    ascii_entry = bytes.fromhex("011200020000000462616400")
    metadata = exif.tobytes()
    assert integer_entry in metadata
    image.save(path, exif=metadata.replace(integer_entry, ascii_entry))

    _, applied, _ = load_and_preprocess_images([str(path)])
    _, ignored, _ = load_and_preprocess_images(
        [str(path)], apply_exif_orientation=False
    )
    torch.testing.assert_close(applied[0], ignored[0])
    assert str(path) in caplog.text


def test_star_cache_protects_legacy_and_other_orientation(
    tmp_path, monkeypatch
):
    args = argparse.Namespace(curr_path=str(tmp_path), force_load=True)
    pipeline = StarInferencePipeline(
        args, 1, 0, "star_result.pth", device="cpu"
    )
    dataset = argparse.Namespace(
        images_path=[str(tmp_path)] * 2,
        images_list=["a.jpg", "b.jpg"],
        images_shape_ori=[(48, 64)] * 2,
        quarter_turns_ccw=[3, 0],
        image_size=518,
        patch_size=14,
        force_square=True,
        stars=[np.array([0, 1])],
    )
    cache_path = tmp_path / pipeline.file_name
    torch.save({"rotation": "legacy"}, cache_path)
    original_cache = cache_path.read_bytes()
    monkeypatch.setattr(pipeline, "_make_dataloader", lambda dataset: dataset)
    monkeypatch.setattr(
        pipeline, "_run_inference", lambda dataset: ([], [], [], {}, 0.0)
    )
    monkeypatch.setattr(
        pipeline,
        "_gather_outputs",
        lambda outputs, indices, dataset: {
            "rotation": dataset.quarter_turns_ccw[0]
        },
    )

    with pytest.raises(RuntimeError, match="--orientation_mode=NONE"):
        pipeline.run(dataset)
    assert cache_path.read_bytes() == original_cache

    args.rerun_from = "star"
    assert pipeline.run(dataset)[0] == {"rotation": 3}
    args.rerun_from = None
    dataset.quarter_turns_ccw[0] = 0
    upright_cache = cache_path.read_bytes()
    with pytest.raises(RuntimeError, match="--rerun_from=star"):
        pipeline.run(dataset)
    assert cache_path.read_bytes() == upright_cache
    dataset.quarter_turns_ccw[0] = 3
    monkeypatch.setattr(
        pipeline,
        "_make_dataloader",
        lambda _: pytest.fail("expected a cache hit"),
    )
    assert pipeline.run(dataset)[0] == {"rotation": 3}


def test_retrieval_cache_follows_effective_rotation(tmp_path, monkeypatch):
    path = tmp_path / "img.jpg"
    _save_with_orientation(_textured_image(64, 48), path, 6)
    args = argparse.Namespace(
        images_path=str(tmp_path),
        curr_path=str(tmp_path),
        curr_processed=None,
        distributed=False,
        force_load=True,
        orientation_mode="NONE",
    )
    pipeline = SaladRetrievalPipeline(args, 1, 0, device="cpu")
    descriptors_path = tmp_path / pipeline.file_name
    torch.save(torch.tensor([[-1]]), descriptors_path)
    monkeypatch.setattr(
        pipeline,
        "_compute_descriptors",
        lambda *_: pytest.fail("legacy descriptors should be reused"),
    )
    pipeline.run()
    assert load_retrieval_descriptors(descriptors_path).item() == -1
    assert "cache_key" in torch.load(descriptors_path, weights_only=True)
    monkeypatch.setattr(
        pipeline,
        "_compute_descriptors",
        lambda images, turns: torch.tensor(turns).unsqueeze(-1),
    )
    args.orientation_mode = "EXIF"
    with pytest.raises(RuntimeError, match="--rerun_from=retrieval"):
        pipeline.run()
    assert load_retrieval_descriptors(descriptors_path).item() == -1
    args.rerun_from = "retrieval"
    pipeline.run()
    assert load_retrieval_descriptors(descriptors_path).item() == 3
    args.rerun_from = None
    monkeypatch.setattr(
        pipeline,
        "_compute_descriptors",
        lambda *_: pytest.fail("expected a cache hit"),
    )
    pipeline.run()


@pytest.mark.parametrize("orientation", ROTATIONS)
def test_pixels_and_points_match_exif_transpose(orientation):
    raw = np.arange(RAW_W * RAW_H, dtype=np.uint8).reshape(RAW_H, RAW_W)
    upright = np.asarray(ImageOps.exif_transpose(_tagged(raw, orientation)))
    k = ROTATIONS[orientation]

    turned = rot90_image(torch.from_numpy(raw), k).numpy()
    np.testing.assert_array_equal(turned, upright)
    assert turned.shape == rotated_hw(RAW_H, RAW_W, k)

    ys, xs = np.mgrid[0:RAW_H, 0:RAW_W]
    centers = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5, np.ones(xs.size)])
    mapped = (rot90_pixel_transform(k, RAW_W, RAW_H) @ centers)[:2]
    cols, rows = np.floor(mapped).astype(int)
    np.testing.assert_array_equal(upright[rows, cols], raw.ravel())

    back = points_to_stored(torch.tensor(mapped.T), k, (RAW_H, RAW_W))
    np.testing.assert_allclose(back.numpy(), centers[:2].T, atol=1e-12)


@pytest.mark.parametrize("k", range(4))
def test_intrinsics_follow_pixels(k):
    stored_hw = (300, 400)
    up_h, up_w = rotated_hw(*stored_hw, k)
    K_up = torch.tensor(
        [[500.0, 0, 0.4 * up_w], [0, 520.0, 0.6 * up_h], [0, 0, 1]],
        dtype=torch.float64,
    )
    K_stored = intrinsics_to_stored(K_up, k, stored_hw)

    points = torch.tensor(
        np.random.default_rng(k).normal(size=(20, 3)) + [0, 0, 5]
    )
    rotation = torch.tensor(rot90_camera_rotation(k))
    upright = _project(
        K_up, torch.eye(4, dtype=torch.float64), points @ rotation.T
    )
    stored = _project(K_stored, torch.eye(4, dtype=torch.float64), points)
    torch.testing.assert_close(points_to_stored(upright, k, stored_hw), stored)
    assert torch.all(K_stored.tril(-1) == 0)
    swapped = (520.0, 500.0) if k % 2 else (500.0, 520.0)
    assert (K_stored[0, 0].item(), K_stored[1, 1].item()) == swapped


def _stored_scene(ks, stored_shapes, seed=0):
    """Stored-frame cameras (world = camera 0) and the predictions a model
    would make on the same images turned upright."""
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(30, 3)) + [0, 0, 6]
    poses, intrinsics = [np.eye(4)], []
    for _ in ks[1:]:
        pose = np.eye(4)
        angle = rng.uniform(-0.3, 0.3)
        c, s = np.cos(angle), np.sin(angle)
        pose[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        pose[:3, 3] = rng.normal(size=3) * 0.5
        poses.append(pose)
    for h, w in stored_shapes:
        intrinsics.append(
            np.array(
                [[0.9 * w, 0, 0.45 * w], [0, 0.8 * w, 0.55 * h], [0, 0, 1]]
            )
        )

    # A model sees camera j turned by R_j and puts the world at camera 0's
    # upright frame.
    world = np.eye(4)
    world[:3, :3] = rot90_camera_rotation(ks[0])
    up_poses, up_intrinsics = [], []
    for k, pose, K, (h, w) in zip(
        ks, poses, intrinsics, stored_shapes, strict=True
    ):
        cam = np.eye(4)
        cam[:3, :3] = rot90_camera_rotation(k)
        up_poses.append(cam @ pose @ np.linalg.inv(world))
        A = rot90_pixel_transform(k, w, h)
        up_intrinsics.append(A @ K @ cam[:3, :3].T)
    up_points = points @ world[:3, :3].T
    as_t = lambda x: torch.tensor(np.array(x))  # noqa: E731
    return (
        as_t(points),
        as_t(poses),
        as_t(intrinsics),
        as_t(up_points),
        as_t(up_poses),
        as_t(up_intrinsics),
    )


@pytest.mark.parametrize("ks", [[0, 3, 1], [3, 0, 2], [1, 1, 3]])
def test_poses_and_world_points_to_stored(ks):
    shapes = [(300, 400), (480, 640), (300, 400)]
    points, poses, intrinsics, up_points, up_poses, up_intrinsics = (
        _stored_scene(ks, shapes)
    )
    torch.testing.assert_close(extrinsics_to_stored(up_poses, ks, ks[0]), poses)
    torch.testing.assert_close(world_points_to_stored(up_points, ks[0]), points)
    for j, k in enumerate(ks):
        upright_pixels = _project(up_intrinsics[j], up_poses[j], up_points)
        torch.testing.assert_close(
            points_to_stored(upright_pixels, k, shapes[j]),
            _project(intrinsics[j], poses[j], points),
        )


def test_restore_image_shape_reaches_stored_frame():
    """Predictions on the upright, resized model canvas come back as the
    stored-frame cameras, poses, tracks and points."""
    ks = [3, 0, 1]  # center tagged Orientation=6, an upright, an Orientation=8
    stored_shapes = [(300, 400), (300, 400), (480, 640)]
    points, poses, intrinsics, up_points, up_poses, up_intrinsics = (
        _stored_scene(ks, stored_shapes, seed=1)
    )
    upright_shapes = [
        rotated_hw(*s, k) for s, k in zip(stored_shapes, ks, strict=True)
    ]
    images_change = calculate_image_shapes(upright_shapes, (518, 518))

    def to_canvas(xy, change):
        change = torch.tensor(change, dtype=xy.dtype)
        return xy * change[:2] + change[2:]

    canvas_K, canvas_tracks = [], []
    for j in range(3):
        sx, sy, ox, oy = images_change[j]
        S = torch.tensor(
            [[sx, 0, ox], [0, sy, oy], [0, 0, 1]], dtype=torch.float64
        )
        canvas_K.append(S @ up_intrinsics[j])
        pixels = _project(up_intrinsics[j], up_poses[j], up_points)
        canvas_tracks.append(to_canvas(pixels, images_change[j]))

    predictions = {
        "indexes": [[0, 1, 2]],
        "extrinsics": [up_poses.unsqueeze(0).clone()],
        "intrinsics": [torch.stack(canvas_K).unsqueeze(0)],
        "tracks": [torch.stack(canvas_tracks).unsqueeze(0)],
        "vis": [torch.ones(1, 3, len(points))],
        "points3d_virtual": [up_points.unsqueeze(0).clone()],
    }
    GluemapPipeline.restore_image_shape(
        predictions, images_change, stored_shapes, ks
    )

    torch.testing.assert_close(predictions["extrinsics"][0][0], poses)
    torch.testing.assert_close(predictions["points3d_virtual"][0][0], points)
    for j in range(3):
        torch.testing.assert_close(
            predictions["intrinsics"][0][0, j], intrinsics[j]
        )
        torch.testing.assert_close(
            predictions["tracks"][0][0, j],
            _project(intrinsics[j], poses[j], points),
        )


def test_virtual_tracks_are_restored_once_with_tracker_predictions():
    turns = [3, 0]
    stored_shapes = [(44, 56), (44, 56)]
    canvas_size = 84
    changes = calculate_image_shapes(
        [
            rotated_hw(*shape, k)
            for shape, k in zip(stored_shapes, turns, strict=True)
        ],
        (canvas_size, canvas_size),
    )
    poses = torch.eye(4).repeat(1, 2, 1, 1)
    poses[0, 1, 0, 3] = 0.1
    intrinsics = torch.tensor(
        [[50.0, 0, 42.0], [0, 55.0, 42.0], [0, 0, 1.0]]
    ).repeat(1, 2, 1, 1)
    model_predictions = {
        "depth": torch.full((1, 2, canvas_size, canvas_size, 1), 2.0),
        "extrinsics": poses,
        "intrinsics": intrinsics,
        "track": torch.full((1, 2, 1, 2), 42.0),
    }
    poses, intrinsics, _, virtual_tracks, points, _ = (
        CovisibilityExtraction().main(model_predictions)
    )
    predictions = {
        "indexes": [[0, 1]],
        "extrinsics": [poses],
        "intrinsics": [intrinsics],
        "tracks": [model_predictions["track"]],
        "vis": [torch.ones(1, 2, 1)],
        "tracks_virtual": [virtual_tracks],
        "points3d_virtual": [points],
    }
    GluemapPipeline.restore_image_shape(
        predictions, changes, stored_shapes, turns
    )
    for view in range(2):
        expected = _project(
            predictions["intrinsics"][0][0, view],
            predictions["extrinsics"][0][0, view],
            predictions["points3d_virtual"][0][0],
        )
        torch.testing.assert_close(
            predictions["tracks_virtual"][0][0, view], expected
        )


def test_precomputed_turn_is_used_without_reading_exif(tmp_path, monkeypatch):
    path = tmp_path / "img.jpg"
    _save_with_orientation(_textured_image(64, 32), path, 6)
    shape, turns = read_image_size_and_rotation(str(path))
    assert (shape, turns) == ((32, 64), 3)

    monkeypatch.setattr(
        "gluemap.utils.load_fn.upright_rot90",
        lambda *_: pytest.fail("the decoder read EXIF a second time"),
    )
    _, images, _ = load_and_preprocess_images(
        [str(path)], quarter_turns_ccw=[turns]
    )
    assert images[0].shape[-2:] == (64, 32)


def test_read_upright_rot90_matches_pycolmap_gravity(tmp_path):
    """Our turns agree with the gravity prior pycolmap writes for the file."""
    names = []
    for orientation in ROTATIONS:
        name = f"o{orientation}.jpg"
        _save_with_orientation(
            _textured_image(64, 48), tmp_path / name, orientation
        )
        names.append(name)
    database = _extract(tmp_path / "db.db", tmp_path, names)
    priors = {p.corr_data_id.id: p for p in database.read_all_pose_priors()}
    for name in names:
        turns = read_upright_rot90(str(tmp_path / name))
        image = database.read_image_with_name(name)
        assert turns == ROTATIONS[int(name[1])]
        if turns:
            gravity = np.asarray(priors[image.image_id].gravity)
            np.testing.assert_allclose(
                rot90_camera_rotation(turns) @ gravity, [0, 1, 0]
            )


@pytest.mark.parametrize("apply", [True, False])
def test_pixel_loader_frame(tmp_path, apply):
    path = tmp_path / "img.jpg"
    _save_with_orientation(_textured_image(64, 32), path, 6)
    _, images_unresized, _ = load_and_preprocess_images(
        [str(path)], apply_exif_orientation=apply
    )
    with Image.open(path) as stored:
        reference = ImageOps.exif_transpose(stored) if apply else stored
        expected = torch.from_numpy(
            np.asarray(reference.convert("RGB"), dtype=np.float32) / 255
        ).permute(2, 0, 1)
    torch.testing.assert_close(images_unresized[0], expected)


def test_exif_orientation_setting():
    assert exif_orientation_enabled(argparse.Namespace())
    assert exif_orientation_enabled(argparse.Namespace(orientation_mode="EXIF"))
    assert not exif_orientation_enabled(
        argparse.Namespace(orientation_mode="NONE")
    )
    with pytest.raises(ValueError):
        exif_orientation_enabled(argparse.Namespace(orientation_mode="raw"))


def _textured_image(width, height, seed=0):
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, (height // 8, width // 8), dtype=np.uint8)
    image = Image.fromarray(noise, mode="L").resize(
        (width, height), Image.BICUBIC
    )
    return image.filter(ImageFilter.GaussianBlur(1.5)).convert("RGB")


def _extract(database_path, image_dir, names):
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    pycolmap.extract_features(
        str(database_path),
        str(image_dir),
        names,
        "PER_IMAGE",
        reader,
        extraction_options=pycolmap.FeatureExtractionOptions(use_gpu=False),
        device=pycolmap.Device.cpu,
    )
    return pycolmap.Database.open(str(database_path))


@pytest.mark.parametrize("mode", ["EXIF", "NONE"])
def test_datasets_carry_exif_setting(monkeypatch, mode):
    """Every dataset that loads pixels must know the setting, including the
    star dataset, which does not call ``DemoBaseDataset.__init__``."""
    from gluemap.datasets import star
    from gluemap.datasets.base import DemoBaseDataset

    class _NoExtractor:
        def __init__(self, **kwargs):
            pass

        def eval(self):
            return self

    monkeypatch.setattr(star, "ALIKED", _NoExtractor)
    args = argparse.Namespace(orientation_mode=mode)
    expected = mode == "EXIF"
    assert DemoBaseDataset(args).apply_exif_orientation is expected
    assert star.BaseStarDataset(args).apply_exif_orientation is expected
