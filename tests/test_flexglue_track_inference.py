"""Unit tests for the FlexGlue star tracker's coordinate handling.

A fake matcher stands in for FlexGlue (no weights needed): it maps each
query keypoint to the same normalized position in the other image, so the
expected tracks follow from the crop boxes, the half-pixel shift and the
1024 -> original rescale alone.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gluemap.estimators.track_inference import (
    FlexGlueTrackInference,
    VGGSfMTrackInference,
    create_track_inference,
)
from gluemap.utils.load_fn import load_and_preprocess_images_1024

FILTER_THRESHOLD = 0.1


class FakeDescriptor:
    def __call__(self, data, resize):
        crops = data["image"]
        # The padding (value 1.0) must be cropped off before describing.
        for crop in crops:
            assert crop.max() < 1.0
        sizes = torch.tensor(
            [[c.shape[-1], c.shape[-2]] for c in crops], dtype=torch.float32
        )
        features = torch.zeros(len(crops), 4, *(s // 8 for s in resize))
        return {"features": features, "image_size": sizes}


class FakeFlexGlue:
    """Normalized-identity matcher; drops keypoints with x < reject_below_x."""

    def __init__(self, reject_below_x: float = 0.0):
        self.conf = SimpleNamespace(
            describe_resize=(512, 512), filter_threshold=FILTER_THRESHOLD
        )
        self.descriptor = FakeDescriptor()
        self.reject_below_x = reject_below_x
        self.calls = []

    def match(self, data0, data1):
        kpts0 = data0["keypoints"]
        assert kpts0.shape[0] == data1["features"].shape[0]
        self.calls.append(kpts0.shape[0])
        size0 = data0["image_size"][:, None]
        size1 = data1["image_size"][:, None]
        p2d = kpts0 / size0 * size1
        confidence = torch.full(kpts0.shape[:2], 0.7)
        # one low-confidence match, filtered by the threshold
        confidence[:, -1] = 0.05
        valid = kpts0[..., 0] >= self.reject_below_x
        return {"p2d0_i1": p2d, "confidence0": confidence, "valid0": valid}


def _make_batch(shapes, query_points_ori):
    """Star batch with images of (H, W) ``shapes`` and the pi3 frame = orig."""
    gen = torch.Generator().manual_seed(0)
    images_ori = [torch.rand(3, h, w, generator=gen) * 0.9 for h, w in shapes]
    images_1024, change_1024 = load_and_preprocess_images_1024(images_ori)
    change_1024 = np.array(change_1024)
    # Query keypoints live in the padded 1024 frame of the query image.
    s0 = change_1024[0]
    q = query_points_ori * s0[:2] + s0[2:]
    S = len(shapes)
    return {
        "images": torch.zeros(1, S, 3, 8, 8),
        "images_1024": images_1024[None],
        "images_change_1024": change_1024[None],
        "images_change": np.tile([1.0, 1.0, 0.0, 0.0], (1, S, 1)),
        "images_shape_ori": np.array([shapes]),
        "indexes": torch.arange(S)[None],
        "query_points": torch.as_tensor(q, dtype=torch.float32)[None],
    }


def _expected_tracks(batch):
    """Normalized-identity tracks, in original pixels of every frame."""
    change = batch["images_change_1024"][0]
    shapes = batch["images_shape_ori"][0]
    q = batch["query_points"][0].numpy().astype(np.float64)
    crop_size = np.round(shapes[:, ::-1] * change[:, :2])  # (S, 2) as (w, h)
    corner0 = q - change[0, 2:] + 0.5
    out = []
    for j in range(len(shapes)):
        p = corner0 / crop_size[0] * crop_size[j] - 0.5 + change[j, 2:]
        out.append((p - change[j, 2:]) / change[j, :2])
    return np.stack(out)


@pytest.mark.parametrize("frames_per_batch", [1, 2, 8])
def test_flexglue_tracks_follow_crops_and_half_pixel(frames_per_batch):
    # landscape query, portrait and smaller landscape neighbours
    shapes = [(600, 800), (400, 300), (300, 400)]
    query_ori = np.array(
        [[10.0, 20.0], [400.0, 300.0], [790.0, 590.0], [100.0, 500.0]]
    )
    batch = _make_batch(shapes, query_ori)
    matcher = FakeFlexGlue()
    inference = FlexGlueTrackInference(
        matcher, device="cpu", frames_per_batch=frames_per_batch
    )

    out = inference.predict(batch)

    assert out["track"].shape == (1, 3, 4, 2)
    assert out["vis"].shape == out["conf"].shape == (1, 3, 4)
    np.testing.assert_allclose(
        out["track"][0].numpy(), _expected_tracks(batch), atol=1e-3
    )
    # the query frame tracks itself, in its original pixels
    np.testing.assert_allclose(out["track"][0, 0].numpy(), query_ori, atol=1e-3)
    # every non-query frame is matched exactly once
    assert sum(matcher.calls) == len(shapes) - 1
    assert max(matcher.calls) <= frames_per_batch


def test_flexglue_vis_gates_on_validity_and_threshold():
    shapes = [(600, 800), (600, 800)]
    query_ori = np.array([[10.0, 20.0], [400.0, 300.0], [700.0, 100.0]])
    batch = _make_batch(shapes, query_ori)
    # reject the first keypoint (x ~ 13 px in the crop)
    inference = FlexGlueTrackInference(
        FakeFlexGlue(reject_below_x=50.0), device="cpu"
    )

    out = inference.predict(batch)

    vis = out["vis"][0, 1]
    conf = out["conf"][0, 1]
    assert vis[0] == 0.0  # invalid (cycle / border check)
    assert vis[1] == pytest.approx(0.7)  # valid
    assert vis[2] == 0.0  # below filter_threshold
    assert conf[2] == pytest.approx(0.05)  # raw confidence is kept
    assert torch.all(out["vis"][0, 0] == 1.0)


def test_flexglue_query_frame_outside_crop_is_invisible():
    # Portrait query: the 1024 canvas pads left/right by 128 px.
    shapes = [(400, 300), (400, 300)]
    batch = _make_batch(shapes, np.array([[150.0, 200.0]]))
    # a keypoint detected inside the left padding
    batch["query_points"] = torch.cat(
        [batch["query_points"], torch.tensor([[[5.0, 500.0]]])], dim=1
    )
    out = FlexGlueTrackInference(FakeFlexGlue(), device="cpu").predict(batch)
    assert out["vis"][0, 0].tolist() == [1.0, 0.0]


def test_dummy_tracks_skip_the_matcher():
    batch = _make_batch([(600, 800), (600, 800)], np.array([[10.0, 20.0]]))
    out = FlexGlueTrackInference(None, device="cpu").predict(
        batch, use_dummy_tracks=True
    )
    assert out["track"].shape == (1, 2, 1, 2)
    assert torch.all(out["vis"] == 1.0)


def test_create_track_inference():
    assert isinstance(
        create_track_inference("flexglue", None, "cpu", frames_per_batch=2),
        FlexGlueTrackInference,
    )
    assert isinstance(
        create_track_inference("vggsfm", None, "cpu"), VGGSfMTrackInference
    )
    with pytest.raises(ValueError):
        create_track_inference("cotracker", None, "cpu")
