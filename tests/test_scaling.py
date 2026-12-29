"""Unit tests for gluemap.math.scaling coordinate transformations."""

import numpy as np
import torch

from gluemap.math.scaling import (
    keep_inframes,
    rescale_tracks_single,
    standardize_query_points,
)


def test_keep_inframes_boundary_behavior():
    H, W = 100, 200
    image_shape_ori = {0: (H, W)}
    # tracks shape (1, n_inner, K, 2): n_inner=1, K=4 sample points.
    tracks = torch.tensor(
        [[[[0.0, 0.0], [W - 1, H - 1], [W, H - 1], [-0.5, 50.0]]]],
        dtype=torch.float32,
    )
    vis = torch.ones(1, 1, 4, dtype=torch.float32)
    predictions_dict = {
        "indexes": [[0]],
        "tracks": [tracks],
        "vis": [vis],
    }
    keep_inframes(predictions_dict, image_shape_ori, indexes=[0])

    vis_out = predictions_dict["vis"][0][0, 0]
    # (0,0) inside, (W-1,H-1) inside, (W,H-1) outside (x>=W),
    # (-0.5,50) outside (x<0).
    assert vis_out[0].item() == 1.0
    assert vis_out[1].item() == 1.0
    assert vis_out[2].item() == 0.0
    assert vis_out[3].item() == 0.0


def test_standardize_then_rescale_single_round_trip():
    rng = np.random.default_rng(0)
    pts_orig = torch.from_numpy(rng.uniform(-50, 50, size=(20, 2)))
    image_change = (1.5, 2.0, 10.0, -5.0)

    pts = pts_orig.clone()
    pts = standardize_query_points(pts, image_change)
    pts = rescale_tracks_single(pts, image_change)
    np.testing.assert_allclose(pts.numpy(), pts_orig.numpy(), atol=1e-12)


def test_rescale_single_then_standardize_round_trip():
    rng = np.random.default_rng(1)
    pts_orig = torch.from_numpy(rng.uniform(-50, 50, size=(1, 30, 2)))
    image_change = (0.7, 1.3, 4.0, -2.0)

    pts = pts_orig.clone()
    pts = rescale_tracks_single(pts, image_change)
    pts = standardize_query_points(pts, image_change)
    np.testing.assert_allclose(pts.numpy(), pts_orig.numpy(), atol=1e-12)
