import argparse

import numpy as np
import pytest
import torch

from gluemap.controllers.gluemap_impl import GluemapPipeline
from gluemap.controllers.star_inference import (
    BatchInferenceStar,
    StarInferencePipeline,
)
from gluemap.utils.load_fn import calculate_image_shapes


def test_virtual_tracks_are_restored_once_with_tracker_predictions(monkeypatch):
    stored_shapes = [(44, 56), (44, 56)]
    canvas_size = 84
    changes = calculate_image_shapes(stored_shapes, (canvas_size, canvas_size))
    poses = torch.eye(4).repeat(1, 2, 1, 1)
    poses[0, 1, 0, 3] = 0.1
    intrinsics = torch.tensor(
        [[50.0, 0, 42.0], [0, 55.0, 42.0], [0, 0, 1.0]]
    ).repeat(1, 2, 1, 1)

    def predict_images(batch, *, use_dummy_tracks, include_track):
        return (
            {
                "depth": torch.full((1, 2, canvas_size, canvas_size, 1), 2.0),
                "extrinsics": poses,
                "intrinsics": intrinsics,
                "track": torch.full((1, 2, 1, 2), 42.0),
                "vis": torch.ones(1, 2, 1),
                "conf": torch.ones(1, 2, 1),
            },
            0.0,
            0.0,
        )

    inference = BatchInferenceStar(torch.nn.Identity(), device="cpu")
    monkeypatch.setattr(inference, "_predict_images", predict_images)
    outputs = inference.main(
        {
            "indexes": torch.tensor([[0, 1]]),
            "images_change": torch.tensor([changes]),
        }
    )
    predictions = {key: [value] for key, value in outputs.items()}
    GluemapPipeline.restore_image_shape(predictions, changes, stored_shapes)

    camera_points = outputs["points3d_virtual"][0] @ poses[0, :, :3, :3].mT
    camera_points += poses[0, :, None, :3, 3]
    pixels = camera_points @ predictions["intrinsics"][0][0].mT
    expected = pixels[..., :2] / pixels[..., 2:]
    torch.testing.assert_close(predictions["tracks_virtual"][0][0], expected)


@pytest.mark.parametrize("already_in_model_frame", [False, True])
def test_star_cache_migration_reprojects_virtual_tracks(
    tmp_path, already_in_model_frame
):
    path = tmp_path / "star_result.pth"
    expected = torch.tensor([[[[4.0, 6.0]]]])
    saved_tracks = expected if already_in_model_frame else expected / 2
    mask = torch.ones(1, 1, 1, dtype=torch.bool)
    torch.save(
        {
            "indexes": [[0]],
            "points3d_virtual": [torch.tensor([[[4.0, 6.0, 1.0]]])],
            "extrinsics": [torch.eye(4).view(1, 1, 4, 4)],
            "intrinsics": [torch.eye(3).view(1, 1, 3, 3)],
            "tracks_virtual": [saved_tracks],
            "valid_virtual": [mask],
        },
        path,
    )
    args = argparse.Namespace(
        force_load=True, curr_path=str(tmp_path), orientation_mode="NONE"
    )
    dataset = argparse.Namespace(
        images_path=[str(tmp_path)],
        images_list=["img.jpg"],
        images_shape_ori=[(48, 64)],
        quarter_turns_ccw=[0],
        image_size=518,
        patch_size=14,
        force_square=True,
        stars=[np.array([0])],
    )
    pipeline = StarInferencePipeline(args, 1, 0, path.name, device="cpu")

    loaded, _ = pipeline.run(dataset)

    torch.testing.assert_close(loaded["tracks_virtual"][0], expected)
    torch.testing.assert_close(loaded["valid_virtual"][0], mask)
    saved = torch.load(path, weights_only=True)
    assert "cache_key" in saved
    torch.testing.assert_close(
        saved["predictions"]["tracks_virtual"][0], expected
    )
    args.orientation_mode = "EXIF"
    loaded, _ = pipeline.run(dataset)
    torch.testing.assert_close(loaded["tracks_virtual"][0], expected)
