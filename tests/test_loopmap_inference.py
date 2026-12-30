import pytest
import torch

import thirdparty.path_to_thirdparty  # noqa: F401
from gluemap.estimators.covisibility_extraction import CovisibilityExtraction
from gluemap.ff_inference.local_inference import create_local_inference
from gluemap.utils.load_fn import (
    backbone_image_size,
    calculate_image_shapes,
    load_and_preprocess_images_inner,
)


@pytest.fixture
def tiny_loopmap():
    """A small random LoopMap that decodes valid cameras."""
    from loopmap import LoopMap

    torch.manual_seed(0)
    model = LoopMap(
        embed_dim=64,
        depth=4,
        num_heads=4,
        register_attention_block_indices=[1],
        cached_layer_indices=(0, 1, 2, 3),
    )
    camera_output = [
        module
        for module in model.camera_head.modules()
        if isinstance(module, torch.nn.Linear)
    ][-1]
    with torch.no_grad():
        # Nonzero quaternions and fields of view.
        camera_output.bias[3] += 1.0
        camera_output.bias[7:9] += 1.0
    return model.eval()


def test_loopmap_predictions_follow_the_backbone_contract(tiny_loopmap):
    images = torch.rand(1, 3, 3, 32, 48)
    inference = create_local_inference(tiny_loopmap, "loopmap", device="cpu")

    predictions = inference.predict({"images": images})

    assert predictions["depth"].shape == (1, 3, 32, 48, 1)
    assert predictions["depth_conf"].shape == (1, 3, 32, 48)
    assert predictions["extrinsics"].shape == (1, 3, 4, 4)
    assert predictions["intrinsics"].shape == (1, 3, 3, 3)
    torch.testing.assert_close(
        predictions["extrinsics"][0, 0], torch.eye(4), atol=1e-5, rtol=0
    )
    # Later stages update the predictions in place.
    assert not any(value.is_inference() for value in predictions.values())
    # GLUEMAP's cameras and depth give the world points LoopMap computes.
    points = CovisibilityExtraction()._convert_from_depth_to_world_points(
        predictions["depth"],
        predictions["extrinsics"],
        predictions["intrinsics"],
    )
    expected = inference.mapper.loop(images[0]).stop_result.points
    torch.testing.assert_close(points[0], expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("chosen_model", ["pi3", "loopmap"])
def test_virtual_tracks_start_at_the_patch_centers(chosen_model):
    image_size, patch_size = backbone_image_size(chosen_model)
    height, width = 24 * patch_size, image_size
    extrinsics = torch.eye(4).repeat(1, 2, 1, 1)
    extrinsics[0, 1, 0, 3] = 0.1
    intrinsics = torch.tensor(
        [[400.0, 0, width / 2], [0, 400.0, height / 2], [0, 0, 1]]
    ).repeat(1, 2, 1, 1)

    _, _, _, tracks, _, _ = CovisibilityExtraction(patch_size=patch_size).main(
        {
            "depth": torch.full((1, 2, height, width, 1), 2.0),
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
        }
    )

    x = torch.arange(patch_size // 2, width, patch_size)
    y = torch.arange(patch_size // 2, height, patch_size)
    centers = torch.cartesian_prod(y, x).flip(-1).float()
    torch.testing.assert_close(tracks[0, 0], centers, atol=1e-2, rtol=0)


@pytest.mark.parametrize("chosen_model", ["pi3", "loopmap"])
@pytest.mark.parametrize("force_square", [False, True])
def test_resize_parameters_match_the_model_input(chosen_model, force_square):
    image_size, patch_size = backbone_image_size(chosen_model)
    images, _, changes = load_and_preprocess_images_inner(
        [torch.rand(3, 426, 640)],
        image_size=image_size,
        patch_size=patch_size,
        force_square=force_square,
    )

    assert images.shape[-1] == image_size
    assert images.shape[-2] % patch_size == 0
    assert calculate_image_shapes([(426, 640)], images.shape[-2:]) == changes
