import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from gluemap.controllers.image_retrieval import SaladRetrievalPipeline
from gluemap.controllers.twoview_inference import TwoViewInferencePipeline


def _args(path, mode):
    return argparse.Namespace(
        curr_path=str(path),
        curr_processed=None,
        images_path=str(path),
        distributed=False,
        force_load=True,
        orientation_mode=mode,
    )


def _dataset(path):
    return argparse.Namespace(
        images_path=[str(path)] * 3,
        images_list=["a.jpg", "b.jpg", "c.jpg"],
        images_shape_ori=[(8, 8)] * 3,
        quarter_turns_ccw=[0] * 3,
        image_size=512,
        patch_size=16,
        force_square=True,
        pairs=np.array([[0, 1], [0, 2]]),
    )


@pytest.mark.parametrize("matching_pairs", [False, True])
def test_twoview_migrates_only_matching_pairs(tmp_path, matching_pairs):
    stage = TwoViewInferencePipeline(
        _args(tmp_path, "NONE"), 1, 0, "twoview_result.pth", device="cpu"
    )
    dataset = _dataset(tmp_path)
    pairs = dataset.pairs if matching_pairs else dataset.pairs[::-1].copy()
    path = tmp_path / stage.file_name
    scores = torch.tensor([0.5, 0.8])
    torch.save({"pairs": pairs, "scores": scores}, path)
    original = path.read_bytes()

    if not matching_pairs:
        with pytest.raises(RuntimeError, match="--rerun_from=twoview"):
            stage.run(dataset)
        assert path.read_bytes() == original
        return

    predictions, _ = stage.run(dataset)
    torch.testing.assert_close(predictions["scores"], scores)
    saved = torch.load(path, weights_only=False)
    assert "cache_key" in saved
    np.testing.assert_array_equal(saved["predictions"]["pairs"], dataset.pairs)


@pytest.mark.parametrize("force_load", [False, True])
def test_retrieval_preserves_legacy_cache_until_explicit_rerun(
    tmp_path, monkeypatch, force_load
):
    Image.new("RGB", (8, 8)).save(tmp_path / "a.jpg")
    args = _args(tmp_path, "EXIF")
    args.force_load = force_load
    stage = SaladRetrievalPipeline(args, 1, 0, device="cpu")
    path = tmp_path / stage.file_name
    torch.save(torch.ones(1, 2), path)
    original = path.read_bytes()

    with pytest.raises(RuntimeError, match="--rerun_from=retrieval"):
        stage.run()
    assert path.read_bytes() == original

    monkeypatch.setattr(
        stage, "_compute_descriptors", lambda *_: torch.zeros(1, 2)
    )
    args.rerun_from = "retrieval"
    stage.run()
    saved = torch.load(path, weights_only=True)
    assert "cache_key" in saved
    torch.testing.assert_close(saved["predictions"], torch.zeros(1, 2))


def _exercise_distributed_cache(rank, directory):
    path = Path(directory)
    torch.distributed.init_process_group(
        "gloo",
        init_method=(path / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        args = _args(path, "EXIF")
        args.distributed = True
        retrieval = SaladRetrievalPipeline(args, 2, rank, device="cpu")
        twoview = TwoViewInferencePipeline(
            args, 2, rank, "twoview_result.pth", device="cpu"
        )
        dataset = _dataset(path)
        with pytest.raises(RuntimeError, match="--rerun_from=retrieval"):
            retrieval.run()
        with pytest.raises(RuntimeError, match="--rerun_from=twoview"):
            twoview.run(dataset)

        args.orientation_mode = "NONE"
        retrieval.run()
        outputs, _ = twoview.run(dataset)
        torch.testing.assert_close(outputs["scores"], torch.tensor([0.5, 0.8]))
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available()
    or not torch.distributed.is_gloo_available(),
    reason="requires the Gloo distributed backend",
)
def test_distributed_legacy_cache_errors_and_migration(tmp_path):
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        Image.new("RGB", (8, 8)).save(tmp_path / name)
    descriptors = tmp_path / "salad_descriptors.pt"
    pairs = tmp_path / "twoview_result.pth"
    torch.save(torch.ones(3, 2), descriptors)
    torch.save(
        {"pairs": _dataset(tmp_path).pairs, "scores": torch.tensor([0.5, 0.8])},
        pairs,
    )

    torch.multiprocessing.spawn(
        _exercise_distributed_cache, args=(str(tmp_path),), nprocs=2
    )

    assert "cache_key" in torch.load(descriptors, weights_only=True)
    assert "cache_key" in torch.load(pairs, weights_only=False)
