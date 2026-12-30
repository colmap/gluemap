import argparse
import shutil
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from gluemap.controllers.image_retrieval import SaladRetrievalPipeline
from gluemap.controllers.twoview_inference import TwoViewInferencePipeline
from gluemap.utils.inference_cache import (
    dataset_cache_key,
    load_inference_cache,
    save_inference_cache,
)


def _args(path, mode):
    return argparse.Namespace(
        curr_path=str(path),
        curr_processed=None,
        images_path=str(path),
        distributed=False,
        force_load=True,
        orientation_mode=mode,
    )


def _save_image(path, orientation=None):
    exif = Image.Exif()
    if orientation is not None:
        exif[274] = orientation
    Image.new("RGB", (8, 8)).save(path, exif=exif)


def _dataset(path, turns=0):
    return argparse.Namespace(
        images_path=[str(path)] * 3,
        images_list=["a.jpg", "b.jpg", "c.jpg"],
        images_shape_ori=[(8, 8)] * 3,
        quarter_turns_ccw=[turns, 0, 0],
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
    _save_image(tmp_path / "a.jpg", orientation=6)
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


def test_untagged_images_reuse_legacy_caches_in_exif_mode(tmp_path):
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        _save_image(tmp_path / name)
    args = _args(tmp_path, "EXIF")
    retrieval = SaladRetrievalPipeline(args, 1, 0, device="cpu")
    twoview = TwoViewInferencePipeline(
        args, 1, 0, "twoview_result.pth", device="cpu"
    )
    dataset = _dataset(tmp_path)
    scores = torch.tensor([0.5, 0.8])
    torch.save(torch.ones(3, 2), tmp_path / retrieval.file_name)
    torch.save(
        {"pairs": dataset.pairs, "scores": scores},
        tmp_path / twoview.file_name,
    )

    retrieval.run()
    predictions, _ = twoview.run(dataset)

    torch.testing.assert_close(predictions["scores"], scores)
    for name in (retrieval.file_name, twoview.file_name):
        assert "cache_key" in torch.load(tmp_path / name, weights_only=False)


def test_retrieval_cache_survives_moving_the_dataset(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    _save_image(images / "a.jpg")
    args = _args(tmp_path, "EXIF")
    args.images_path = str(images)
    stage = SaladRetrievalPipeline(args, 1, 0, device="cpu")
    monkeypatch.setattr(
        stage, "_compute_descriptors", lambda *_: torch.zeros(1, 2)
    )
    stage.run()

    monkeypatch.setattr(
        stage,
        "_compute_descriptors",
        lambda *_: pytest.fail("expected a cache hit"),
    )
    shutil.move(images, tmp_path / "moved")
    args.images_path = f"{tmp_path}/moved/"
    stage.run()

    _save_image(tmp_path / "moved" / "b.jpg")
    with pytest.raises(RuntimeError, match="--rerun_from=retrieval"):
        stage.run()


def test_twoview_cache_survives_moving_but_not_changed_pairs(tmp_path):
    stage = TwoViewInferencePipeline(
        _args(tmp_path, "EXIF"), 1, 0, "twoview_result.pth", device="cpu"
    )
    dataset = _dataset(tmp_path)
    path = tmp_path / stage.file_name
    key = dataset_cache_key(dataset, dataset.pairs.tolist())
    save_inference_cache(path, key, {"value": 1})
    original = path.read_bytes()

    dataset.images_path = ["/moved"] * 3
    assert stage.run(dataset)[0] == {"value": 1}

    dataset.pairs = dataset.pairs[:1]
    with pytest.raises(RuntimeError, match="--rerun_from=twoview"):
        stage.run(dataset)
    assert path.read_bytes() == original


def test_mismatch_suggests_rerun_only_for_stages_that_support_it(tmp_path):
    path = tmp_path / "cache.pth"
    save_inference_cache(path, "old", {"value": 1})

    with pytest.raises(RuntimeError, match="Remove the file to recompute"):
        load_inference_cache(path, "new", enabled=True)
    with pytest.raises(RuntimeError, match="--rerun_from=star"):
        load_inference_cache(path, "new", enabled=True, cache_stage="star")


def test_cache_file_has_regular_permissions(tmp_path):
    regular = tmp_path / "regular"
    regular.touch()
    path = tmp_path / "cache.pth"
    save_inference_cache(path, "key", {})
    assert path.stat().st_mode == regular.stat().st_mode
    assert sorted(tmp_path.iterdir()) == [path, regular]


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
        with pytest.raises(RuntimeError, match="--rerun_from=retrieval"):
            retrieval.run()
        with pytest.raises(RuntimeError, match="--rerun_from=twoview"):
            twoview.run(_dataset(path, turns=3))

        args.orientation_mode = "NONE"
        retrieval.run()
        outputs, _ = twoview.run(_dataset(path))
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
        _save_image(tmp_path / name, orientation=6)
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
