"""Tests for the FlexGlue-first pipeline: match pairs, select pairs, map.

A stand-in matcher replaces FlexGlue, so no weights are needed: it matches
keypoints at the same normalized position in both images.
"""

import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pycolmap
import pytest
import torch
from PIL import Image

from gluemap.controllers import (
    flexglue_matching,
    gluemap_impl,
    pair_selection,
)
from gluemap.controllers.flexglue_matching import (
    FlexGlueMatchingPipeline,
    PairIndexDataset,
)
from gluemap.controllers.gluemap_impl import GluemapPipeline
from gluemap.controllers.star_collection import run_star_collection
from gluemap.controllers.star_inference import StarInferencePipeline
from gluemap.estimators.flexglue_matching import (
    FlexGlueMatcher,
    ImageDescription,
)
from gluemap.estimators.pair_matches import PairMatches
from gluemap.estimators.track_establishment import TrackEstablishment
from gluemap.utils import model_loader
from gluemap.utils.colmap import sift_database_has_pairs
from gluemap.utils.frame_conversion import rotated_hw
from gluemap.utils.load_fn import (
    load_and_preprocess_images_1024,
)


class FakeExtractor:
    """Returns fixed keypoints, given as normalized positions."""

    def __init__(self, normalized):
        self.normalized = torch.as_tensor(normalized, dtype=torch.float32)

    def extract(self, image):
        # The white padding (1.0) must have been cropped off.
        assert image.max() < 1.0
        size = torch.tensor([image.shape[-1], image.shape[-2]])
        # ALIKED puts pixel centers at integer coordinates.
        return {"keypoints": (self.normalized * size - 0.5)[None]}


class FakeFlexGlue(torch.nn.Module):
    """Matches keypoints at the same normalized position."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.conf = SimpleNamespace(describe_resize=(512, 512))
        self.batch_sizes = []

    def descriptor(self, data, resize):
        crops = data["image"]
        sizes = [[c.shape[-1], c.shape[-2]] for c in crops]
        # the feature encodes the image content, to check pairing
        features = torch.stack(
            [c.mean().expand(4, *(s // 8 for s in resize)) for c in crops]
        )
        return {
            "features": features,
            "image_size": torch.tensor(sizes, dtype=torch.float32),
        }

    def match(self, data0, data1, sparse=False):
        assert sparse
        self.batch_sizes.append(len(data0["keypoints"]))
        norm0, norm1 = (
            d["keypoints"] / d["image_size"][:, None] for d in (data0, data1)
        )
        dist = torch.cdist(norm0, norm1)
        value, index = dist.min(-1)
        matches0 = torch.where(value < 1e-3, index, -1)
        return {
            "matches0": matches0,
            "matching_scores0": torch.where(matches0 >= 0, 0.7, 0.0),
            "covisibility_score": (
                data0["features"].mean((1, 2, 3))
                * data1["features"].mean((1, 2, 3))
            ),
        }


def make_args(tmp_path, **kwargs):
    defaults = {
        "tracker": "flexglue",
        "use_dummy_tracks": False,
        "flexglue_min_covisibility": 0.5,
        "flexglue_covisibility_lower_bound": 0.3,
        "flexglue_pairs_per_batch": 2,
        "valid_dg_threshold": 0.8,
        "flexglue_max_num_keypoints": 16,
        "num_workers": 0,
        "distributed": False,
        "force_load": False,
        "curr_path": str(tmp_path),
        "temp_path": str(tmp_path / "tmp"),
        "images_path": str(tmp_path),
        "chosen_model": "pi3",
    }
    return Namespace(**{**defaults, **kwargs})


def make_dataset_pair(shapes, pairs, intrinsics_mapping=None, turns=None):
    """In-memory two-view dataset of gray images with stored (H, W) ``shapes``.

    ``turns`` are the quarter turns that make the stored images upright.
    """
    from gluemap.datasets.base import DemoBaseDataset

    dataset = DemoBaseDataset(Namespace(camera_model="PINHOLE"))
    num = len(shapes)
    dataset.images_list = [f"img{i}.png" for i in range(num)]
    dataset.images_path = ["/nonexistent"] * num
    dataset.images_shape_ori = list(shapes)
    dataset.quarter_turns_ccw = list(turns or [0] * num)
    dataset.images_unresized = [
        torch.full((3, h, w), 0.5 + 0.1 * i)
        for i, (h, w) in enumerate(dataset.images_shape_upright)
    ]
    dataset.force_square = True
    dataset.has_preloaded = True
    dataset.images_1024, dataset.images_change_1024 = (
        load_and_preprocess_images_1024(dataset.images_unresized)
    )
    dataset.images = dataset.images_1024
    dataset.images_change = dataset.images_change_1024
    dataset.pairs = np.array(pairs, dtype=np.int64)
    dataset.intrinsics_mapping = intrinsics_mapping or {
        i: i for i in range(num)
    }
    return dataset


# ------------------------------------------------------------------ matcher


@pytest.mark.parametrize("shape", [(60, 80), (80, 60), (50, 50)])
def test_describe_returns_original_pixels_in_colmap_convention(shape):
    normalized = [[0.25, 0.5], [0.9, 0.1]]
    images, change = load_and_preprocess_images_1024(
        [torch.full((3, *shape), 0.5)]
    )
    matcher = FlexGlueMatcher(
        FakeFlexGlue(), "cpu", extractor=FakeExtractor(normalized)
    )
    description, keypoints = matcher.describe(images[0], change[0], shape)

    # corner origin: normalized position times the image size, no offset
    expected = np.array(normalized) * np.array([shape[1], shape[0]])
    np.testing.assert_allclose(keypoints.numpy(), expected, atol=1e-4)
    assert description.features.dtype == torch.float16
    assert max(description.image_size.tolist()) == 1024


def describe_points(points, size=(512.0, 512.0), seed=0):
    gen = torch.Generator().manual_seed(seed)
    return ImageDescription(
        features=torch.randn(256, 16, 16, generator=gen).half(),
        image_size=torch.tensor(size),
        keypoints=torch.as_tensor(points, dtype=torch.float32),
    )


def test_match_handles_unequal_and_missing_keypoints():
    images0 = [
        describe_points([[10, 10], [100, 50], [300, 200]]),
        describe_points([[10, 10]]),
        describe_points(torch.zeros(0, 2)),
    ]
    images1 = [
        describe_points([[300, 200]]),
        describe_points([[200, 200], [10, 10], [50, 50], [60, 60]]),
        describe_points([[10, 10]]),
    ]
    matcher = FlexGlueMatcher(FakeFlexGlue(), "cpu", extractor=object())
    covisibility, matches, scores = matcher.match(images0, images1)
    assert covisibility.shape == (3,)
    assert [m.tolist() for m in matches] == [[[2, 0]], [[0, 1]], []]
    assert [len(s) for s in scores] == [1, 1, 0]


def test_padding_does_not_change_real_flexglue_matches():
    path = Path(__file__).parents[1] / "thirdparty" / "flexglue"
    if not (path / "flexglue").exists():
        pytest.skip("flexglue submodule is not initialized")
    sys.path.append(str(path))
    from flexglue import FlexGlue

    torch.manual_seed(0)
    model = FlexGlue(
        weights=None,
        describe=False,
        n_layers=1,
        mp=None,
        filter_threshold=0.0,
        max_distance_px=1e4,  # keep all mutual nearest neighbors
    ).eval()
    matcher = FlexGlueMatcher(model, "cpu", extractor=object())
    gen = torch.Generator().manual_seed(1)

    def points(n):
        return torch.rand(n, 2, generator=gen) * 510 + 1

    small = (
        describe_points(points(20), seed=2),
        describe_points(points(35), seed=3),
    )
    large = (
        describe_points(points(90), seed=4),
        describe_points(points(80), seed=5),
    )
    covis, matches, scores = matcher.match([small[0]], [small[1]])
    covis_b, matches_b, scores_b = matcher.match(
        [small[0], large[0]], [small[1], large[1]]
    )
    assert len(matches[0]) > 0
    assert matches[0].tolist() == matches_b[0].tolist()
    torch.testing.assert_close(scores[0], scores_b[0], atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(covis[0], covis_b[0], atol=1e-4, rtol=1e-3)


# ----------------------------------------------------------- matching stage


@pytest.fixture
def fake_matching(monkeypatch):
    """Run the matching stage on the CPU with the stand-in matcher."""
    normalized = [[0.2, 0.3], [0.5, 0.5], [0.8, 0.6]]

    def make_matcher(model, device, max_num_keypoints):
        assert max_num_keypoints == 16  # flexglue_max_num_keypoints
        return FlexGlueMatcher(
            model, device, extractor=FakeExtractor(normalized)
        )

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(flexglue_matching, "FlexGlueMatcher", make_matcher)
    return {"flexglue": FakeFlexGlue()}


ALL_PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
SHAPES = [(60, 80), (80, 60), (50, 70), (60, 80)]


def test_matching_stage_outputs_and_cache(tmp_path, fake_matching):
    dataset_pair = make_dataset_pair(SHAPES, ALL_PAIRS[:5])
    args = make_args(tmp_path, force_load=True)
    outputs, timing = flexglue_matching.run_flexglue_matching(
        args, dataset_pair, 1, 0, preloaded_models=fake_matching
    )
    assert fake_matching["flexglue"].batch_sizes == [2, 2, 1]
    assert outputs["scores"].shape == (5,)
    assert all(
        m.tolist() == [[0, 0], [1, 1], [2, 2]] for m in outputs["matches"]
    )
    np.testing.assert_allclose(
        outputs["keypoints"][1].numpy(),
        [[12, 24], [30, 40], [48, 48]],
        atol=1e-3,
    )
    assert timing["total"] >= timing["describe"]

    cached, _ = flexglue_matching.run_flexglue_matching(
        args, dataset_pair, 1, 0, preloaded_models=fake_matching
    )
    assert fake_matching["flexglue"].batch_sizes == [2, 2, 1]  # not run again
    torch.testing.assert_close(cached["scores"], outputs["scores"])

    dataset_pair.pairs = dataset_pair.pairs[1:]
    with pytest.raises(RuntimeError, match="--rerun_from=twoview"):
        flexglue_matching.run_flexglue_matching(
            args, dataset_pair, 1, 0, preloaded_models=fake_matching
        )


@pytest.mark.parametrize("same_pairs", [False, True])
def test_unkeyed_match_cache_is_reused_only_for_the_same_pairs(
    tmp_path, fake_matching, same_pairs
):
    dataset_pair = make_dataset_pair(SHAPES, ALL_PAIRS)
    args = make_args(tmp_path, force_load=True)
    pairs = ALL_PAIRS if same_pairs else ALL_PAIRS[::-1]
    saved = flexglue_outputs(pairs, [0.9] * len(pairs), len(SHAPES))
    torch.save(saved, tmp_path / "flexglue_matches.pth")
    if not same_pairs:
        with pytest.raises(RuntimeError, match="--rerun_from=twoview"):
            flexglue_matching.run_flexglue_matching(
                args, dataset_pair, 1, 0, preloaded_models=fake_matching
            )
        return
    outputs, _ = flexglue_matching.run_flexglue_matching(
        args, dataset_pair, 1, 0, preloaded_models=fake_matching
    )
    assert fake_matching["flexglue"].batch_sizes == []  # not run
    torch.testing.assert_close(outputs["scores"], saved["scores"])


class DarkSpotExtractor:
    """Returns the center of the dark spot, as ALIKED would."""

    def extract(self, image):
        assert image.max() < 1.0  # no white padding
        weight = (0.5 - image[0].mean(0)).clamp(min=0)
        y, x = torch.meshgrid(
            *(torch.arange(n, dtype=torch.float32) for n in weight.shape),
            indexing="ij",
        )
        center = torch.stack([(weight * x).sum(), (weight * y).sum()])
        return {"keypoints": (center / weight.sum())[None, None]}


@pytest.mark.parametrize("mode", ["EXIF", "NONE"])
@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_keypoints_are_in_the_stored_image_frame(
    tmp_path, monkeypatch, orientation, mode
):
    """A spot keeps its stored position, however the image is turned."""
    from gluemap.datasets.base import DemoBaseDataset

    pixels = np.full((40, 60, 3), 180, dtype=np.uint8)
    pixels[10:14, 20:26] = 20  # center (23, 12), corner origin
    exif = Image.Exif()
    exif[274] = orientation
    Image.fromarray(pixels).save(tmp_path / "tagged.png", exif=exif)
    Image.fromarray(pixels).save(tmp_path / "untagged.png")

    args = make_args(tmp_path, orientation_mode=mode)
    dataset = DemoBaseDataset(args)
    dataset.images_list = ["tagged.png", "untagged.png"]
    dataset.images_path = [str(tmp_path)] * 2
    dataset._preload_images(args)
    dataset.pairs = np.array([[0, 1]])
    turned = mode == "EXIF" and orientation in (6, 8)
    assert dataset.images_shape_upright[0] == rotated_hw(40, 60, int(turned))

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(
        flexglue_matching,
        "FlexGlueMatcher",
        lambda model, device, **_: FlexGlueMatcher(
            model, device, extractor=DarkSpotExtractor()
        ),
    )
    outputs, _ = flexglue_matching.run_flexglue_matching(
        args, dataset, 1, 0, preloaded_models={"flexglue": FakeFlexGlue()}
    )
    for keypoints in outputs["keypoints"]:
        np.testing.assert_allclose(keypoints.numpy(), [[23, 12]], atol=0.05)


def test_matching_shards_merge_to_the_single_process_result(
    tmp_path, fake_matching, monkeypatch
):
    # The ranks run one after another here, so they cannot communicate.
    monkeypatch.setattr(torch.distributed, "all_gather_object", lambda *_: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_, **__: None)
    dataset = PairIndexDataset(make_dataset_pair(SHAPES, ALL_PAIRS))
    args = make_args(tmp_path)

    def run_shard(world_size, rank):
        pipeline = FlexGlueMatchingPipeline(
            args,
            world_size,
            rank,
            file_name=f"m{world_size}{rank}.pth",
            device="cpu",
            preloaded_models=fake_matching,
        )
        return pipeline, pipeline.run(dataset)[0]

    _, expected = run_shard(1, 0)
    shards = [run_shard(4, rank) for rank in range(4)]
    parts = [out for _, out in shards]
    order = [i for part in parts for i in part["pair_indexes"]]
    assert sorted(order) == list(range(len(ALL_PAIRS)))
    merged = shards[0][0]._merge_gathered_outputs(
        parts, np.argsort(order), len(dataset)
    )
    torch.testing.assert_close(merged["scores"], expected["scores"])
    for a, b in zip(merged["matches"], expected["matches"], strict=True):
        assert a.tolist() == b.tolist()


# -------------------------------------------------------------- pair matches


def chain_matches():
    """A-B and B-C matches that share keypoint 1 of B; A-C is unmatched."""
    keypoints = [
        torch.tensor([[1.5, 2.5], [10.0, 20.0]]),
        torch.tensor([[3.0, 3.0], [11.0, 21.0]]),
        torch.tensor([[12.0, 22.0]]),
    ]
    matches = {
        (0, 1): (torch.tensor([[1, 1]]), torch.tensor([0.9])),
        (1, 2): (torch.tensor([[1, 0]]), torch.tensor([0.8])),
    }
    return PairMatches(keypoints, matches)


def test_star_tracks_work_in_both_directions():
    tracks, vis, conf = chain_matches().star_tracks([1, 0, 2])
    assert tracks.shape == (1, 3, 2, 2)
    assert tracks[0, 0].tolist() == [[3.0, 3.0], [11.0, 21.0]]
    assert tracks[0, 1, 1].tolist() == [10.0, 20.0]
    assert tracks[0, 2, 1].tolist() == [12.0, 22.0]
    np.testing.assert_allclose(vis[0].numpy(), [[1, 1], [0, 0.9], [0, 0.8]])
    torch.testing.assert_close(vis, conf)


def test_from_outputs_orders_the_pair():
    outputs = {
        "pairs": np.array([[1, 0]]),
        "matches": [torch.tensor([[5, 7]])],
        "match_scores": [torch.tensor([0.5])],
        "keypoints": [],
    }
    index, _ = PairMatches.from_outputs(outputs).matches[(0, 1)]
    assert index.tolist() == [[7, 5]]


def test_tracks_chain_across_stars():
    predictions = {"indexes": [[0, 1], [1, 0, 2], [2, 1]]}
    chain_matches().attach_tracks(predictions)
    predictions["scores"] = dict(enumerate(predictions["vis"]))
    points3D, keypoints, *_ = TrackEstablishment().run(
        predictions, num_images=3, add_tracks=True, add_virtual_points=False
    )
    tracks = [
        sorted(
            (e.image_id, *keypoints[e.image_id][e.point2D_idx].tolist())
            for e in point.track.elements
        )
        for point in points3D.values()
    ]
    # No star contains images 0 and 2 together.
    assert tracks == [[(0, 10.0, 20.0), (1, 11.0, 21.0), (2, 12.0, 22.0)]]


def test_restrict_renumbers_images():
    restricted = chain_matches().restrict([1, 2])
    assert list(restricted.matches) == [(0, 1)]
    tracks, vis, _ = restricted.star_tracks([1, 0])
    assert tracks[0, 1, 0].tolist() == [11.0, 21.0]
    assert vis[0, 1, 0] == pytest.approx(0.8)


# ------------------------------------------------------------ pair selection


def flexglue_outputs(pairs, scores, num_images):
    """Every image i has keypoints (i, i) and (i+10, i); all pairs match."""
    return {
        "pairs": np.array(pairs, dtype=np.int64),
        "scores": torch.tensor(scores),
        "matches": [torch.tensor([[0, 0], [1, 1]])] * len(pairs),
        "match_scores": [torch.tensor([0.9, 0.9])] * len(pairs),
        "keypoints": [
            torch.tensor([[i, i], [i + 10, i]], dtype=torch.float32)
            for i in range(num_images)
        ],
    }


def test_low_covisibility_pairs_are_dropped(tmp_path):
    pairs = [(0, 1), (0, 2), (1, 2), (2, 3)]
    outputs = flexglue_outputs(pairs, [0.9, 0.3, 0.8, 0.6], 4)
    dataset = run_star_collection(
        make_dataset_pair(SHAPES, pairs), outputs, make_args(tmp_path)
    )
    assert dataset.pairs.tolist() == [[0, 1], [1, 2], [2, 3]]


def test_threshold_is_relaxed_only_to_connect_components(tmp_path):
    # (0, 2) lies inside a component, (2, 3) connects two.
    pairs = [(0, 1), (0, 2), (1, 2), (2, 3)]
    outputs = flexglue_outputs(pairs, [0.9, 0.35, 0.8, 0.35], 4)
    dataset = run_star_collection(
        make_dataset_pair(SHAPES, pairs), outputs, make_args(tmp_path)
    )
    assert dataset.pairs.tolist() == [[0, 1], [1, 2], [2, 3]]


@pytest.mark.parametrize("start", [0.3, 0.5, 0.8])
@pytest.mark.parametrize("score, num_images", [(0.31, 4), (0.29, 3), (0.15, 3)])
def test_threshold_never_drops_below_the_lower_bound(
    tmp_path, start, score, num_images
):
    pairs = [(0, 1), (1, 2), (0, 2), (2, 3)]
    outputs = flexglue_outputs(pairs, [0.9, 0.9, 0.9, score], 4)
    dataset = run_star_collection(
        make_dataset_pair(SHAPES, pairs),
        outputs,
        make_args(tmp_path, flexglue_min_covisibility=start),
    )
    assert len(dataset.images_list) == num_images


def test_doppelgangers_scores_keep_their_lower_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "gluemap.datasets.star.ALIKED",
        lambda **_: SimpleNamespace(eval=lambda: None),
    )
    pairs = [(0, 1), (1, 2), (2, 3)]
    outputs = flexglue_outputs(pairs, [0.9, 0.9, 0.15], 4)
    dataset = run_star_collection(
        make_dataset_pair(SHAPES, pairs),
        outputs,
        make_args(tmp_path, tracker="vggsfm"),
    )
    assert dataset.pairs.tolist() == [[0, 1], [1, 2], [2, 3]]


def test_no_accepted_pair_raises(tmp_path):
    pairs = [(0, 1), (2, 3)]
    outputs = flexglue_outputs(pairs, [0.01, 0.02], 4)
    with pytest.raises(RuntimeError, match="No image pair"):
        run_star_collection(
            make_dataset_pair(SHAPES, pairs), outputs, make_args(tmp_path)
        )


def test_flexglue_stars_load_no_query_points(tmp_path):
    pairs = [(0, 1), (1, 2), (2, 3)]
    dataset_pair = make_dataset_pair(SHAPES, pairs)
    dataset = run_star_collection(
        dataset_pair,
        flexglue_outputs(pairs, [0.9] * 3, 4),
        make_args(tmp_path),
    )
    assert dataset.query_extractors == []
    batch = dataset[0]
    images, *_ = load_and_preprocess_images_inner_for(dataset_pair, batch)
    assert batch["images"].shape == images.shape
    assert not {"images_1024", "query_points"} & set(batch)


def load_and_preprocess_images_inner_for(dataset_pair, batch):
    from gluemap.utils.load_fn import load_and_preprocess_images_inner

    return load_and_preprocess_images_inner(
        [dataset_pair.images_unresized[i] for i in batch["indexes"]]
    )


@pytest.mark.parametrize("tracker", ["flexglue", "vggsfm"])
def test_only_the_needed_models_run(tmp_path, monkeypatch, tracker):
    args = make_args(tmp_path, tracker=tracker)
    pairs = [(0, 1), (1, 2), (2, 3)]
    calls, loaded = [], []

    def fake_stage(name):
        def run(*_args, **_kwargs):
            calls.append(name)
            return flexglue_outputs(pairs, [0.9] * 3, 4), {"total": 0.0}

        return run

    def fake_load_models(_args, keys):
        loaded.append(set(keys))
        return {k: None for k in keys}, "cpu"

    monkeypatch.setattr(
        pair_selection, "run_flexglue_matching", fake_stage("flexglue")
    )
    monkeypatch.setattr(
        pair_selection, "run_twoview_inference", fake_stage("dg")
    )
    if tracker == "vggsfm":  # don't download the ALIKED weights
        monkeypatch.setattr(
            "gluemap.datasets.star.ALIKED",
            lambda **_: SimpleNamespace(eval=lambda: None),
        )
    dataset, _ = pair_selection.run_pair_selection(
        args, make_dataset_pair(SHAPES, pairs), 1, 0
    )
    assert calls == ["flexglue" if tracker == "flexglue" else "dg"]
    assert (dataset.pair_matches is not None) == (tracker == "flexglue")

    monkeypatch.setattr(model_loader, "load_models", fake_load_models)
    monkeypatch.setattr(
        "gluemap.controllers.star_inference.load_models", fake_load_models
    )
    model_loader.load_all_models(args)
    StarInferencePipeline(args, 1, 0, "star.pth")._load_models()
    if tracker == "flexglue":
        assert loaded == [{"salad", "pi3", "flexglue"}, {"pi3"}]
    else:
        assert loaded == [{"salad", "pi3", "dg", "vggsfm"}, {"pi3", "vggsfm"}]


# ------------------------------------------------------------ mapping inputs


def run_mapping(tmp_path, monkeypatch, tracker, turns=None, **kwargs):
    """Run postprocessing on a graph whose image 0 is disconnected.

    Global mapping, SIFT, snapping and refinement are stubbed out; what they
    receive is returned.
    """
    shapes = [(100, 200), (60, 80), (60, 80), (90, 120)]
    pairs = [(0, 1), (1, 2), (1, 3), (2, 3)]
    outputs = flexglue_outputs(pairs, [0.05, 0.9, 0.9, 0.9], 4)
    dataset_pair = make_dataset_pair(
        shapes,
        pairs,
        intrinsics_mapping={0: 0, 1: 1, 2: 1, 3: 2},
        turns=turns,
    )
    args = make_args(tmp_path, tracker=tracker, **kwargs)
    if tracker == "vggsfm":
        monkeypatch.setattr(
            "gluemap.datasets.star.ALIKED",
            lambda **_: SimpleNamespace(eval=lambda: None),
        )
    dataset = run_star_collection(dataset_pair, outputs, args)
    stars = [star.tolist() for star in dataset.stars]
    eye = torch.eye(3)
    predictions = {
        "indexes": [list(s) for s in stars],
        "intrinsics": [
            (eye * torch.tensor([50.0, 50.0, 1.0])).repeat(1, len(s), 1, 1)
            for s in stars
        ],
    }
    if tracker == "vggsfm":
        predictions["tracks"] = [torch.ones(1, len(s), 2, 2) for s in stars]
        predictions["vis"] = [torch.ones(1, len(s), 2) for s in stars]

    seen = {}

    class FakeGluer:
        def __init__(self, _args):
            pass

        def main(self, predictions, mapping, _model, num_images):
            seen["predictions"] = predictions
            rotations = {i: np.eye(3) for i in range(num_images)}
            centers = {i: np.full(3, float(i)) for i in range(num_images)}
            num_cameras = max(mapping.values()) + 1
            intrinsics = [
                torch.eye(3)[None] * (i + 1) for i in range(num_cameras)
            ]
            return rotations, centers, intrinsics, set(), predictions

    class FakeSnapping:
        def __init__(self, **_kwargs):
            pass

        def main(self, database, *_args):
            seen["snapping"] = Path(database).name

    def fake_sift(*a, **kw):
        seen["sift"] = (a[2], np.asarray(a[4]).tolist(), kw["database_name"])

    def fake_refinement(**kw):
        seen["refinement"] = kw
        return "out", {}

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        gluemap_impl, "collect_relative_rotations_ministar", lambda _: ({}, {})
    )
    monkeypatch.setattr(gluemap_impl, "GlobalGluer", FakeGluer)
    monkeypatch.setattr(
        gluemap_impl,
        "VirtualTrackPreparation",
        lambda: SimpleNamespace(main=lambda *_: None),
    )
    monkeypatch.setattr(gluemap_impl, "TrackSnapping", FakeSnapping)
    monkeypatch.setattr(gluemap_impl, "prepare_sift_database", fake_sift)
    monkeypatch.setattr(
        gluemap_impl, "run_refinement_pipeline", fake_refinement
    )
    GluemapPipeline.run_postprocessing(
        args, predictions, dataset_pair, dataset, pairs=np.array(pairs)
    )
    return seen, dataset, stars


@pytest.mark.parametrize("tracker", ["flexglue", "vggsfm"])
def test_disconnected_graph_keeps_image_metadata(
    tmp_path, monkeypatch, tracker
):
    seen, _, _ = run_mapping(tmp_path, monkeypatch, tracker)
    reconstruction = pycolmap.Reconstruction()
    reconstruction.read(str(tmp_path / "coarse"))
    found = {}
    for image in reconstruction.images.values():
        camera = reconstruction.cameras[image.camera_id]
        found[image.name] = (camera.height, camera.width, image.camera_id)
    assert found == {
        "img1.png": (60, 80, 1),
        "img2.png": (60, 80, 1),
        "img3.png": (90, 120, 2),
    }
    names, sift_pairs, _ = seen["sift"]
    assert names == ["img1.png", "img2.png", "img3.png"]
    assert sift_pairs == [[0, 1], [0, 2], [1, 2]]


@pytest.mark.parametrize("turns", [None, [0, 3, 0, 1]])
def test_flexglue_mapping_rescales_only_intrinsics(
    tmp_path, monkeypatch, turns
):
    seen, dataset, stars = run_mapping(
        tmp_path, monkeypatch, "flexglue", turns=turns
    )
    assert dataset.quarter_turns_ccw == (turns or [0] * 4)[1:]
    assert "snapping" not in seen
    assert seen["sift"][2] == "database_sift_flexglue.db"
    assert seen["refinement"]["sift_database_name"] == seen["sift"][2]
    predictions = seen["predictions"]
    for s, star in enumerate(stars):
        for k, image in enumerate(star):
            # original image ``image + 1``: keypoints are already in the
            # stored frame, so they are untouched
            original = float(image + 1)
            assert predictions["tracks"][s][0, k].tolist() == [
                [original, original],
                [original + 10, original],
            ]
            focal = predictions["intrinsics"][s][0, k, 0, 0].item()
            # the stored x axis is the upright y axis after an odd turn
            axis = dataset.quarter_turns_ccw[image] % 2
            scale = dataset.images_change[image][axis]
            assert focal == pytest.approx(50.0 / scale, rel=1e-5)


def test_sift_is_skipped_without_sift_tracks(tmp_path, monkeypatch):
    seen, _, _ = run_mapping(tmp_path, monkeypatch, "flexglue", track_mode="PV")
    assert "sift" not in seen
    assert seen["refinement"]["track_mode"] == "PV"


def test_vggsfm_mapping_still_snaps(tmp_path, monkeypatch):
    seen, _, _ = run_mapping(tmp_path, monkeypatch, "vggsfm")
    assert seen["snapping"] == seen["sift"][2] == "database_sift.db"
    assert not torch.all(seen["predictions"]["tracks"][0] == 1)


def test_trackers_keep_separate_sift_pair_lists(tmp_path):
    names, pairs = ["a.png", "b.png", "c.png"], np.array([[0, 1], [1, 2]])
    flexglue_db = "database_sift_flexglue.db"
    for name in ("database_sift.db", flexglue_db):
        (tmp_path / name).touch()
    (tmp_path / "pairs.txt").write_text("a.png b.png\nb.png c.png\n")
    (tmp_path / "pairs_flexglue.txt").write_text("a.png b.png\n")
    assert sift_database_has_pairs(tmp_path, names, pairs)
    assert not sift_database_has_pairs(tmp_path, names, pairs, flexglue_db)
    assert sift_database_has_pairs(tmp_path, names, pairs[:1], flexglue_db)
