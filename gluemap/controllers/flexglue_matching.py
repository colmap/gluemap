import argparse
import logging
import time
from typing import ClassVar

import numpy as np
import torch
from tqdm import tqdm

from gluemap.controllers.base_inference import BaseInferencePipeline
from gluemap.datasets.base import DemoBaseDataset
from gluemap.estimators.flexglue_matching import (
    FlexGlueMatcher,
    ImageDescription,
)
from gluemap.utils.frame_conversion import points_to_stored
from gluemap.utils.gpu import all_gather_object_cpu
from gluemap.utils.model_loader import load_models

logger = logging.getLogger(__name__)


class PairIndexDataset(torch.utils.data.Dataset):
    """Yields only the image indices of the candidate pairs."""

    def __init__(self, dataset_pair: DemoBaseDataset) -> None:
        self.dataset_pair = dataset_pair
        self.pairs = np.asarray(dataset_pair.pairs, dtype=np.int64)
        # What identifies the images in the cache, see ``dataset_cache_key``
        self.images_list = dataset_pair.images_list
        self.images_shape_ori = dataset_pair.images_shape_ori
        self.quarter_turns_ccw = dataset_pair.quarter_turns_ccw
        self.image_size = dataset_pair.image_size
        self.patch_size = dataset_pair.patch_size
        self.force_square = dataset_pair.force_square

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        return {"pair_indexes": idx, "indexes": self.pairs[idx]}


class _ImageDataset(torch.utils.data.Dataset):
    """Yields single upright images in the padded 1024 frame."""

    def __init__(
        self, dataset_pair: DemoBaseDataset, image_ids: list[int]
    ) -> None:
        self.dataset_pair = dataset_pair
        self.image_ids = image_ids

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> dict:
        image_id = self.image_ids[idx]
        _, images_unresized, _, images_1024, images_change_1024, _ = (
            self.dataset_pair.load_images([image_id], load_1024=True)
        )
        return {
            "image_id": image_id,
            "image_1024": images_1024[0],
            "image_change_1024": np.array(images_change_1024[0]),
            "image_shape_upright": np.array(images_unresized[0].shape[-2:]),
        }


class FlexGlueMatchingPipeline(BaseInferencePipeline):
    """Scores and matches all candidate image pairs with FlexGlue.

    Each image is described once (keypoints and dense features), then every
    pair is matched from the stored descriptions. The output holds, for all
    pairs, FlexGlue's covisibility score under ``"scores"`` and the keypoint
    matches; no pair is dropped here (see ``StarCollector``).
    """

    _index_key: ClassVar[str] = "pair_indexes"
    _rerun_from_triggers: ClassVar[frozenset[str] | None] = frozenset(
        {"retrieval", "twoview"}
    )
    _profiling_label: ClassVar[str] = "FlexGlue matching"

    def run(
        self, dataset: PairIndexDataset
    ) -> tuple[dict, dict[str, float | list[float] | int]]:
        self._dataset = dataset
        self._descriptions: dict[int, ImageDescription] = {}
        self._keypoints: dict[int, torch.Tensor] = {}
        self._describe_time = 0.0
        outputs, timing = super().run(dataset)
        self._descriptions = {}
        timing["describe"] = self._describe_time
        timing["total"] += self._describe_time
        return outputs, timing

    def _batch_size(self) -> int:
        return getattr(self.args, "flexglue_pairs_per_batch", 16)

    def _rank_pairs(self) -> np.ndarray:
        """Contiguous block of pair indices handled by this rank.

        Pairs are sorted by image, so a contiguous block touches few images
        and each rank only describes the images it needs.
        """
        return np.array_split(np.arange(len(self._dataset)), self.world_size)[
            self.rank
        ]

    def _make_dataloader(
        self, dataset: PairIndexDataset
    ) -> torch.utils.data.DataLoader:
        return torch.utils.data.DataLoader(
            dataset,
            sampler=self._rank_pairs().tolist(),
            batch_size=self._batch_size(),
        )

    def _load_models(self) -> dict[str, torch.nn.Module]:
        if self.models is not None:
            return self.models
        if (
            self.preloaded_models is not None
            and "flexglue" in self.preloaded_models
        ):
            self.models = {"flexglue": self.preloaded_models["flexglue"]}
            self.device = next(self.models["flexglue"].parameters()).device
        else:
            loaded, self.device = load_models(self.args, keys={"flexglue"})
            self.models = {"flexglue": loaded["flexglue"]}
            self._owns_models = True
        return self.models

    def _create_batch_inference(
        self, models: dict[str, torch.nn.Module]
    ) -> FlexGlueMatcher:
        matcher = FlexGlueMatcher(
            models["flexglue"],
            self.device,
            max_num_keypoints=self.args.flexglue_max_num_keypoints,
        )
        t0 = time.perf_counter()
        self._describe_images(matcher)
        self._describe_time = time.perf_counter() - t0
        return matcher

    def _describe_images(self, matcher: FlexGlueMatcher) -> None:
        """Describe every image that this rank's pairs need."""
        pairs = self._dataset.pairs[self._rank_pairs()]
        image_ids = np.unique(pairs).tolist()
        loader = torch.utils.data.DataLoader(
            _ImageDataset(self._dataset.dataset_pair, image_ids),
            batch_size=None,
            num_workers=self.args.num_workers,
        )
        keypoints = {}
        for item in tqdm(
            loader,
            desc=f"Describing images (Rank {self.rank})",
            disable=self.rank != 0,
        ):
            image_id = int(item["image_id"])
            self._descriptions[image_id], keypoints_upright = matcher.describe(
                item["image_1024"],
                item["image_change_1024"],
                item["image_shape_upright"],
            )
            # Everything after matching works in the stored image frame.
            keypoints_stored = points_to_stored(
                keypoints_upright,
                self._dataset.quarter_turns_ccw[image_id],
                self._dataset.images_shape_ori[image_id],
            )
            keypoints[image_id] = (
                self._descriptions[image_id].keypoints,
                keypoints_stored,
            )

        # An image described by several ranks must have the same keypoints on
        # all of them, since matches refer to keypoints by index.
        if self.args.distributed:
            gathered = all_gather_object_cpu(
                keypoints,
                tmpdir=self.args.temp_path + "/tmp_keypoints",
                rank_zero_return_only=False,
            )
            keypoints = {}
            for part in reversed(gathered):  # the lowest rank wins
                keypoints.update(part)
        for image_id, (kpts, keypoints_stored) in keypoints.items():
            self._keypoints[image_id] = keypoints_stored
            if image_id in self._descriptions:
                self._descriptions[image_id].keypoints = kpts

    def _run_batch_step(
        self, batch_inference: FlexGlueMatcher, batch: dict
    ) -> tuple[dict, dict[str, float]]:
        images0, images1 = (
            [self._descriptions[i] for i in batch["indexes"][:, k].tolist()]
            for k in (0, 1)
        )
        covisibility, matches, scores = batch_inference.match(images0, images1)
        return {
            "scores": covisibility,
            "matches": matches,
            "match_scores": scores,
        }, {}

    def _pack_local_outputs(
        self, all_outputs: list[dict], all_indices: list[int]
    ) -> dict:
        return {
            "scores": torch.cat(
                [torch.zeros(0)] + [out["scores"] for out in all_outputs]
            ),
            "matches": [m for out in all_outputs for m in out["matches"]],
            "match_scores": [
                s for out in all_outputs for s in out["match_scores"]
            ],
        }

    def _merge_gathered_outputs(
        self,
        data_list: list[dict],
        index_mapping: np.ndarray,
        dataset_size: int,
    ) -> dict:
        merged: dict = {
            "scores": torch.cat([out["scores"] for out in data_list])[
                index_mapping
            ]
        }
        for key in ("matches", "match_scores"):
            gathered = [x for out in data_list for x in out[key]]
            merged[key] = [gathered[i] for i in index_mapping]
        return merged

    def _postprocess_global_outputs(
        self, global_outputs: dict, dataset: PairIndexDataset
    ) -> dict:
        global_outputs["pairs"] = dataset.pairs
        global_outputs["keypoints"] = [
            self._keypoints.get(i, torch.zeros(0, 2))
            for i in range(len(dataset.dataset_pair.images_list))
        ]
        return global_outputs

    def _prepare_legacy_cache(self, outputs: dict, dataset) -> dict:
        if not np.array_equal(outputs["pairs"], dataset.pairs) or len(
            outputs["keypoints"]
        ) != len(dataset.images_list):
            raise ValueError(
                "cached matches do not belong to the current image pairs"
            )
        return outputs


def run_flexglue_matching(
    args: argparse.Namespace,
    dataset_pair: DemoBaseDataset,
    world_size: int,
    rank: int,
    file_name: str = "flexglue_matches.pth",
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    preloaded_models: dict[str, torch.nn.Module] | None = None,
) -> tuple[dict, dict]:
    """Module-level wrapper to instantiate FlexGlueMatchingPipeline and run."""
    pipeline = FlexGlueMatchingPipeline(
        args,
        world_size,
        rank,
        file_name=file_name,
        device=device,
        dtype=dtype,
        preloaded_models=preloaded_models,
    )
    return pipeline.run(PairIndexDataset(dataset_pair))
