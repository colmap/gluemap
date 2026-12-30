import argparse
import logging
import os
import time

import torch

from gluemap.controllers.flexglue_matching import run_flexglue_matching
from gluemap.controllers.star_collection import run_star_collection
from gluemap.controllers.twoview_inference import run_twoview_inference
from gluemap.datasets.star import BaseStarDataset
from gluemap.datasets.twoview import BaseTwoViewDataset
from gluemap.utils.cli import uses_flexglue_matching

logger = logging.getLogger(__name__)


def star_result_name(args: argparse.Namespace, file_name: str) -> str:
    """Star cache name; FlexGlue stars come from other pairs than DG++ ones."""
    if not uses_flexglue_matching(args):
        return file_name
    root, ext = os.path.splitext(file_name)
    return f"{root}_flexglue{ext}"


def run_pair_selection(
    args: argparse.Namespace,
    dataset_pair: BaseTwoViewDataset,
    world_size: int,
    rank: int,
    device: str = "cuda",
    preloaded_models: dict[str, torch.nn.Module] | None = None,
) -> tuple[BaseStarDataset, dict]:
    """Score the candidate pairs and build the star dataset from them.

    With ``tracker: flexglue``, FlexGlue matches all pairs and its covisibility
    score selects them; the matches are kept on the star dataset and become
    the tracks. Otherwise Doppelgangers++ scores the pairs, or all pairs are
    accepted with ``skip_doppelgangers``.

    Returns:
        The star dataset, and a timing dict with the keys
        ``twoview_inference`` and ``dataset_generation``.
    """
    skip_dg = getattr(args, "skip_doppelgangers", False)
    if uses_flexglue_matching(args):
        if skip_dg:
            logger.warning(
                "skip_doppelgangers has no effect with tracker: flexglue, "
                "which never runs Doppelgangers. Set "
                "flexglue_min_covisibility to 0 to accept all pairs."
            )
        global_outputs, twoview_timing = run_flexglue_matching(
            args,
            dataset_pair,
            world_size,
            rank,
            device=device,
            preloaded_models=preloaded_models,
        )
    elif skip_dg:
        logger.info("Skipping Doppelgangers: setting all pair scores to 1.0")
        global_outputs = {
            "scores": torch.ones(len(dataset_pair)),
            "pairs": dataset_pair.pairs,
        }
        twoview_timing = {"batch_times": [], "num_batches": 0, "total": 0.0}
    else:
        global_outputs, twoview_timing = run_twoview_inference(
            args,
            dataset_pair,
            world_size,
            rank,
            file_name="twoview_result.pth",
            device=device,
            preloaded_models=preloaded_models,
        )

    t0 = time.perf_counter()
    dataset = run_star_collection(dataset_pair, global_outputs, args)
    return dataset, {
        "twoview_inference": twoview_timing,
        "dataset_generation": time.perf_counter() - t0,
    }
