import argparse
import logging
import os
import time

import numpy as np
import torch

from gluemap.controllers.global_merger import GlobalGluer
from gluemap.controllers.global_refinement import (
    run_refinement_pipeline,
)
from gluemap.controllers.pair_selection import (
    run_pair_selection,
    star_result_name,
)
from gluemap.controllers.star_inference import run_star_inference
from gluemap.datasets.star import BaseStarDataset
from gluemap.datasets.twoview import BaseTwoViewDataset
from gluemap.estimators.rotation_averaging import (
    collect_relative_rotations_ministar,
)
from gluemap.estimators.track_snapping import TrackSnapping
from gluemap.estimators.virtual_tracks import VirtualTrackPreparation
from gluemap.math.scaling import keep_inframes
from gluemap.utils.cli import uses_flexglue_matching
from gluemap.utils.colmap import (
    prepare_sift_database,
    sift_database_has_pairs,
    write_to_colmap_format,
)
from gluemap.utils.frame_conversion import restore_predictions

logger = logging.getLogger(__name__)


class GluemapPipeline:
    """
    Main GLUEMAP pipeline: twoview -> star -> global mapping -> refinement.

    The two-view stage is FlexGlue matching or Doppelgangers++, depending on
    ``args.tracker`` (see ``run_pair_selection``).

    Stable configuration is stored as instance attributes. Per-dataset inputs
    are passed to ``run()`` or ``run_postprocessing()``.
    """

    def __init__(
        self,
        args: argparse.Namespace,
        world_size: int,
        rank: int,
        device: str,
        dtype: torch.dtype,
        models: dict[str, torch.nn.Module] | None = None,
    ):
        self.args = args
        self.world_size = world_size
        self.rank = rank
        self.device = device
        self.dtype = dtype
        self.models = models

    @torch.no_grad()
    def run(
        self,
        dataset_pair: BaseTwoViewDataset,
        pairs: list[tuple[int, int]] | None = None,
    ) -> tuple[str | None, dict]:
        """
        Run the full inference pipeline.

        twoview -> star -> global mapping -> refinement.

        Only executes global mapping and refinement on rank 0.

        Returns:
            Tuple of (pred_dir, timing_dict) or (None, timing_dict)
        """
        args = self.args
        world_size = self.world_size
        rank = self.rank
        device = self.device
        models = self.models

        timing = {}
        t_pipeline_start = time.perf_counter()

        # Steps 1-2: Score the pairs and build the star dataset
        dataset, pair_timing = run_pair_selection(
            args,
            dataset_pair,
            world_size,
            rank,
            device=device,
            preloaded_models=models,
        )
        timing.update(pair_timing)
        twoview_timing = timing["twoview_inference"]

        # Step 3: Star inference
        predictions_dict, star_timing = run_star_inference(
            args,
            dataset,
            world_size,
            rank,
            file_name=star_result_name(args, "star_result.pth"),
            device=device,
            preloaded_models=models,
        )
        timing["star_inference"] = star_timing

        # Release extractor models from GPU — not needed after star inference
        dataset.query_extractors = []
        dataset._extractors_device = None

        # Move predictions_dict tensors to CPU to free GPU memory before
        # postprocessing
        for key, value in predictions_dict.items():
            if isinstance(value, torch.Tensor):
                predictions_dict[key] = value.cpu()
            elif isinstance(value, list):
                predictions_dict[key] = [
                    v.cpu() if isinstance(v, torch.Tensor) else v for v in value
                ]
        torch.cuda.empty_cache()

        # Steps 4-5: Global mapping and refinement (rank 0 only)
        if rank == 0:
            pred_dir, postproc_timing = self.run_postprocessing(
                args,
                predictions_dict,
                dataset_pair,
                dataset,
                pairs=pairs,
            )
            timing["postprocessing"] = postproc_timing
            timing["total_pipeline"] = time.perf_counter() - t_pipeline_start

            # Print summary
            logger.info("[Profiling] Pipeline Summary:")
            twoview_model_load = twoview_timing.get("model_loading", 0)
            logger.info(
                f"  Two-view (load+infer): "
                f"model_load={twoview_model_load:.2f}s, "
                f"inference={twoview_timing['total']:.2f}s"
            )
            logger.info(
                f"  Dataset generation:    {timing['dataset_generation']:.2f}s"
            )
            star_model_load = star_timing.get("model_loading", 0)
            logger.info(
                f"  Star (load+infer):     "
                f"model_load={star_model_load:.2f}s, "
                f"inference={star_timing['total']:.2f}s"
            )
            logger.info(
                f"  Postprocessing:        {postproc_timing['total']:.2f}s"
            )
            logger.info(
                f"  Total pipeline:        {timing['total_pipeline']:.2f}s"
            )

            # Save per-dataset timing
            timing_path = os.path.join(args.curr_path, "pipeline_timing.pth")
            torch.save(timing, timing_path)
            logger.info(
                f"[Profiling] Per-dataset timing saved to: {timing_path}"
            )

            return pred_dir, timing

        timing["total_pipeline"] = time.perf_counter() - t_pipeline_start
        return None, timing

    @staticmethod
    def run_postprocessing(
        args: argparse.Namespace,
        predictions_dict: dict,
        dataset_pair: BaseTwoViewDataset,
        dataset: BaseStarDataset,
        pairs: list[tuple[int, int]] | None = None,
    ) -> tuple[str, dict]:
        """
        Run postprocessing: global mapping and refinement.

        This should only be called on rank 0.

        Returns:
            Tuple of (pred_dir, timing_dict)
        """
        timing = {}
        t_postproc_start = time.perf_counter()
        torch.cuda.empty_cache()

        # All predictions are indexed by the images of the star dataset, which
        # are only the largest component of ``dataset_pair`` if the pair graph
        # is disconnected. So take all image metadata from the star dataset.
        if pairs is None:
            matching_pairs = dataset.pairs
        else:
            old_to_new = {old: i for i, old in enumerate(dataset.image_ids)}
            matching_pairs = np.array(
                [
                    (old_to_new[i], old_to_new[j])
                    for i, j in np.asarray(pairs).tolist()
                    if i in old_to_new and j in old_to_new
                ],
                dtype=np.int64,
            ).reshape(-1, 2)

        use_flexglue = uses_flexglue_matching(args)
        track_mode = getattr(args, "track_mode", "SPV")
        # FlexGlue selects other pairs than DG++, so don't share the cache.
        sift_database_name = (
            "database_sift_flexglue.db" if use_flexglue else "database_sift.db"
        )

        # Map every prediction from the model canvas (upright, resized)
        # to the stored image frame before anything consumes it.
        t0 = time.perf_counter()
        GluemapPipeline.restore_image_shape(
            predictions_dict,
            dataset.images_change,
            dataset.images_shape_ori,
            dataset.quarter_turns_ccw,
        )
        if use_flexglue:
            # The matches are already in the stored image frame.
            dataset.pair_matches.attach_tracks(predictions_dict)
        timing["restore_image_shape"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        poses_rel, poses_rel_scores = collect_relative_rotations_ministar(
            predictions_dict
        )
        timing["collect_rotations"] = time.perf_counter() - t0

        # Step 4: Global mapping
        t0 = time.perf_counter()
        predictions_dict["image_index_to_star_index"] = (
            dataset.image_index_to_star_index
        )

        global_gluer = GlobalGluer(args)
        global_gluer.sequential_edges = set(dataset.sequential_edges or [])
        (
            global_rotations,
            global_centers,
            global_intrinsics,
            valid_edges,
            predictions_dict,
        ) = global_gluer.main(
            predictions_dict,
            dataset.intrinsics_mapping,
            dataset.camera_model,
            len(dataset),
        )
        timing["global_mapping"] = time.perf_counter() - t0

        # Override with GT intrinsics if requested (after global mapping)
        if getattr(args, "gt_intrinsics_path", None):
            from gluemap.utils.colmap import extract_gt_intrinsics

            gt_intrinsics = extract_gt_intrinsics(
                args.gt_intrinsics_path,
                dataset.images_list,
                dataset.intrinsics_mapping,
            )
            for cam_id in range(len(global_intrinsics)):
                if (
                    cam_id < len(gt_intrinsics)
                    and gt_intrinsics[cam_id] is not None
                ):
                    global_intrinsics[cam_id] = gt_intrinsics[cam_id]
            logger.info(
                f"Replaced intrinsics with GT from {args.gt_intrinsics_path}"
            )

        virtual_track_preparation = VirtualTrackPreparation()
        virtual_track_preparation.main(
            predictions_dict,
            global_intrinsics,
            dataset.intrinsics_mapping,
            global_rotations,
            global_centers,
        )

        # Write coarse results to COLMAP format
        t0 = time.perf_counter()
        suffix = getattr(args, "output_suffix", "")
        coarse_dir = f"coarse{suffix}"
        logger.info(
            "write_to_colmap_format: %s", args.curr_path + "/" + coarse_dir
        )
        write_to_colmap_format(
            args.curr_path + "/" + coarse_dir,
            dataset.images_shape_ori,
            global_rotations,
            global_centers,
            global_intrinsics,
            dataset.intrinsics_mapping,
            images_list=dataset.images_list,
            camera_type=dataset.camera_model,
        )
        timing["write_coarse"] = time.perf_counter() - t0

        # Early exit if coarse_only
        if getattr(args, "coarse_only", False):
            logger.info("Coarse only mode: skipping all refinement steps.")
            timing["total"] = time.perf_counter() - t_postproc_start
            return coarse_dir, timing

        # Snapping needs the SIFT keypoints too, but FlexGlue tracks are not
        # snapped: they already share keypoints across stars.
        t0 = time.perf_counter()
        if (not use_flexglue or "S" in track_mode) and (
            not getattr(args, "force_load", False)
            or not sift_database_has_pairs(
                args.curr_path,
                dataset.images_list,
                matching_pairs,
                database_name=sift_database_name,
            )
        ):
            prepare_sift_database(
                args.curr_path,
                args.images_path,
                dataset.images_list,
                dataset.intrinsics_mapping,
                matching_pairs,
                camera_model=dataset.camera_model,
                skip_matching=False,
                remove_existing=True,
                database_name=sift_database_name,
                max_matching_threads=getattr(args, "max_matching_threads", 16),
            )
        timing["sift_database"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        if not use_flexglue:
            track_snapping = TrackSnapping(snapping_thres=1.0)
            track_snapping.main(
                args.curr_path + "/" + sift_database_name,
                predictions_dict,
                dataset.images_shape_ori,
                dataset.images_list,
            )
        timing["track_snapping"] = time.perf_counter() - t0

        # Step 5: Refinement
        t0 = time.perf_counter()
        pred_dir, refinement_timing = run_refinement_pipeline(
            args=args,
            predictions_dict=predictions_dict,
            global_rotations=global_rotations,
            global_centers=global_centers,
            global_intrinsics=global_intrinsics,
            dataset_pair=dataset,
            num_images=len(dataset),
            use_triangulation_first=True,
            num_refinement_iterations=getattr(
                args, "num_refinement_iterations", 2
            ),
            track_mode=track_mode,
            sift_database_name=sift_database_name,
        )
        timing["refinement"] = time.perf_counter() - t0
        timing["refinement_detail"] = refinement_timing

        timing["total"] = time.perf_counter() - t_postproc_start

        logger.info("[Profiling] Postprocessing Summary:")
        logger.info(f"  collect_rotations: {timing['collect_rotations']:.2f}s")
        logger.info(f"  global_mapping:    {timing['global_mapping']:.2f}s")
        logger.info(f"  write_coarse:      {timing['write_coarse']:.2f}s")
        logger.info(
            f"  sift_database:     {timing.get('sift_database', 0):.2f}s"
        )
        logger.info(
            f"  track_snapping:    {timing.get('track_snapping', 0):.2f}s"
        )
        logger.info(f"  refinement:        {timing.get('refinement', 0):.2f}s")
        logger.info(f"  total:             {timing['total']:.2f}s")

        return pred_dir, timing

    @staticmethod
    def restore_image_shape(
        predictions_dict: dict,
        images_change: torch.Tensor,
        images_shape_ori: list[tuple[int, int]],
        quarter_turns_ccw: list[int] | None = None,
    ) -> dict:
        """Map star predictions to the stored image frame, in place.

        Undo the model resize and padding using ``images_change``. Then
        undo the EXIF quarter turns using ``quarter_turns_ccw`` and the stored
        image sizes. Mark tracks outside the stored image as invisible.

        Transform camera poses and virtual 3D points into the stored
        frame of the reference camera.

        With FlexGlue, the stars have no tracks at this point; they are
        attached afterwards, already in the stored frame.
        """
        if quarter_turns_ccw is None:
            quarter_turns_ccw = [0] * len(images_shape_ori)
        geometry_keys = (
            "tracks",
            "tracks_virtual",
            "intrinsics",
            "extrinsics",
            "points3d_virtual",
        )
        for idx, members in enumerate(predictions_dict["indexes"]):
            geometry = {
                key: predictions_dict[key][idx]
                for key in geometry_keys
                if predictions_dict.get(key) is not None
            }
            restore_predictions(
                geometry,
                [images_change[m] for m in members],
                [images_shape_ori[m] for m in members],
                [quarter_turns_ccw[m] for m in members],
            )
            for key, value in geometry.items():
                predictions_dict[key][idx] = value
            if "tracks" in predictions_dict:
                keep_inframes(predictions_dict, images_shape_ori, [idx])

        return predictions_dict


# Backward-compatible module-level wrapper functions


def run_inference_pipeline(
    args: argparse.Namespace,
    dataset_pair: BaseTwoViewDataset,
    world_size: int,
    rank: int,
    device: str,
    dtype: torch.dtype,
    pairs: list[tuple[int, int]] | None = None,
    models: dict[str, torch.nn.Module] | None = None,
) -> tuple[str | None, dict]:
    """Backward-compatible wrapper for GluemapPipeline.run()."""
    pipeline = GluemapPipeline(
        args, world_size, rank, device, dtype, models=models
    )
    return pipeline.run(dataset_pair, pairs=pairs)


def run_postprocessing_pipeline(
    args: argparse.Namespace,
    predictions_dict: dict,
    dataset_pair: BaseTwoViewDataset,
    dataset: BaseStarDataset,
    pairs: list[tuple[int, int]] | None = None,
) -> tuple[str, dict]:
    """Backward-compatible wrapper for GluemapPipeline.run_postprocessing()."""
    return GluemapPipeline.run_postprocessing(
        args,
        predictions_dict,
        dataset_pair,
        dataset,
        pairs=pairs,
    )
