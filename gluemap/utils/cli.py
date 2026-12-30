import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    """Deep merge two dictionaries, with override taking precedence."""
    result = deepcopy(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(config_path: str) -> dict[str, Any]:
    """Load a YAML config file with support for inheritance via ``_base_``.

    The base path is resolved relative to the config file's directory and
    loaded recursively, so chained inheritance is supported. Child values
    deep-merge over the base.
    """
    path = Path(config_path)
    with open(path) as f:
        config = yaml.safe_load(f) or {}

    if "_base_" in config:
        base_path = path.parent / config["_base_"]
        base_config = load_config(str(base_path))
        del config["_base_"]
        config = deep_merge(base_config, config)

    return config


def uses_flexglue_matching(args: argparse.Namespace) -> bool:
    """Whether FlexGlue matches and selects the image pairs.

    If so, it runs on all candidate pairs before the stars are built, and its
    matches are the tracks. Otherwise Doppelgangers++ selects the pairs, and
    the tracks come from the star tracker (or are dummy tracks).
    """
    return getattr(args, "tracker", "vggsfm") == "flexglue" and not getattr(
        args, "use_dummy_tracks", False
    )


def get_args_parser() -> argparse.ArgumentParser:
    """Build the argparse parser for the GLUEMAP demo pipeline."""
    parser = argparse.ArgumentParser("Distributed Demo Pipeline", add_help=True)

    parser.add_argument(
        "--chosen_model",
        default="pi3",
        choices=["pi3", "pi3x", "vggt", "map_anything"],
        help="which model to use for multi-view pose estimation",
    )

    parser.add_argument(
        "--path_feedforward",
        default="",
        type=str,
        help="path to the chosen feedforward model checkpoint",
    )
    parser.add_argument(
        "--path_retrieval",
        default="",
        type=str,
        help="path to the retrieval model",
    )
    parser.add_argument(
        "--path_tracker",
        default="",
        type=str,
        help="path to the VGGSfM tracker model (used with --tracker vggsfm)",
    )
    parser.add_argument(
        "--path_flexglue",
        default="",
        type=str,
        help=(
            "path to the FlexGlue weights (used with --tracker flexglue); "
            "empty downloads the FlexGlue v0.1 release"
        ),
    )
    parser.add_argument(
        "--tracker",
        default="vggsfm",
        choices=["vggsfm", "flexglue"],
        help=(
            "source of the point tracks. vggsfm: select pairs with "
            "Doppelgangers and track inside star inference. flexglue: match "
            "all candidate pairs first, select pairs by FlexGlue's "
            "covisibility score (no Doppelgangers) and use the matches as "
            "tracks"
        ),
    )
    parser.add_argument(
        "--flexglue_filter_threshold",
        default=0.1,
        type=float,
        help="FlexGlue: minimum match confidence",
    )
    parser.add_argument(
        "--flexglue_max_distance_px",
        default=3.0,
        type=float,
        help=(
            "FlexGlue: maximum distance between a keypoint and the predicted "
            "location of its match, in pixels of the 512x512 descriptor input"
        ),
    )
    parser.add_argument(
        "--flexglue_min_covisibility",
        default=0.8,
        type=float,
        help=(
            "FlexGlue: minimum predicted probability that two images show the "
            "same place for the pair to be used. Lowered step by step, down "
            "to flexglue_covisibility_lower_bound, only for pairs that "
            "connect a disconnected pair graph"
        ),
    )
    parser.add_argument(
        "--flexglue_covisibility_lower_bound",
        default=0.3,
        type=float,
        help=(
            "FlexGlue: pairs with a lower covisibility are never used, even "
            "if the pair graph stays disconnected; then only its largest "
            "component is reconstructed"
        ),
    )
    parser.add_argument(
        "--flexglue_max_num_keypoints",
        default=4096,
        type=int,
        help="FlexGlue: maximum number of ALIKED keypoints per image",
    )
    parser.add_argument(
        "--flexglue_pairs_per_batch",
        default=16,
        type=int,
        help="FlexGlue: image pairs matched per forward pass",
    )
    parser.add_argument(
        "--path_dg", default="", type=str, help="path to the doppelganger model"
    )

    # IO
    parser.add_argument(
        "--write_path",
        default="results/",
        type=str,
        help="directory to write the results",
    )
    parser.add_argument(
        "--images_path",
        default=None,
        type=str,
        help="path to the images folder",
    )

    # Input layout
    parser.add_argument(
        "--is_sequential",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="whether the images are sequentially ordered",
    )
    parser.add_argument(
        "--sample_frequency",
        type=int,
        default=1,
        help="frequency to sample images if sequential",
    )
    parser.add_argument(
        "--is_multi_sequence",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "treat images_path as a parent dir whose subfolders matching "
            "--subfolder_regex are individual sequences"
        ),
    )
    parser.add_argument(
        "--subfolder_regex",
        type=str,
        default=None,
        help=(
            "regex matched against subfolder names under images_path when "
            "--is_multi_sequence is set (e.g. '^ios.*' for LaMAR)"
        ),
    )

    parser.add_argument(
        "--num_track_per_img",
        default=1024,
        type=int,
        help="VGGSfM: number of points tracked per star center image",
    )

    parser.add_argument(
        "--max_num_tracks",
        default=None,
        type=int,
        help=(
            "maximum number of tracks before bundle adjustment "
            "(None = unlimited)"
        ),
    )

    parser.add_argument(
        "--camera_model",
        default="SIMPLE_PINHOLE",
        type=str,
        help="camera model to use",
    )

    parser.add_argument(
        "--orientation_mode",
        choices=["EXIF", "NONE"],
        default="EXIF",
        help=(
            "EXIF (default) rotates image inputs to the orientation "
            "specified by the EXIF metadata before passing them to neural "
            "network models. NONE passes the images unrotated. Missing, "
            "mirrored, or invalid EXIF orientation tags leave the input as "
            "stored. Regardless of mode, camera, keypoint, and pose outputs "
            "are always relative to the image as stored, without EXIF "
            "rotation."
        ),
    )

    parser.add_argument(
        "--intrinsics_mode",
        choices=["SHARED", "PER_FOLDER", "PER_CAMERA"],
        default="SHARED",
        help=(
            "intrinsics-bucketing strategy: SHARED (one camera per unique "
            "image shape), PER_FOLDER (per dirname x shape), or PER_CAMERA "
            "(one camera per image)"
        ),
    )

    parser.add_argument(
        "--num_neighbors",
        default=100,
        type=int,
        help="number of neighbors to establish",
    )

    parser.add_argument(
        "--num_neighbors_sequential",
        default=30,
        type=int,
        help="number of neighbors to establish",
    )

    parser.add_argument(
        "--temp_path",
        default="./tmp",
        type=str,
        help="temp path, for collecting results from multiple GPUs",
    )
    parser.add_argument(
        "--save_result",
        default=True,
        type=bool,
        help="force to discard the results",
    )

    parser.add_argument(
        "--valid_pose_threshold",
        default=0.05,
        type=float,
        help=(
            "mininum threshold for valid pose. 0.05 means that if larger "
            "than 5 percent of points are covisible, it is valid"
        ),
    )

    parser.add_argument(
        "--use_ceres_rotation_averaging",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "average rotations with the two-pass Ceres solver used in the "
            "paper; otherwise use pycolmap's solver, which weights edges by "
            "their pose score only with pycolmap >= 4.2"
        ),
    )

    parser.add_argument(
        "--num_workers",
        default=4,
        type=int,
        help="number of workers for data loading",
    )
    parser.add_argument(
        "--max_matching_threads",
        default=16,
        type=int,
        help="maximum number of CPU threads for SIFT matching (-1: all cores)",
    )
    parser.add_argument(
        "--batch_size",
        default=30,
        type=int,
        help="batch size for two view inference",
    )
    parser.add_argument(
        "--dist_url",
        default="env://",
        help="url used to set up distributed training",
    )
    parser.add_argument(
        "--valid_dg_threshold",
        default=0.8,
        type=float,
        help="threshold for dg matching",
    )

    parser.add_argument(
        "--retrieval_batch_size",
        default=30,
        type=int,
        help="batch size for retrieval",
    )

    parser.add_argument(
        "--force_load",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="force load the precomputed results",
    )

    parser.add_argument(
        "--rerun_from",
        default=None,
        type=str,
        choices=["retrieval", "twoview", "star"],
        help=(
            "force rerun from a specific pipeline stage "
            "(deletes cached files from that stage onward)"
        ),
    )

    parser.add_argument(
        "--coarse_only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="only output coarse results, skip all refinement steps",
    )

    parser.add_argument(
        "--use_dummy_tracks",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "emit dummy tracks instead of running the point tracker in "
            "star inference"
        ),
    )

    parser.add_argument(
        "--skip_doppelgangers",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "skip the Doppelgangers two-view model and treat all pairs as "
            "valid (score=1.0)"
        ),
    )

    parser.add_argument(
        "--gt_intrinsics_path",
        default=None,
        type=str,
        help="path to a COLMAP reconstruction directory with GT intrinsics",
    )

    parser.add_argument(
        "--use_gt_intrinsics",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "use GT intrinsics from the ground truth reconstruction "
            "(requires gt_path in config)"
        ),
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=(
            "path to a YAML configuration file "
            "(CLI arguments override YAML values)"
        ),
    )

    parser.add_argument(
        "--cpu",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="force the entire pipeline to run on CPU (ignores available GPUs)",
    )

    return parser


def parse_args_with_config(
    parser: argparse.ArgumentParser,
) -> argparse.Namespace:
    """Parse arguments with optional YAML config support.

    If --config is provided, YAML values are used as defaults;
    CLI arguments take precedence over YAML values.
    """
    args, _ = parser.parse_known_args()

    if args.config:
        yaml_config = load_config(args.config)
        flat_config = {
            k: v for k, v in yaml_config.items() if not isinstance(v, dict)
        }
        parser.set_defaults(**flat_config)

    args = parser.parse_args()

    if args.images_path is None:
        parser.error("the following arguments are required: --images_path")

    return args
