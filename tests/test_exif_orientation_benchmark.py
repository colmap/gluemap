"""End-to-end check: EXIF-tagged portrait photos reconstruct as well as the
same photos stored upright.

Uses a scene built by ``scripts/prepare_exif_orientation_scene.py``:
``control`` (all images stored upright, no EXIF) and ``tagged`` (the same
images, but every portrait one stored rotated with Orientation=6, as phones
store them). Each set is scored against ground truth in its own stored
frame, the frame GLUEMAP outputs (as COLMAP does).

Skipped unless CUDA, the model checkpoints and one of these are available:

    GLUEMAP_EXIF_SCENE         a scene already prepared by the script
    GLUEMAP_EXIF_SOURCE_SCENE  an upright source scene (see the script) to
                               prepare on the fly (needs jpegtran)
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch
import yaml

from gluemap.datasets.utils import get_image_list
from gluemap.utils.frame_conversion import read_upright_rot90

REPO = Path(__file__).resolve().parents[1]
CHECKPOINTS = {
    "path_feedforward": "checkpoints/pi3.safetensors",
    "path_retrieval": "checkpoints/dino_salad.ckpt",
    "path_tracker": "checkpoints/vggsfm_v2_0_0_track_predictor.bin",
    "path_dg": "checkpoints/checkpoint-dg+visym.pth",
}
# Pairwise pose AUC (fraction, 0-1) the tagged run may lose against the
# control. Run-to-run noise of the full pipeline is a few hundredths.
TOLERANCE = 0.05
MIN_CONTROL_COVERAGE = 0.90
MIN_CONTROL_AUC_AT_3 = 0.70


def _scene_dir(tmp_path_factory):
    prepared = os.environ.get("GLUEMAP_EXIF_SCENE")
    if prepared:
        return Path(prepared)
    raw = os.environ.get("GLUEMAP_EXIF_SOURCE_SCENE")
    if not raw:
        pytest.skip("set GLUEMAP_EXIF_SCENE or GLUEMAP_EXIF_SOURCE_SCENE")
    spec = importlib.util.spec_from_file_location(
        "prepare_exif_orientation_scene",
        REPO / "scripts" / "prepare_exif_orientation_scene.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path_factory.mktemp("exif_scene")
    module.prepare_scene(raw, str(out))
    return out


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    missing = [p for p in CHECKPOINTS.values() if not (REPO / p).exists()]
    if missing:
        pytest.skip(f"missing checkpoints: {missing}")
    scene = _scene_dir(tmp_path_factory)
    control_images = get_image_list(str(scene / "control" / "images"))
    tagged_images = get_image_list(str(scene / "tagged" / "images"))
    control_names = [
        Path(p).relative_to(scene / "control" / "images")
        for p in control_images
    ]
    tagged_names = [
        Path(p).relative_to(scene / "tagged" / "images") for p in tagged_images
    ]
    assert control_names == tagged_names, (
        "The scenes must contain the same images"
    )
    assert not any(map(read_upright_rot90, control_images)), (
        "Control images must be stored upright"
    )
    assert any(map(read_upright_rot90, tagged_images)), (
        "The tagged scene must exercise EXIF rotation"
    )
    work = tmp_path_factory.mktemp("exif_benchmark")

    config = {
        "_base_": str(REPO / "configs" / "benchmark_base.yaml"),
        **{k: str(REPO / v) for k, v in CHECKPOINTS.items()},
        "temp_path": str(work / "tmp"),
        "images_pattern": f"{scene}/{{dataset}}/images",
        # Each set is scored against GT in its own stored frame, the
        # frame GLUEMAP outputs.
        "gt_pattern": f"{scene}/{{dataset}}/gt",
        # One camera per image. With grouping by image size, a tagged
        # portrait (stored landscape) would share a camera with unrelated
        # landscape images of the same size in a scene that mixes cameras,
        # which would make the two sets differ for that reason alone.
        "intrinsics_mode": "PER_CAMERA",
        "output_pattern": f"{work}/{{dataset}}",
        "benchmark": {
            "datasets": ["control", "tagged"],
            "continue_on_error": False,
        },
    }
    config_path = work / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    sys.path.insert(0, str(REPO))
    from benchmark.run_benchmark import run_benchmark

    results, failures = run_benchmark(str(config_path))
    assert not failures, failures
    print({name: results[name] for name in sorted(results)})
    return results


def test_tagged_portraits_match_upright_control(results):
    control, tagged = results["control"], results["tagged"]
    assert control["num_images_gt"] > 0
    assert (
        control["num_images_common"] / control["num_images_gt"]
        >= MIN_CONTROL_COVERAGE
    )
    assert control["auc@3"] >= MIN_CONTROL_AUC_AT_3
    assert tagged["num_images_common"] == control["num_images_common"]
    gaps = {
        key: control[key] - tagged[key]
        for key in control
        if key.startswith("auc@")
    }
    assert gaps and all(gap <= TOLERANCE for gap in gaps.values()), (
        f"tagged loses {gaps} AUC vs. upright control "
        f"(control {control}, tagged {tagged})"
    )
