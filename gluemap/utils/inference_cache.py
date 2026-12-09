"""Cache predictions together with the image geometry used to produce them."""

import hashlib
import json
import os
import tempfile

import torch


def dataset_cache_key(dataset, groups=None) -> str:
    """Identify the ordered images, preprocessing and inference groups."""
    return cache_key(
        dataset.images_path,
        dataset.images_list,
        dataset.images_shape_ori,
        dataset.quarter_turns_ccw,
        dataset.image_size,
        dataset.patch_size,
        dataset.force_square,
        groups,
    )


def cache_key(*inputs) -> str:
    # Bump the version when cached predictions change coordinate convention.
    return hashlib.sha256(json.dumps((2, inputs)).encode()).hexdigest()


def load_inference_cache(path, key, *, enabled):
    if enabled and os.path.isfile(path):
        record = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(record, dict) and record.get("cache_key") == key:
            return record["predictions"]
    return None


def save_inference_cache(path, key, predictions) -> None:
    """Publish the cache key and predictions after the write succeeds."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as file:
        temporary_path = file.name
    try:
        torch.save(
            {"cache_key": key, "predictions": predictions}, temporary_path
        )
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)
