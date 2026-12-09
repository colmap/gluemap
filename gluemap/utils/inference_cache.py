"""Cache predictions together with the image geometry used to produce them."""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager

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


@contextmanager
def synchronize_cache_errors(world_size: int):
    """Deliver cache errors to every rank before any can enter inference."""
    if world_size == 1:
        yield
        return

    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    errors = [None] * world_size
    torch.distributed.all_gather_object(
        errors, str(error) if error is not None else None
    )
    for message in errors:
        if message is not None:
            raise RuntimeError(message) from error


def load_inference_cache(
    path,
    key,
    *,
    enabled,
    prepare_legacy=None,
    allow_legacy=False,
    cache_stage=None,
    write_migration=True,
):
    """Read a keyed cache or migrate a compatible legacy payload on request."""
    protect_legacy = prepare_legacy is not None and not allow_legacy
    if not (enabled or protect_legacy) or not os.path.isfile(path):
        return None
    record = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(record, dict) and "cache_key" in record:
        return (
            record["predictions"]
            if enabled and record["cache_key"] == key
            else None
        )
    if prepare_legacy is None:
        return None

    rerun_hint = (
        f"Remove the file or use --rerun_from={cache_stage} to recompute."
    )
    if not allow_legacy:
        raise RuntimeError(
            f"Legacy cache {path} has no orientation metadata. "
            "Use --orientation_mode=NONE with --force_load to reuse "
            "compatible legacy caches. "
            f"{rerun_hint}"
        )
    try:
        predictions = prepare_legacy(record)
    except (
        AttributeError,
        KeyError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        raise RuntimeError(
            f"Cannot migrate legacy cache {path}: {exc}. {rerun_hint}"
        ) from exc
    if write_migration:
        save_inference_cache(path, key, predictions)
    return predictions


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
