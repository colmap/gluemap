"""Tests for the thread limit of SIFT matching."""

import os
from unittest import mock

import numpy as np
import pytest

from gluemap.utils import colmap
from gluemap.utils.cli import get_args_parser


def matching_threads(tmp_path, monkeypatch, num_cores, **kwargs):
    """Number of threads that prepare_sift_database passes to pycolmap."""
    match_image_pairs = mock.Mock()
    monkeypatch.setattr(os, "cpu_count", lambda: num_cores)
    monkeypatch.setattr(colmap.pycolmap, "extract_features", mock.Mock())
    monkeypatch.setattr(colmap.pycolmap, "Database", mock.Mock())
    monkeypatch.setattr(colmap, "remap_cameras_to_intrinsics", mock.Mock())
    monkeypatch.setattr(colmap.pycolmap, "match_image_pairs", match_image_pairs)
    colmap.prepare_sift_database(
        str(tmp_path),
        "images",
        ["a.jpg", "b.jpg"],
        {0: 0, 1: 0},
        np.array([[0, 1]]),
        device="cpu",
        **kwargs,
    )
    return match_image_pairs.call_args.kwargs["matching_options"].num_threads


@pytest.mark.parametrize(
    "num_cores, kwargs, expected",
    [
        (72, {}, 16),
        (8, {}, 8),
        (72, {"max_matching_threads": 32}, 32),
        (72, {"max_matching_threads": -1}, -1),
    ],
)
def test_matching_threads(tmp_path, monkeypatch, num_cores, kwargs, expected):
    threads = matching_threads(tmp_path, monkeypatch, num_cores, **kwargs)
    assert threads == expected


def test_config_option():
    parser = get_args_parser()
    assert parser.parse_args([]).max_matching_threads == 16
    args = parser.parse_args(["--max_matching_threads", "4"])
    assert args.max_matching_threads == 4
