"""Use upright inputs for inference and store geometry in the file's pixel grid.

The EXIF Orientation tag describes how to display the stored pixels. For
supported tags, the models see an upright copy made with quarter turns.
Predictions return to the stored frame before reconstruction, following
COLMAP's coordinate convention.
"""

import logging
import struct

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

EXIF_ORIENTATION_TAG = 274

# Counter-clockwise quarter turns from stored pixels to upright pixels.
_UPRIGHT_TURNS = {1: 0, 3: 2, 6: 3, 8: 1}
_MIRRORED_EXIF_ORIENTATIONS = {2, 4, 5, 7}


def upright_rot90(image: Image.Image, image_path: str) -> int:
    """Read counter-clockwise quarter turns from an open image's metadata."""
    try:
        orientation = image.getexif().get(EXIF_ORIENTATION_TAG)
    except (OSError, SyntaxError, TypeError, ValueError, struct.error) as exc:
        logger.warning(
            "Ignoring unreadable EXIF metadata in %s: %s", image_path, exc
        )
        return 0
    if orientation is None:
        return 0
    if isinstance(orientation, int):
        if orientation in _UPRIGHT_TURNS:
            return _UPRIGHT_TURNS[orientation]
        # Mirrored orientations require a reflection that COLMAP skips.
        if orientation in _MIRRORED_EXIF_ORIENTATIONS:
            logger.warning(
                "Ignoring mirrored EXIF Orientation in %s: %d",
                image_path,
                orientation,
            )
            return 0
    logger.warning(
        "Ignoring invalid EXIF Orientation in %s: %r", image_path, orientation
    )
    return 0


def read_image_size_and_rotation(
    image_path: str, *, apply_exif_orientation: bool = True
) -> tuple[tuple[int, int], int]:
    """Probe stored (height, width) and upright turns without decoding."""
    with Image.open(image_path) as image:
        width, height = image.size
        turns = (
            upright_rot90(image, image_path) if apply_exif_orientation else 0
        )
    return (height, width), turns


def read_upright_rot90(image_path: str) -> int:
    """Quarter turns (CCW) that make the stored image upright.

    Reads metadata without decoding pixels. Missing or unsupported tags
    produce zero turns.
    """
    return read_image_size_and_rotation(image_path)[1]


def rotated_hw(height: int, width: int, k: int) -> tuple[int, int]:
    """``(height, width)`` after ``k`` quarter turns."""
    return (width, height) if k % 2 else (height, width)


def rot90_image(image: torch.Tensor, k: int) -> torch.Tensor:
    """Rotate a ``(..., H, W)`` image ``k`` quarter turns CCW (exact)."""
    k %= 4
    return image if k == 0 else torch.rot90(image, k, dims=(-2, -1))


def rot90_pixel_transform(k: int, width: int, height: int) -> np.ndarray:
    """Map pixel coordinates through ``k`` counter-clockwise quarter turns.

    The 3x3 matrix uses COLMAP's continuous coordinates. The top-left
    image corner is the origin, and the first pixel center is (0.5, 0.5).
    """
    transform = np.eye(3)
    for _ in range(k % 4):
        # One CCW turn: (x, y) -> (y, w - x); the new image is h x w.
        step = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, width], [0.0, 0.0, 1.0]])
        transform = step @ transform
        width, height = height, width
    return transform


def rot90_camera_rotation(k: int) -> np.ndarray:
    """Rotation ``R`` with ``x_rotated = R @ x_stored`` in camera coordinates.

    It matches :func:`rot90_pixel_transform`: rotating the image ``k``
    quarter turns is rotating the camera about its optical axis.
    """
    rotation = np.eye(3)
    rotation[:2, :2] = rot90_pixel_transform(k, 1, 1)[:2, :2]
    return rotation


def _pixels_to_stored(
    k: int, stored_hw: tuple[int, int], image_change
) -> np.ndarray:
    """Undo resize and padding, then undo the upright turn."""
    height, width = stored_hw
    sx, sy, ox, oy = image_change
    resize_inverse = np.array(
        [[1 / sx, 0, -ox / sx], [0, 1 / sy, -oy / sy], [0, 0, 1]]
    )
    return (
        np.linalg.inv(rot90_pixel_transform(k, width, height)) @ resize_inverse
    )


def _transform_points(
    points: torch.Tensor, transform: np.ndarray
) -> torch.Tensor:
    matrix = torch.as_tensor(
        transform, dtype=points.dtype, device=points.device
    )
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def _transform_intrinsics(
    intrinsics: torch.Tensor, transform: np.ndarray, k: int
) -> torch.Tensor:
    matrix = torch.as_tensor(
        transform, dtype=intrinsics.dtype, device=intrinsics.device
    )
    rotation = torch.as_tensor(
        rot90_camera_rotation(k),
        dtype=intrinsics.dtype,
        device=intrinsics.device,
    )
    # The pixel map acts on the output and the camera rotation on the rays.
    return matrix @ intrinsics @ rotation


def points_to_stored(
    points: torch.Tensor, k: int, stored_hw: tuple[int, int]
) -> torch.Tensor:
    """Map upright pixels to stored pixels."""
    return _transform_points(
        points, _pixels_to_stored(k, stored_hw, (1, 1, 0, 0))
    )


def intrinsics_to_stored(
    intrinsics: torch.Tensor, k: int, stored_hw: tuple[int, int]
) -> torch.Tensor:
    """Map upright intrinsics to the stored pixel grid and camera axes."""
    return _transform_intrinsics(
        intrinsics, _pixels_to_stored(k, stored_hw, (1, 1, 0, 0)), k
    )


def extrinsics_to_stored(
    extrinsics: torch.Tensor, ks: list[int], world_k: int
) -> torch.Tensor:
    """Map ``(N, 4, 4)`` (or ``(N, 3, 4)``) cam-from-world poses predicted on
    upright images to the stored frame.

    Each camera ``j`` is turned back by its own ``ks[j]``. The models put the
    world at the first (reference) view's camera, so the world is turned by
    ``world_k`` too, keeping it the reference camera's stored frame. Points
    in that world map with :func:`world_points_to_stored`.
    """
    out = extrinsics.clone()
    world = torch.as_tensor(
        rot90_camera_rotation(world_k), dtype=extrinsics.dtype
    ).to(extrinsics.device)
    for j, k in enumerate(ks):
        cam = torch.as_tensor(
            rot90_camera_rotation(k).T, dtype=extrinsics.dtype
        ).to(extrinsics.device)
        out[j, :3, :3] = cam @ extrinsics[j, :3, :3] @ world
        out[j, :3, 3] = cam @ extrinsics[j, :3, 3]
    return out


def world_points_to_stored(points: torch.Tensor, world_k: int) -> torch.Tensor:
    """Map ``(..., 3)`` world points to the world of
    :func:`extrinsics_to_stored` with the same ``world_k``."""
    if world_k % 4 == 0:
        return points
    world = torch.as_tensor(
        rot90_camera_rotation(world_k), dtype=points.dtype
    ).to(points.device)
    # x_stored = R^T x_upright, as row vectors: x_upright @ R.
    return points @ world


def restore_predictions(
    predictions: dict,
    images_change,
    stored_shapes: list[tuple[int, int]],
    quarter_turns_ccw: list[int],
) -> None:
    """Restore one prediction batch to the stored image frame.

    Undo padding, resize, and upright rotation for tracks and intrinsics.
    Convert poses to the stored camera axes and virtual points to the first
    view's stored camera frame. Update predictions in place. Each supplied
    tensor has a leading batch dimension of one.
    """
    for view, (change, shape, k) in enumerate(
        zip(images_change, stored_shapes, quarter_turns_ccw, strict=True)
    ):
        pixel_transform = _pixels_to_stored(k, shape, change)
        for key in ("tracks", "tracks_virtual"):
            if key in predictions:
                tracks = predictions[key]
                tracks[0, view] = _transform_points(
                    tracks[0, view], pixel_transform
                )
        if "intrinsics" in predictions:
            intrinsics = predictions["intrinsics"]
            intrinsics[0, view] = _transform_intrinsics(
                intrinsics[0, view], pixel_transform, k
            )

    if any(quarter_turns_ccw):
        reference_turn = quarter_turns_ccw[0]
        if "extrinsics" in predictions:
            extrinsics = predictions["extrinsics"]
            extrinsics[0] = extrinsics_to_stored(
                extrinsics[0], quarter_turns_ccw, reference_turn
            )
        if predictions.get("points3d_virtual") is not None:
            predictions["points3d_virtual"] = world_points_to_stored(
                predictions["points3d_virtual"], reference_turn
            )
