import argparse
import logging
import os

import numpy as np
import torch
from tqdm import tqdm

from gluemap.utils.frame_conversion import (
    read_image_size_and_rotation,
    rotated_hw,
)
from gluemap.utils.load_fn import (
    exif_orientation_enabled,
    load_and_preprocess_images,
    load_and_preprocess_images_1024,
    load_and_preprocess_images_inner,
)

logger = logging.getLogger(__name__)


class DemoBaseDataset:
    """Base class shared by the two-view and star datasets.

    Holds the common preprocessing settings (target image size, patch
    alignment, camera model) and implements lazy/eager image loading
    along with the ``_preload_images`` step that decides whether the
    full set fits in memory.
    """

    def __init__(self, args: argparse.Namespace, patch_size: int = 16) -> None:
        """Initialize size-related settings from ``args`` and ``patch_size``.

        Args:
            args: Parsed CLI/config namespace. Reads optional
                ``camera_model`` (default ``SIMPLE_PINHOLE``) and
                ``orientation_mode`` (default ``EXIF``).
            patch_size: Patch side length the network expects. ``14``
                bumps ``image_size`` to ``518`` (DINO/Pi3-style models);
                anything else sets ``image_size`` to ``512``.
        """
        self.image_size = 512
        self.patch_size = patch_size
        if patch_size == 14:
            self.image_size = 518
        else:
            self.image_size = 512

        self.camera_model = (
            args.camera_model
            if hasattr(args, "camera_model")
            else "SIMPLE_PINHOLE"
        )
        self.apply_exif_orientation = exif_orientation_enabled(args)

        # list of (i, j) tuples, i < j, for immediate sequential neighbors
        self.sequential_edges: list[tuple[int, int]] = []

    @property
    def images_shape_upright(self) -> list[tuple[int, int]]:
        return [
            rotated_hw(*shape, k)
            for shape, k in zip(
                self.images_shape_ori, self.quarter_turns_ccw, strict=True
            )
        ]

    def load_images(
        self,
        indexes: np.ndarray | list[int],
        load_1024: bool = False,
    ) -> (
        tuple[torch.Tensor, list[torch.Tensor], list[list[float]], list[str]]
        | tuple[
            torch.Tensor,
            list[torch.Tensor],
            list[list[float]],
            torch.Tensor,
            list[list[float]],
            list[str],
        ]
    ):
        """Load (or fetch from cache) a subset of images by index.

        When ``_preload_images`` populated the in-memory caches
        (``self.images``, ``self.images_unresized``, ...), the requested
        subset is gathered from those tensors. Otherwise the images
        are read and preprocessed on the fly via
        :func:`gluemap.utils.load_fn.load_and_preprocess_images` (or
        :func:`load_and_preprocess_images_inner` when only the
        ``images_unresized`` cache is populated).

        Args:
            indexes: Iterable of integer indices into ``self.images_list``.
            load_1024: When ``True``, additionally produce the 1024x1024
                variant used by the VGGSfM tracker.

        Returns:
            Without ``load_1024`` (4-tuple): ``(images, images_unresized,
            images_change, image_paths)``. With ``load_1024`` (6-tuple):
            ``(images, images_unresized, images_change, images_1024,
            images_change_1024, image_paths)``. See
            :func:`gluemap.utils.load_fn.load_and_preprocess_images_inner`
            for the ``images_change`` schema.
        """
        image_paths = [
            os.path.join(self.images_path[i], self.images_list[i])
            for i in indexes
        ]

        # for the case with few images, load images beforehand is more efficient
        if hasattr(self, "has_preloaded"):
            images = torch.stack(
                [self.images[i] for i in indexes], dim=0
            ).float()
            images_unresized = [self.images_unresized[i] for i in indexes]
            images_change = [self.images_change[i] for i in indexes]

            if load_1024:
                images_1024 = torch.stack(
                    [self.images_1024[i] for i in indexes], dim=0
                ).float()
                images_change_1024 = [
                    self.images_change_1024[i] for i in indexes
                ]

        else:
            if not hasattr(self, "images_unresized"):
                images, images_unresized, images_change = (
                    load_and_preprocess_images(
                        image_paths,
                        image_size=self.image_size,
                        patch_size=self.patch_size,
                        force_square=self.force_square,
                        quarter_turns_ccw=[
                            self.quarter_turns_ccw[i] for i in indexes
                        ],
                    )
                )
            else:
                images, images_unresized, images_change = (
                    load_and_preprocess_images_inner(
                        [self.images_unresized[i] for i in indexes],
                        image_size=self.image_size,
                        patch_size=self.patch_size,
                        force_square=self.force_square,
                    )
                )

            if load_1024:
                images_1024, images_change_1024 = (
                    load_and_preprocess_images_1024(images_unresized)
                )

        if not load_1024:
            return images, images_unresized, images_change, image_paths
        else:
            return (
                images,
                images_unresized,
                images_change,
                images_1024,
                images_change_1024,
                image_paths,
            )

    # -----------------------------------------------------------------
    # Utility functions
    # -----------------------------------------------------------------
    def _preload_images(self, args: argparse.Namespace) -> None:
        """Probe image shapes and, when feasible, eagerly preload all images.

        Read the stored height and width and the EXIF quarter turns for each
        image. In ``NONE`` mode all turns are zero.

        Choose the model canvas from the shapes after those turns. Use a
        rectangular canvas only when all images share a landscape shape.

        Build camera groups using the stored shapes. ``SHARED`` groups by
        shape and ``PER_FOLDER`` groups by folder and shape. ``PER_CAMERA``
        assigns one camera per image.

        For collections under 50 images, cache the unresized tensors and
        both sets of model inputs along with their resize parameters.

        Args:
            args: Parsed CLI/config namespace. Reads optional
                ``intrinsics_mode`` (default ``SHARED``).
        """
        image_paths = [
            os.path.join(root, name)
            for root, name in zip(
                self.images_path, self.images_list, strict=True
            )
        ]
        self.images_shape_ori = []
        # Per-image CCW quarter turns (0–3) from stored pixels to upright.
        self.quarter_turns_ccw = []
        for path in tqdm(image_paths):
            shape, turns = read_image_size_and_rotation(
                path, apply_exif_orientation=self.apply_exif_orientation
            )
            self.images_shape_ori.append(shape)
            self.quarter_turns_ccw.append(turns)

        upright_shapes = self.images_shape_upright
        unique_shapes = set(upright_shapes)
        if (
            len(unique_shapes) == 1
            and upright_shapes[0][0] < upright_shapes[0][1]
        ):
            self.force_square = False
        else:
            self.force_square = True

        self.intrinsics_mapping = {}
        mode = getattr(args, "intrinsics_mode", "SHARED")

        if mode == "SHARED":
            shape_to_intrinsics_idx = {}
            intrinsics_idx = 0
            for i, shape in enumerate(self.images_shape_ori):
                if shape not in shape_to_intrinsics_idx:
                    shape_to_intrinsics_idx[shape] = intrinsics_idx
                    intrinsics_idx += 1
                self.intrinsics_mapping[i] = shape_to_intrinsics_idx[shape]
        elif mode == "PER_FOLDER":
            key_to_intrinsics_idx: dict[tuple[str, tuple[int, int]], int] = {}
            intrinsics_idx = 0
            for i, shape in enumerate(self.images_shape_ori):
                folder = os.path.dirname(self.images_list[i])
                key = (folder, shape)
                if key not in key_to_intrinsics_idx:
                    key_to_intrinsics_idx[key] = intrinsics_idx
                    intrinsics_idx += 1
                self.intrinsics_mapping[i] = key_to_intrinsics_idx[key]
        elif mode == "PER_CAMERA":
            self.intrinsics_mapping = {
                i: i for i in range(len(self.images_list))
            }
        else:
            raise ValueError(f"Unknown intrinsics_mode: {mode!r}")

        # if the number of images is fewer than 50, directly load the images
        if len(self.images_list) < 50:
            self.has_preloaded = True
            self.images, self.images_unresized, self.images_change = (
                load_and_preprocess_images(
                    image_paths,
                    image_size=self.image_size,
                    patch_size=self.patch_size,
                    force_square=self.force_square,
                    quarter_turns_ccw=self.quarter_turns_ccw,
                )
            )
            self.images_1024, self.images_change_1024 = (
                load_and_preprocess_images_1024(self.images_unresized)
            )
        else:
            logger.warning("images are not preloaded!")

        logger.info("preload image done")
