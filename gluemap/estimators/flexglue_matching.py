"""Keypoint matching and covisibility scoring of image pairs with FlexGlue."""

from dataclasses import dataclass

import numpy as np
import torch
from lightglue import ALIKED


@dataclass
class ImageDescription:
    """What FlexGlue needs to match one image, held on the CPU."""

    features: torch.Tensor  # (C, h, w), float16
    image_size: torch.Tensor  # (2,), (w, h) of the described crop
    keypoints: torch.Tensor  # (K, 2) in the crop, corner origin


def crop_box(
    image_change_1024: np.ndarray | torch.Tensor,
    image_shape: np.ndarray | torch.Tensor,
) -> tuple[int, int, int, int]:
    """``(x0, y0, w, h)`` of the unpadded image inside the 1024 canvas."""
    scale_x, scale_y, x_off, y_off = (float(v) for v in image_change_1024)
    height, width = (int(v) for v in image_shape)
    return (
        int(round(x_off)),
        int(round(y_off)),
        int(round(width * scale_x)),
        int(round(height * scale_y)),
    )


class FlexGlueMatcher:
    """Matches the ALIKED keypoints of image pairs with FlexGlue.

    Coordinates: images come padded (white) to 1024x1024. FlexGlue squashes
    its input to ``describe_resize`` as in training, so the padding is cropped
    off first. ALIKED puts pixel centers at integer coordinates, FlexGlue and
    COLMAP at ``+0.5``; keypoints are shifted once, right after detection.

    Args:
        model: The FlexGlue model.
        device: Inference device.
        max_num_keypoints: Maximum number of keypoints per image.
        extractor: Keypoint detector; defaults to ALIKED.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: str | torch.device = "cuda",
        max_num_keypoints: int = 4096,
        extractor: torch.nn.Module | None = None,
    ) -> None:
        # Unwrap DistributedDataParallel: only forward() goes through it.
        self.model = getattr(model, "module", model)
        self.device = device
        if extractor is None:
            extractor = (
                ALIKED(
                    max_num_keypoints=max_num_keypoints,
                    detection_threshold=0.005,
                )
                .eval()
                .to(device)
            )
        self.extractor = extractor

    @torch.no_grad()
    def describe(
        self,
        image_1024: torch.Tensor,
        image_change_1024: np.ndarray | torch.Tensor,
        image_shape: np.ndarray | torch.Tensor,
    ) -> tuple[ImageDescription, torch.Tensor]:
        """Detect keypoints and compute dense features of one image.

        Returns:
            The description, and the ``(K, 2)`` keypoints in pixels of the
            image before resize and padding (COLMAP convention).
        """
        x0, y0, w, h = crop_box(image_change_1024, image_shape)
        crop = image_1024[:, y0 : y0 + h, x0 : x0 + w].to(self.device)
        keypoints = self.extractor.extract(crop[None])["keypoints"][0] + 0.5
        described = self.model.descriptor(
            {"image": [crop]}, resize=self.model.conf.describe_resize
        )
        height, width = (int(v) for v in image_shape)
        scale = keypoints.new_tensor([width / w, height / h])
        description = ImageDescription(
            features=described["features"][0].half().cpu(),
            image_size=described["image_size"][0].float().cpu(),
            keypoints=keypoints.float().cpu(),
        )
        return description, (keypoints * scale).float().cpu()

    def _batch(self, descriptions: list[ImageDescription]) -> dict:
        """Stack descriptions; missing keypoints are padded far off-image."""
        image_size = torch.stack([d.image_size for d in descriptions])
        num = max(1, max(len(d.keypoints) for d in descriptions))
        # Off-image points never pass FlexGlue's border check, and are too far
        # away to be the nearest neighbor of a point with a valid match.
        keypoints = (-10 * image_size)[:, None].repeat(1, num, 1)
        for b, d in enumerate(descriptions):
            keypoints[b, : len(d.keypoints)] = d.keypoints
        features = torch.stack([d.features for d in descriptions])
        return {
            "features": features.to(self.device).float(),
            "image_size": image_size.to(self.device),
            "keypoints": keypoints.to(self.device),
        }

    @torch.no_grad()
    def match(
        self,
        images0: list[ImageDescription],
        images1: list[ImageDescription],
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Match pairs ``(images0[b], images1[b])`` in one batch.

        Returns:
            ``(covisibility, matches, scores)``: the ``(B,)`` probability that
            the two images show the same place, and per pair the ``(M, 2)``
            int32 keypoint indices and ``(M,)`` match confidences.
        """
        pred = self.model.match(
            self._batch(images0), self._batch(images1), sparse=True
        )
        matches0 = pred["matches0"].cpu()
        scores0 = pred["matching_scores0"].float().cpu()
        matches, scores = [], []
        for b, (d0, d1) in enumerate(zip(images0, images1, strict=True)):
            m0 = matches0[b, : len(d0.keypoints)]
            valid = (m0 >= 0) & (m0 < len(d1.keypoints))
            idx0 = torch.where(valid)[0]
            matches.append(torch.stack([idx0, m0[idx0]], -1).int())
            scores.append(scores0[b, idx0])
        return pred["covisibility_score"].float().cpu(), matches, scores
