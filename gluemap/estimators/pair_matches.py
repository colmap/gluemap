"""Keypoint matches of image pairs, and the star tracks they induce."""

from __future__ import annotations

import numpy as np
import torch


class PairMatches:
    """Keypoints per image plus keypoint-to-keypoint matches per image pair.

    Every image has one fixed keypoint set, so a keypoint matched in several
    pairs has identical coordinates in all of them. Track establishment merges
    identical points, which chains tracks across stars.

    Args:
        keypoints: Per image, ``(K, 2)`` float tensor of keypoints in pixels of
            the stored image, COLMAP convention (pixel centers at ``+0.5``).
        matches: Maps ``(i, j)`` with ``i < j`` to ``(index, score)``, an
            ``(M, 2)`` integer tensor of keypoint indices in images ``i`` and
            ``j`` and the ``(M,)`` float match confidences.
    """

    def __init__(
        self,
        keypoints: list[torch.Tensor],
        matches: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        self.keypoints = keypoints
        self.matches = matches

    @classmethod
    def from_outputs(cls, outputs: dict) -> PairMatches:
        """Build from the output dict of the FlexGlue matching stage."""
        matches = {}
        for (i, j), index, score in zip(
            np.asarray(outputs["pairs"]).tolist(),
            outputs["matches"],
            outputs["match_scores"],
            strict=True,
        ):
            if i > j:
                i, j, index = j, i, index.flip(-1)
            matches[(i, j)] = (index, score)
        return cls(outputs["keypoints"], matches)

    def restrict(self, kept: list[int]) -> PairMatches:
        """Keep only the images ``kept`` (sorted), renumbered ``0..len-1``."""
        old_to_new = {old: new for new, old in enumerate(kept)}
        return PairMatches(
            [self.keypoints[i] for i in kept],
            {
                (old_to_new[i], old_to_new[j]): match
                for (i, j), match in self.matches.items()
                if i in old_to_new and j in old_to_new
            },
        )

    def star_tracks(
        self, star: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tracks of the center image ``star[0]``'s keypoints in the star.

        Returns:
            ``(tracks, vis, conf)`` of shapes ``(1, S, K, 2)``, ``(1, S, K)``
            and ``(1, S, K)``. Unmatched entries have zero ``vis``/``conf``.
        """
        center = star[0]
        keypoints = self.keypoints[center]
        tracks = torch.zeros(1, len(star), len(keypoints), 2)
        vis = torch.zeros(1, len(star), len(keypoints))
        tracks[0, 0] = keypoints
        vis[0, 0] = 1.0
        for s, neighbor in enumerate(star[1:], start=1):
            key = (min(center, neighbor), max(center, neighbor))
            if key not in self.matches:
                continue
            index, score = self.matches[key]
            index = index.long()
            center_col = 0 if center < neighbor else 1
            idx_center, idx_neighbor = (
                index[:, center_col],
                index[:, 1 - center_col],
            )
            tracks[0, s, idx_center] = self.keypoints[neighbor][idx_neighbor]
            vis[0, s, idx_center] = score
        return tracks, vis, vis.clone()

    def attach_tracks(self, predictions_dict: dict) -> None:
        """Set ``tracks``/``vis``/``conf`` of every star, in stored pixels."""
        stars = [self.star_tracks(s) for s in predictions_dict["indexes"]]
        for k, key in enumerate(("tracks", "vis", "conf")):
            predictions_dict[key] = [star[k] for star in stars]
