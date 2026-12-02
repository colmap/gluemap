import numpy as np
import torch

from gluemap.math.scaling import rescale_tracks_single, standardize_query_points

TRACKERS = ("flexglue", "vggsfm")


class TrackInference:
    """Point tracking from the query (first) frame of a star to all frames.

    Subclasses implement :meth:`_track`, which returns tracks in the padded
    1024-px frame (``images_1024``); this base class handles the dummy-track
    shortcut and the mapping back to the ``images_change`` frame.
    """

    def __init__(
        self, model_track: torch.nn.Module | None, device: str = "cuda"
    ) -> None:
        # Unwrap DistributedDataParallel: the trackers are called through
        # their own methods, not forward().
        self.model_track = getattr(model_track, "module", model_track)
        self.device = device

    def predict(
        self,
        batch: dict[str, torch.Tensor],
        use_dummy_tracks: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run the tracker or produce dummy tracks.

        Args:
            batch: dict with keys images, images_1024, query_points, indexes,
                   images_change_1024, images_change, images_shape_ori.
            use_dummy_tracks: if True, create dummy tracks from query_points.

        Returns:
            dict with keys "track" (B, S, N, 2), "vis" (B, S, N) and
            "conf" (B, S, N).
        """
        query_points = batch["query_points"].to(self.device)
        num_frames = batch["images"].shape[1]

        if use_dummy_tracks:
            track = query_points.unsqueeze(1).expand(-1, num_frames, -1, -1)
            return {
                "track": track,
                "vis": torch.ones_like(track[..., 0]),
                "conf": torch.ones_like(track[..., 0]),
            }

        track, vis, conf = self._track(batch, query_points)

        # Rescale tracks from 1024 space to original image coordinates
        indexes = batch["indexes"]
        images_change_1024 = batch["images_change_1024"]
        images_change = batch["images_change"]

        for i in range(indexes.shape[0]):
            for j, _idx_inner in enumerate(indexes[i].tolist()):
                track[i : i + 1, j : j + 1] = standardize_query_points(
                    rescale_tracks_single(
                        track[i : i + 1, j : j + 1],
                        images_change_1024[i][j],
                    ),
                    images_change[i][j],
                )

        return {"track": track, "vis": vis, "conf": conf}

    def _track(
        self, batch: dict[str, torch.Tensor], query_points: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(track, vis, conf)`` with tracks in the 1024-px frame."""
        raise NotImplementedError


class VGGSfMTrackInference(TrackInference):
    """Point tracking using the VGGSfM tracker."""

    def _track(
        self, batch: dict[str, torch.Tensor], query_points: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        images_1024 = batch["images_1024"].to(self.device)

        tracks_all = []
        vis_all = []
        scores_all = []

        for i in range(images_1024.shape[0]):
            fine_pred_track, _, pred_vis, pred_score = self.model_track(
                images_1024[i : i + 1], query_points[i : i + 1]
            )
            tracks_all.append(fine_pred_track)
            vis_all.append(pred_vis)
            scores_all.append(pred_score)

        track = torch.cat(tracks_all, dim=0)
        vis = torch.cat(vis_all, dim=0)
        conf = torch.cat(scores_all, dim=0)
        return track, vis, conf


class FlexGlueTrackInference(TrackInference):
    """Star tracks from FlexGlue sparse-to-dense matching.

    FlexGlue (Lindenberger et al., 2026) predicts, for each query keypoint
    of one image, its sub-pixel location in another image, together with a
    confidence and a forward-backward cycle check. A star's tracks are the
    query keypoints of frame 0 matched into every other frame, so every
    frame shares the query image's features and needs one matcher pass.

    Conventions handled here:

    * ``images_1024`` is padded (white) to 1024x1024. FlexGlue squashes its
      input to ``describe_resize`` (512x512) as in training, so the padding
      is cropped off first and coordinates are shifted by the pad offset.
    * The query keypoints (lightglue ALIKED) put pixel centers at integer
      coordinates; FlexGlue puts them at ``+0.5`` (COLMAP convention). Points
      are shifted on the way in and back on the way out, so the output tracks
      keep the query-point convention.

    ``vis`` is the FlexGlue confidence where the match passes the filter
    threshold, cycle check, border check and (optional) pair covisibility
    gate, and 0 otherwise; ``conf`` is the raw confidence.
    """

    def __init__(
        self,
        model_track: torch.nn.Module,
        device: str = "cuda",
        frames_per_batch: int = 8,
    ) -> None:
        super().__init__(model_track, device)
        self.frames_per_batch = max(1, frames_per_batch)

    @staticmethod
    def _crop_box(
        image_change_1024: np.ndarray | torch.Tensor,
        image_shape_ori: np.ndarray | torch.Tensor,
    ) -> tuple[int, int, int, int]:
        """``(x0, y0, w, h)`` of the unpadded image inside the 1024 canvas."""
        scale_x, scale_y, x_off, y_off = (float(v) for v in image_change_1024)
        height, width = (int(v) for v in image_shape_ori)
        return (
            int(round(x_off)),
            int(round(y_off)),
            int(round(width * scale_x)),
            int(round(height * scale_y)),
        )

    @torch.no_grad()
    def _track(
        self, batch: dict[str, torch.Tensor], query_points: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        matcher = self.model_track
        images_1024 = batch["images_1024"]
        B, S = images_1024.shape[:2]
        N = query_points.shape[1]

        track = query_points.new_zeros(B, S, N, 2)
        vis = query_points.new_zeros(B, S, N)
        conf = query_points.new_zeros(B, S, N)

        for b in range(B):
            boxes = [
                self._crop_box(
                    batch["images_change_1024"][b][j],
                    batch["images_shape_ori"][b][j],
                )
                for j in range(S)
            ]
            crops = [
                images_1024[b, j, :, y0 : y0 + h, x0 : x0 + w].to(self.device)
                for j, (x0, y0, w, h) in enumerate(boxes)
            ]
            # Dense features of every frame, once: (S, C, h', w'), (S, 2)
            described = matcher.descriptor(
                {"image": crops}, resize=matcher.conf.describe_resize
            )
            features, image_size = (
                described["features"],
                described["image_size"],
            )
            offsets = query_points.new_tensor([box[:2] for box in boxes])

            # Query keypoints in the cropped query image, corner origin.
            kpts0 = query_points[b] - offsets[0] + 0.5

            # The query frame tracks itself.
            x0, y0, w, h = boxes[0]
            inside = (
                (kpts0 > 0).all(-1)
                & (kpts0[:, 0] < w)
                & (kpts0[:, 1] < h)
            ).float()
            track[b, 0] = query_points[b]
            vis[b, 0] = inside
            conf[b, 0] = inside

            for start in range(1, S, self.frames_per_batch):
                frames = list(range(start, min(start + self.frames_per_batch, S)))
                n = len(frames)
                data0 = {
                    "features": features[:1].expand(n, -1, -1, -1),
                    "image_size": image_size[:1].expand(n, -1),
                    "keypoints": kpts0[None].expand(n, -1, -1),
                }
                data1 = {
                    "features": features[frames],
                    "image_size": image_size[frames],
                }
                pred = matcher.match(data0, data1)

                confidence = pred["confidence0"].float()
                valid = pred["valid0"] & (
                    confidence >= matcher.conf.filter_threshold
                )
                points = (
                    pred["p2d0_i1"].float()
                    - 0.5
                    + offsets[frames][:, None, :]
                )
                track[b, frames] = points
                vis[b, frames] = torch.where(valid, confidence, 0.0)
                conf[b, frames] = confidence

        return track, vis, conf


def create_track_inference(
    tracker: str,
    model_track: torch.nn.Module | None,
    device: str = "cuda",
    **kwargs,
) -> TrackInference:
    """Build the track inference backend named ``tracker``.

    Args:
        tracker: one of :data:`TRACKERS`.
        model_track: the loaded tracker model (may be ``None`` when only
            dummy tracks are used).
        device: inference device.
        **kwargs: backend-specific options (``frames_per_batch`` for
            FlexGlue).
    """
    if tracker == "flexglue":
        return FlexGlueTrackInference(model_track, device, **kwargs)
    if tracker == "vggsfm":
        return VGGSfMTrackInference(model_track, device)
    raise ValueError(f"Unknown tracker {tracker!r}, expected one of {TRACKERS}")
