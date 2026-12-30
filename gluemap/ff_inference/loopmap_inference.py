import torch
from loopmap import LoopMapper

from gluemap.ff_inference.local_inference import LocalInference


class LoopMapLocalInference(LocalInference):
    """Local inference for the LoopMap backbone.

    LoopMap repeats its refinement pass until its latent tokens settle, so the
    number of passes differs between batches. It selects its own autocast
    dtype; ``dtype`` is not used.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__(model, device, dtype)
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model = model.module
        # LoopMapper would otherwise replace the weights by INT8 ones in place.
        self.mapper = LoopMapper(
            model, device, memory_efficient={"quantize_weights": False}
        )

    def predict(self, batch: dict) -> dict:
        """Run LoopMap on a batch of images.

        Args:
            batch: Dict with ``"images"`` of shape ``(B, N, 3, H, W)``, where
                ``H`` and ``W`` are multiples of LoopMap's patch size (16).

        Returns:
            Dict with ``depth`` of shape ``(B, N, H, W, 1)``, ``depth_conf`` of
            shape ``(B, N, H, W)``, ``extrinsics`` of shape ``(B, N, 4, 4)``
            and ``intrinsics`` of shape ``(B, N, 3, 3)``. LoopMap does not
            predict a confidence, so ``depth_conf`` is one everywhere.
        """
        results = [
            self.mapper.loop(images).stop_result for images in batch["images"]
        ]
        # The mapper returns inference tensors. Stacking copies them to normal
        # tensors, which later stages can update in place.
        depth = torch.stack([result.depth for result in results])
        camera_to_world = torch.stack(
            [result.camera_to_world for result in results]
        )
        return {
            "depth": depth.unsqueeze(-1),
            "depth_conf": torch.ones_like(depth),
            "extrinsics": torch.linalg.inv(camera_to_world),
            "intrinsics": torch.stack(
                [result.intrinsics for result in results]
            ),
        }
