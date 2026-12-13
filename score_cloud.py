"""MM-PCQA's score of a point cloud in memory, with every random draw seeded: the released test
pipeline, ``test_single_ply.py``, as one function of a cloud and a seed::

    Q = MM-PCQA(V(P), S(P̂)),

``V`` the four projections rendered from the coloured cloud ``P``, ``S`` the six sub-models of
2048 points of its normalised geometry ``P̂``, around the anchors of a farthest-point sampling.
The first anchor is drawn from a generator seeded per call and the network's set-abstraction
centres from the global RNG, forked and seeded for the call, so one cloud and one seed give one
score. Float32 matmuls and convolutions run in IEEE precision.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import open3d as o3d
import torch

from models.multimodal_pcqa import MM_PCQAnet
from test_single_ply import cloud_patches, cloud_projections, network_inputs

# The released weights, trained on WPC: the README's one checkpoint.
RELEASED_WEIGHTS = Path(__file__).resolve().parent / "weights" / "WPC.pth"


class CloudScorer:
    """The released MM-PCQA on one device."""

    def __init__(self, device: torch.device) -> None:
        """Load the released weights.

        Args:
            device: Where the network runs.

        Raises:
            FileNotFoundError: If the weights are not in the fork's ``weights/``.
        """
        network = MM_PCQAnet()
        network.load_state_dict(torch.load(RELEASED_WEIGHTS, map_location=device))
        self._network = network.to(device).eval()
        self._device = device
        # The network's draws come from the global RNG; forking keeps the caller's.
        self._forked = [device] if device.type == "cuda" else []

    def __call__(self, points: np.ndarray, colours: np.ndarray, seed: int) -> float:
        """Q of a cloud on WPC's opinion scale, higher meaning better.

        Args:
            points: Coordinates, ``N × 3``.
            colours: Colours in 0..1, ``N × 3``.
            seed: Seed of every draw: the first anchor and the network's centres.
        """
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        cloud.colors = o3d.utility.Vector3dVector(colours)
        views = cloud_projections(cloud)
        patches = cloud_patches(points, rng=np.random.RandomState(seed))
        images, sub_models = network_inputs(views, patches)
        with torch.random.fork_rng(self._forked), torch.no_grad(), _ieee_float32():
            torch.manual_seed(seed)
            output = self._network(
                images.to(self._device).unsqueeze(0), sub_models.unsqueeze(0).to(self._device)
            )
        score = output.item()
        return score


@contextmanager
def _ieee_float32() -> Iterator[None]:
    """Float32 matmuls and convolutions in IEEE precision for the block, restoring the
    caller's settings after it: PyTorch's defaults leave the convolutions in TF32 on Ampere
    and newer GPUs."""
    matmuls = torch.get_float32_matmul_precision()
    convolutions = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(matmuls)
        torch.backends.cudnn.allow_tf32 = convolutions
