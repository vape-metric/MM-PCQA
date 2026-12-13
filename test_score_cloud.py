"""The in-memory scorer against the release's single-cloud pipeline on the same cloud written to a
PLY file: its projections, its patches with NumPy's draw seeded, main()'s preprocessing and the
network with torch's draws seeded right before the forward."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest
import torch

from models.multimodal_pcqa import MM_PCQAnet
from score_cloud import RELEASED_WEIGHTS, CloudScorer
from test_single_ply import knn_patch, network_inputs, ply2projections

_POINTS = 20_000
_BYTE = 255
_SPREAD = (1.0, 0.5, 0.25)
_SEED = 2026
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def cloud() -> tuple[np.ndarray, np.ndarray]:
    """A seeded ellipsoidal cloud with colours on the byte grid, which a PLY file keeps."""
    rng = np.random.default_rng(_SEED)
    points = rng.normal(size=(_POINTS, 3)) * _SPREAD
    colours = rng.integers(0, _BYTE + 1, size=(_POINTS, 3)) / _BYTE
    cloud = (points, colours)
    return cloud


@pytest.fixture
def ieee_float32() -> Iterator[None]:
    """Float32 matmuls and convolutions in IEEE precision, as the scorer runs them."""
    matmuls = torch.get_float32_matmul_precision()
    convolutions = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    yield
    torch.set_float32_matmul_precision(matmuls)
    torch.backends.cudnn.allow_tf32 = convolutions


@pytest.mark.usefixtures("ieee_float32")
@pytest.mark.skipif(not RELEASED_WEIGHTS.is_file(), reason=f"no weights at {RELEASED_WEIGHTS}")
def test_score_equals_the_release(cloud: tuple[np.ndarray, np.ndarray], tmp_path: Path) -> None:
    """One cloud and one seed give the release's score, bit for bit."""
    points, colours = cloud
    ply = tmp_path / "cloud.ply"
    written = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    written.colors = o3d.utility.Vector3dVector(colours)
    o3d.io.write_point_cloud(ply, written)
    views = ply2projections(str(ply))
    np.random.seed(_SEED)
    patches = knn_patch(str(ply))
    images, sub_models = network_inputs(views, patches)
    network = MM_PCQAnet()
    network.load_state_dict(torch.load(RELEASED_WEIGHTS, map_location=_DEVICE))
    network = network.to(_DEVICE).eval()
    torch.manual_seed(_SEED)
    with torch.no_grad():
        release = network(images.to(_DEVICE).unsqueeze(0), sub_models.unsqueeze(0).to(_DEVICE))
    assert CloudScorer(_DEVICE)(points, colours, _SEED) == release.item()
