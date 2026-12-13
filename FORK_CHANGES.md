# How this fork differs from the original MM-PCQA code

**Original:** [zzc-1998/MM-PCQA](https://github.com/zzc-1998/MM-PCQA), commit `ec982c1`, the code of
*MM-PCQA: Multi-Modal Learning for No-reference Point Cloud Quality Assessment* (Zhang et al.,
IJCAI 2023). **Fork:** [vape-metric/MM-PCQA](https://github.com/vape-metric/MM-PCQA), branch
`main`. `git diff ec982c1` shows every change.

The fork serves the comparison of the VAPE project, where MM-PCQA scores point clouds with the
released WPC weights. VAPE loads `score_cloud.py` in its own environment (torch 2.9.1, torchvision
0.24.1, Open3D 0.20, NumPy 2.5); the release runs unchanged there, so no package is added or pinned.

## 1. Changes

- **`score_cloud.py` (new): the released test pipeline on a cloud in memory, every draw seeded.**
  `CloudScorer(device)(points, colours, seed)` runs `test_single_ply.py`'s four projections, six
  sub-models and preprocessing, and the released network (`weights/WPC.pth`). Upstream draws at
  random three times per cloud and seeds none: the first farthest-point anchor of the sub-models
  (NumPy's global RNG) and the first centre of each of the point network's two set-abstraction
  layers (torch's global RNG). The scorer draws the first from a `RandomState` seeded per call and
  the others from torch's global RNG, forked and seeded for the call, so one cloud and one seed
  give one score and the caller's RNG states are left as they were. The draws matter: the
  authors' example cloud scores 17.15, 18.86 and 14.83 with seeds 0, 1 and 2. Float32 matmuls and
  convolutions run in IEEE precision; PyTorch's defaults put the convolutions in TF32 on Ampere,
  which moves the score by 1.4·10⁻⁴ to 2.6·10⁻² (median 6.1·10⁻³) over the 60 unions of section 3.
- **`test_single_ply.py`: the two readers split from their bodies.** `ply2projections` and
  `knn_patch` read the PLY file and hand the cloud to `cloud_projections` and `cloud_patches`,
  which hold their original bodies; `main()`'s preprocessing of the four projections and six
  patches is `network_inputs`; `farthest_point_sample` takes the generator of its draws, NumPy's
  global one by default. The script computes what it computed. `torch.load` maps the weights to
  the device, so the script also runs without a GPU.
- **`mm_pcqa_modules.py` (new) and `models/backbones.py`: the point network's helpers under a name
  of their own.** `backbones.py` imported `utils.pointnet2_utils`. In a process that has imported
  the CUTLASS DSL, as VAPE's has, `sys.path` holds a regular package `utils`
  (`cutlass/base_dsl/utils`), which wins over the fork's namespace package `utils`, and the import
  failed. `mm_pcqa_modules.py` loads `utils/pointnet2_utils.py` from its file as
  `mm_pcqa_pointnet2_utils`, and `backbones.py` imports the same two classes from it.
- **`test_score_cloud.py` (new):** the scorer against the script's file pipeline on a seeded cloud,
  bit for bit (needs `weights/WPC.pth`).
- `.gitignore`: bytecode, build products, logs (the released `logs/` stay tracked) and `weights`,
  the released weights, fetched by hand from the authors' OneDrive.
- Removed, both from the fork's first commit: `eval_wpc.py`, a one-off check of the weights on
  the authors' preprocessed WPC data through their dataset class, which needs pandas, and
  `csvfiles/*/subset_30.csv`, the 30-object subset lists of WPC, SJTU and WPC2.0 it read.

## 2. Kept as released

The network and its weights; the projections (a hidden 1080 × 1920 Open3D window, four quarter
turns about the vertical at 5.82 pixels of drag per degree, the white background cropped away);
the sub-models (six farthest-point anchors on the geometry normalised to the unit sphere, the 2048
nearest neighbours of each); the test preprocessing (centre crop of 224, ImageNet normalisation);
the download of ImageNet's ResNet-50 when the network is built, which the strict load of
`WPC.pth` overwrites (torch caches the file); `backbones.py`'s two identical definitions of
`resnet50`; and the training code (`train.py`, `utils/MultimodalDataset.py`, `utils/loss.py`,
`utils/get_patch.py`, `utils/get_projections.py`), which reads pandas and is not run here.

## 3. Verification

The reference is the original code, upstream `ec982c1` extracted from git, run on PLY files with
NumPy seeded before the sub-models and torch right before the forward, in IEEE float32. On the 60
unions of VAPE's paper ladder (ten ONCE samples at three distortion levels, each at the sweep's
start and truth), seed 2026, the scorer loaded the way VAPE loads it gives the same projections,
sub-models, network inputs and scores, bit for bit, 60 of 60. VAPE's comparison on the same
ten samples at the 45° level recorded the release's values at the sweep's start and truth, 20 of
20. An evaluation takes 0.33 to 0.37 s on an RTX 3090 (projections 0.22 to 0.25 s, sub-models
0.02 s, network 0.08 s) with 0.78 GiB on the GPU.
