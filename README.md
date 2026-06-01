# DenseSfM

Official implementation of **DenseSfM**, a Structure-from-Motion pipeline that integrates dense matching with a multiview refinement step for high-accuracy 3D reconstruction.

---

## Installation

### 1. Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Custom COLMAP Build (required for SfM refinement)

The SfM refinement step relies on a custom-patched COLMAP that exposes additional bundle adjustment interfaces.  
Please follow the COLMAP build instructions from [DetectorFreeSfM](https://github.com/zju3dv/DetectorFreeSfM/blob/main/INSTALL.md).

System-level dependencies needed before building (see `colmap_install.sh`):

```bash
apt-get install -y git cmake build-essential \
    libboost-program-options-dev libboost-filesystem-dev \
    libboost-graph-dev libboost-system-dev libboost-test-dev \
    libeigen3-dev libsuitesparse-dev libfreeimage-dev \
    libgoogle-glog-dev libgflags-dev libglew-dev \
    qtbase5-dev libqt5opengl5-dev libcgal-dev libmetis-dev \
    libcgal-qt5-dev libatlas-base-dev
```

---

## Usage

There are two main entry points depending on your use case.

---

### Mode 1: Full Pipeline — Matching + SfM + Refinement

`run_full.py` runs the complete pipeline: feature matching with a selected matcher, COLMAP-based SfM, and multiview refinement.

```bash
python run_full.py \
    --config-name base \
    "neuralsfm.NEUSFM_coarse_matcher=ALIKED+LightGlue" \
    "dataset_name=eth3d_test_dataset" \
    "scene_list=[pipes,courtyard]"
```

See `run_full_eth3d_test.sh` for a full example.

This script uses [Hydra](https://hydra.cc/) for configuration. All arguments below can be passed as `key=value` overrides on the command line.

#### Top-level arguments

| Argument | Default | Description |
|---|---|---|
| `dataset_base_dir` | `SfM_dataset` | Root directory that contains all datasets |
| `dataset_name` | `custom_dataset` | Subdirectory name under `dataset_base_dir` to use |
| `scene_list` | `[scene_example]` | List of scene folder names to process. Pass as `"scene_list=[s1,s2]"` |
| `exclude_scene_list` | `null` | Scene names to skip |
| `n_scene` | `null` | Limit the number of scenes (useful for debugging) |
| `use_prior_intrin` | `False` | Use pre-provided camera intrinsics from `<scene>/intrins/` |
| `visualize` | `False` | Enable visualization outputs |
| `verbose` | `False` | Enable verbose logging |
| `phase` | `reconstruction` | Pipeline phase. Only `reconstruction` is currently supported |

#### `neuralsfm.*` arguments

| Argument | Default | Description |
|---|---|---|
| `NEUSFM_coarse_matcher` | `loftr_official` | Matcher to use. Options: `ALIKED+LightGlue`, `RoMa`, `loftr_official`, etc. |
| `NEUSFM_coarse_match_type` | `coarse_only` | `coarse_only` uses only coarse matches; `coarse_fine` runs an additional fine stage |
| `NEUSFM_enable_post_optimization` | `True` | Run multiview refinement after SfM |
| `triangulation_mode` | `True` | When `True`, fixes camera poses and only refines 3D point positions (triangulation) |
| `NEUSFM_refinement_chunk_size` | `2000` | Number of image pairs processed per refinement chunk |
| `NEUSFM_coarse_match_round` | `null` | Limit the number of matching rounds |
| `NEUSFM_coarse_match_thr` | `0.2` | Confidence threshold for coarse matches |
| `NEUSFM_fine_match_model_path` | `weight/mv_refinement.ckpt` | Path to the multiview refinement model checkpoint |
| `NEUSFM_fine_match_cfg_path` | `hydra_training_configs/experiment/multiview_refinement_matching.yaml` | Config for the refinement model |
| `img_resize` | `1200` | Long-edge resize for input images |
| `img_preload` | `False` | Preload all images into memory before processing |
| `img_pair_strategy` | `exhaustive` | Image pair selection strategy |
| `down_sample_ratio` | `1` | Downsample ratio applied on top of `img_resize` |
| `refine_iter_n_times` | `2` | Number of iterative refinement passes |
| `redo_matching` | `False` | Re-run matching even if cached results exist (also forces `redo_sfm` and `redo_refine`) |
| `redo_sfm` | `True` | Re-run SfM even if a prior result exists (also forces `redo_refine`) |
| `redo_refine` | `True` | Re-run refinement even if a prior result exists |
| `close_eval` | `True` | Skip evaluation metrics after reconstruction |

#### `colmap_cfg.*` arguments

| Argument | Default | Description |
|---|---|---|
| `use_pycolmap` | `False` | Use pycolmap Python bindings instead of the COLMAP CLI |
| `ImageReader_camera_mode` | `auto` | COLMAP camera model mode (`auto`, `single`, `per_folder`, `per_image`) |
| `ImageReader_single_camera` | `False` | Force all images to share a single camera model |
| `no_refine_intrinsics` | `False` | Fix intrinsics during bundle adjustment |
| `min_model_size` | `6` | Minimum number of registered images for a valid model |
| `n_threads` | `16` | Number of threads for COLMAP operations |
| `use_pba` | `False` | Use parallel bundle adjustment (PBA) |
| `geometry_verify_thr` | `10.0` | Reprojection error threshold for geometric verification |
| `reregistration.abs_pose_max_error` | `12` | Max reprojection error for image re-registration |
| `reregistration.abs_pose_min_num_inliers` | `30` | Min inlier count for re-registration |
| `reregistration.abs_pose_min_inlier_ratio` | `0.25` | Min inlier ratio for re-registration |
| `reregistration.filter_max_reproj_error` | `5` | Max reprojection error when filtering re-registered poses |
| `colmap_mapper_cfgs.init_max_error` | `10` | Max error for initial two-view reconstruction |
| `colmap_mapper_cfgs.abs_pose_max_error` | `12` | Max reprojection error for absolute pose estimation |
| `colmap_mapper_cfgs.filter_max_reproj_error` | `10` | Max reprojection error for 3D point filtering |
| `colmap_mapper_cfgs.tri_merge_max_reproj_error` | `10` | Max error for track merging during triangulation |
| `colmap_mapper_cfgs.tri_complete_max_reproj_error` | `10` | Max error for track completion during triangulation |
| `colmap_mapper_cfgs.tri_ignore_two_view_tracks` | `1` | Ignore tracks observed in only two views |

#### Ray (multi-GPU / distributed) arguments

| Argument | Default | Description |
|---|---|---|
| `ray.enable` | `False` | Enable global Ray parallelism across scenes |
| `ray.n_workers` | `4` | Number of Ray workers |
| `ray.n_gpus_per_worker` | `1` | GPUs per worker |
| `ray.n_cpus_per_worker` | `4` | CPUs per worker |
| `sub_use_ray` | `False` | Enable Ray within a single scene (local parallelism) |
| `sub_ray_n_worker` | `1` | Workers for local Ray |

---

### Mode 2: Refinement Only

`run_refinement.py` takes an existing COLMAP reconstruction and runs only the multiview refinement step on top of it.

```bash
python run_refinement.py \
    --img_folder <path/to/images> \
    --colmap_coarse_dir <path/to/colmap/model/0> \
    --refined_colmap_dir <path/to/output/refined> \
    --config hydra_configs/base.yaml
```

See `run_refinement_eth3d_test.sh` for a full example.

#### Arguments

| Argument | Required | Default | Description |
|---|---|---|---|
| `--img_folder` | No | `./SfM_dataset/eth3d_dataset/door/images` | Path to the folder containing input images |
| `--colmap_coarse_dir` | No | *(example path)* | Path to the coarse COLMAP model directory (e.g., the `0/` subfolder from a COLMAP mapper output) |
| `--refined_colmap_dir` | No | *(example path)* | Output directory where the refined COLMAP model will be saved |
| `--config` | No | `hydra_configs/base.yaml` | Path to a Hydra YAML config file. `neuralsfm` and `colmap_cfg` sections are read from this file |
| `--chunk_size` | No | *(from yaml)* | Override `neuralsfm.NEUSFM_refinement_chunk_size` from the config |
| `--triangulation_mode` | No | *(from yaml)* | If set, fixes camera poses and refines 3D points only (triangulation mode) |

---

## Dataset Structure

Each scene directory under `dataset_base_dir/dataset_name/` should follow this layout:

```
SfM_dataset/
└── <dataset_name>/
    └── <scene_name>/
        ├── images/          # Input images
        ├── poses/           # (Optional) Ground-truth or prior camera poses
        └── intrins/         # (Optional) Prior camera intrinsics (used when use_prior_intrin=True)
```
