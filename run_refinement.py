import os
import argparse

import yaml

from src.post_optimization.post_optimization import post_optimization


def get_all_file_paths(root_dir):
    file_paths = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            full_path = os.path.abspath(os.path.join(dirpath, filename))
            file_paths.append(full_path)
    return file_paths


def load_configs_from_yaml(yaml_path):
    with open(yaml_path, "r") as f:
        y = yaml.safe_load(f)

    neu = y.get("neuralsfm", {})
    col = y.get("colmap_cfg", {})

    neu_cfg = {
        "refine_iter_n_times": neu.get("refine_iter_n_times", 1),
        "NEUSFM_refinement_chunk_size": neu.get("NEUSFM_refinement_chunk_size", 500),
        "img_resize": neu.get("img_resize", 1200),
        "img_preload": neu.get("img_preload", False),
        "triangulation_mode": neu.get("triangulation_mode", False),
        "NEUSFM_fine_match_model_path": neu.get("NEUSFM_fine_match_model_path", "weight/mv_refinement.ckpt"),
        "NEUSFM_fine_match_cfg_path": neu.get("NEUSFM_fine_match_cfg_path", "hydra_training_configs/experiment/multiview_refinement_matching.yaml"),
    }

    col_cfg = {
        "ImageReader_camera_mode": col.get("ImageReader_camera_mode", "auto"),
        "ImageReader_single_camera": col.get("ImageReader_single_camera", False),
        "min_model_size": col.get("min_model_size", 2),
        "no_refine_intrinsics": col.get("no_refine_intrinsics", False),
        "n_threads": col.get("n_threads", 16),
        "use_pba": col.get("use_pba", False),
        "geometry_verify_thr": col.get("geometry_verify_thr", 15.0),
        "reregistration": col.get("reregistration", {
            "abs_pose_max_error": 12,
            "abs_pose_min_num_inliers": 30,
            "abs_pose_min_inlier_ratio": 0.25,
            "filter_max_reproj_error": 10,
        }),
        "colmap_mapper_cfgs": col.get("colmap_mapper_cfgs", {
            "init_max_error": 10,
            "abs_pose_max_error": 12,
            "filter_max_reproj_error": 10,
            "tri_merge_max_reproj_error": 10,
            "tri_complete_max_reproj_error": 10,
            "tri_ignore_two_view_tracks": 1,
        }),
    }

    return neu_cfg, col_cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_folder", type=str, required=False,
                        default="./SfM_dataset/eth3d_dataset/door/images")
    parser.add_argument("--colmap_coarse_dir", type=str, required=False,
                        default="./SfM_dataset/eth3d_dataset/door/DenseSfM_ALIKED+LightGlue_scratch_no_intrin/colmap_coarse/0")
    parser.add_argument("--refined_colmap_dir", type=str, required=False,
                        default="./SfM_dataset/eth3d_dataset/door/DenseSfM_ALIKED+LightGlue_scratch_no_intrin/colmap_refined")
    parser.add_argument("--config", type=str, default="hydra_configs/base.yaml",
                        help="Path to a hydra yaml config (default: hydra_configs/base.yaml)")
    parser.add_argument("--chunk_size", type=int, default=None,
                        help="Override refinement chunk size from yaml")
    parser.add_argument("--triangulation_mode", action="store_true", default=None,
                        help="Override triangulation mode (refine 3D points only)")

    args = parser.parse_args()

    print(f"Loading configs from: {args.config}")
    neu_cfg, col_cfg = load_configs_from_yaml(args.config)

    if args.chunk_size is not None:
        neu_cfg["NEUSFM_refinement_chunk_size"] = args.chunk_size
    if args.triangulation_mode is not None:
        neu_cfg["triangulation_mode"] = args.triangulation_mode

    img_list = get_all_file_paths(args.img_folder)

    post_optimization(
        img_list,
        None,
        match_out_pth=None,
        chunk_size=neu_cfg["NEUSFM_refinement_chunk_size"],
        matcher_model_path=neu_cfg["NEUSFM_fine_match_model_path"],
        matcher_cfg_path=neu_cfg["NEUSFM_fine_match_cfg_path"],
        img_resize=neu_cfg["img_resize"],
        img_preload=False,
        colmap_coarse_dir=args.colmap_coarse_dir,
        refined_model_save_dir=args.refined_colmap_dir,
        only_basename_in_colmap=True,
        fine_match_use_ray=False,
        ray_cfg=None,
        colmap_configs=col_cfg,
        refine_iter_n_times=neu_cfg["refine_iter_n_times"],
        refine_3D_pts_only=neu_cfg["triangulation_mode"],
    )
