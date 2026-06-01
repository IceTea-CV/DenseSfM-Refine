import os
import os.path as osp
from pathlib import Path
from shutil import rmtree

from loguru import logger
from tqdm import tqdm

from src.sfm_runner import sfm_model_geometry_refiner
from ..dataset.coarse_sfm_refinement_dataset import CoarseColmapDataset
from .matcher_model import multiview_matcher
from .utils.write_fixed_images import fix_farest_images, fix_all_images


_default_cfgs = {
    "coarse_colmap_data": {
        "img_resize": 1200,
        "df": None,
        "feature_track_assignment_strategy": "midium_scale",
        "img_preload": False,
    },
    "multiview_matcher_data": {
        "max_track_length": 16,
        "chunk": 6000,
    },
    "fine_matcher": {
        "model": {
            "cfg_path": [''],
            "weight_path": [''],
            "seed": 666,
        },
        "visualize": False,
        "extract_feature_method": "fine_match_backbone",
        "ray": {
            "slurm": False,
            "n_workers": 1,
            "n_cpus_per_worker": 1,
            "n_gpus_per_worker": 1,
            "local_mode": False,
        },
    },
    "refine_iter_n_times": 2,
    "model_refiner_no_filter_pts": False,
    "first_iter_resize_img_to_half": False,
    "enable_update_reproj_kpts_to_model": False,
    "enable_adaptive_downscale_window": True,
    "incremental_refiner_filter_thresholds": [4, 3, 2],
    # NOTE: pba does not allow shared intrinsics or fixed extrinsics, and only allows simple_radial camera model
    "incremental_refiner_use_pba": False,
    "enable_multiple_models": False,
}


def post_optimization(
    image_lists,
    covis_pairs_pth,
    colmap_coarse_dir,
    refined_model_save_dir,
    match_out_pth,
    multiview_matcher_pth=None,
    chunk_size=6000,
    matcher_model_path=None,
    matcher_cfg_path=None,
    matcher_cfg_dict=None,
    img_resize=None,
    img_preload=False,
    fine_match_use_ray=False,
    ray_cfg=None,
    colmap_configs=None,
    only_basename_in_colmap=False,
    visualize_dir=None,
    vis3d_pth=None,
    refine_iter_n_times=2,
    incremental_refiner_filter_thresholds=None,
    refine_3D_pts_only=False,
    verbose=False,
    database_path=None,
    use_pycolmap=False,
):
    """
    Iterative refinement:
        1. Reproject current 3D model to update keypoints
        2. Refine keypoints via multiview matcher
        3. BA (optimize 3D points and poses)
        4. Adjust scene structure (merge/complete/filter feature tracks)
        5. Re-registration (first iteration only)
    """
    if incremental_refiner_filter_thresholds is None:
        incremental_refiner_filter_thresholds = [4, 3, 2]

    cfgs = dict(_default_cfgs)
    cfgs['refine_iter_n_times'] = refine_iter_n_times
    cfgs['incremental_refiner_filter_thresholds'] = incremental_refiner_filter_thresholds

    if matcher_cfg_path is not None:
        cfgs['fine_matcher']['model']['cfg_path'] = matcher_cfg_path
    if matcher_cfg_dict is not None:
        cfgs['fine_matcher']['model']['cfg_dict'] = matcher_cfg_dict
    if matcher_model_path is not None:
        cfgs['fine_matcher']['model']['weight_path'] = matcher_model_path

    cfgs['coarse_colmap_data']['img_preload'] = img_preload
    cfgs['incremental_refiner_use_pba'] = colmap_configs["use_pba"]
    cfgs['multiview_matcher_data']['chunk'] = chunk_size

    # Copy images to a temp directory for later color extraction
    temp_image_path = osp.join(osp.dirname(refined_model_save_dir), 'temp_images')
    if osp.exists(temp_image_path):
        os.system(f"rm -rf {temp_image_path}")
    os.makedirs(temp_image_path)
    for img_path in image_lists:
        os.system(f"cp -r {img_path} {osp.join(temp_image_path, osp.basename(img_path))}")

    # Clear previous intermediate results
    parent_dir = osp.dirname(refined_model_save_dir)
    refined_base = osp.basename(refined_model_save_dir)
    stale_dirs = [
        d for d in os.listdir(parent_dir)
        if 'model_refined' in d or d == refined_base
    ]
    for d in stale_dirs:
        rmtree(osp.join(parent_dir, d))

    iter_range = tqdm(range(refine_iter_n_times)) if verbose else range(refine_iter_n_times)
    last_model_dir = None

    for i in iter_range:
        cfgs["coarse_colmap_data"]['img_resize'] = (
            img_resize // 2 if cfgs['first_iter_resize_img_to_half'] and i == 0 else img_resize
        )

        colmap_image_dataset = CoarseColmapDataset(
            cfgs["coarse_colmap_data"],
            image_lists,
            None,
            colmap_coarse_dir if i == 0 else last_model_dir,
            refined_model_save_dir,
            only_basename_in_colmap=only_basename_in_colmap,
            vis_path=vis3d_pth,
            verbose=verbose,
        )

        if cfgs['enable_update_reproj_kpts_to_model'] and i != 0:
            colmap_image_dataset.update_kpts_by_current_model_projection(fix_ref_node=True)

        state = colmap_image_dataset.state
        if not state:
            logger.error("Build colmap coarse dataset failed: point3D, images, or cameras is empty!")
            return state

        rewindow_size_factor = i * 2
        fine_match_results = multiview_matcher(
            cfgs["fine_matcher"],
            cfgs["multiview_matcher_data"],
            colmap_image_dataset,
            rewindow_size_factor=rewindow_size_factor if cfgs["enable_adaptive_downscale_window"] else None,
            model_idx=(0 if i == 0 else 1) if cfgs['enable_multiple_models'] else None,
            visualize_dir=visualize_dir,
            use_ray=fine_match_use_ray,
            ray_cfg=ray_cfg,
            verbose=verbose,
        )

        current_model_dir = (
            refined_model_save_dir if i == refine_iter_n_times - 1
            else osp.join(parent_dir, f'model_refined_{i}')
        )
        last_model_dir = current_model_dir

        colmap_refined_kpts_dir = osp.join(parent_dir, 'temp_refined_kpts')
        Path(colmap_refined_kpts_dir).mkdir(parents=True, exist_ok=True)
        colmap_image_dataset.update_refined_kpts_to_colmap_multiview(fine_match_results)

        if i == 0:
            db_src = database_path if database_path is not None else osp.join(osp.dirname(colmap_coarse_dir), 'database.db')
            db_dst = osp.join(colmap_refined_kpts_dir, 'database.db')
            if osp.exists(db_dst):
                os.remove(db_dst)
            os.system(f"cp {db_src} {db_dst}")

            fixed_images_path = osp.join(colmap_refined_kpts_dir, 'fixed_images.txt')
            if refine_3D_pts_only:
                fix_all_images(reconstructed_model_dir=colmap_coarse_dir, output_path=fixed_images_path)
            else:
                fix_farest_images(reconstructed_model_dir=colmap_coarse_dir, output_path=fixed_images_path)

        colmap_image_dataset.save_colmap_model(osp.join(colmap_refined_kpts_dir, 'model'))

        thresholds = cfgs['incremental_refiner_filter_thresholds']
        filter_threshold = thresholds[i] if i < len(thresholds) - 1 else thresholds[-1]

        success = sfm_model_geometry_refiner.main(
            colmap_refined_kpts_dir,
            current_model_dir,
            no_filter_pts=cfgs["model_refiner_no_filter_pts"],
            colmap_configs=colmap_configs,
            image_path=temp_image_path,
            verbose=verbose,
            refine_3D_pts_only=refine_3D_pts_only,
            filter_threshold=filter_threshold,
            use_pba=cfgs["incremental_refiner_use_pba"],
            use_pycolmap=use_pycolmap,
        )

        model_dir = osp.join(colmap_refined_kpts_dir, 'model')
        if not success:
            os.system(f"cp {model_dir}/* {current_model_dir}")

        os.system(f"rm -rf {model_dir}")
        os.makedirs(model_dir, exist_ok=True)
        os.system(f"cp {current_model_dir}/* {model_dir}")


    os.system(f"rm -rf {colmap_refined_kpts_dir}")
    os.system(f"rm -rf {temp_image_path}")

    return state
