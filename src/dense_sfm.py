import os
import os.path as osp
from loguru import logger
import natsort

from src.construct_pairs import construct_img_pairs
from src.utils.vis_utils import save_colmap_ws_to_vis3d
from src.utils.colmap.eval_helper import get_best_colmap_index


def DenseSfM(
    args,
    method,
    work_dir,
    gt_pose_dir=None,
    prior_intrin_dir=None,
    prior_pose_dir=None,
    prior_colmap_dir=None,
    colmap_configs=None,
    use_ray=False,
    ray_cfg=None,
    verbose=True,
    visualize=True,
):
    img_resize = args.img_resize
    img_preload = args.img_preload
    n_images = args.n_images
    image_pth = osp.join(work_dir, "images")
    assert osp.exists(image_pth), f"{image_pth} does not exist!"
    img_names = natsort.natsorted(os.listdir(image_pth))
    img_list = [
        osp.join(image_pth, img_name)
        for img_name in img_names
        if "._" not in img_name and ".DS_Store" not in img_name
    ]

    if n_images is not None:
        img_list = img_list[:n_images]

    if args.down_sample_ratio is not None:
        assert args.down_sample_ratio > 0
        img_list = [p for i, p in enumerate(img_list) if i % args.down_sample_ratio == 0]
        logger.info(f"After downsampling: {len(img_list)} images")

    if verbose:
        logger.info(f"Total {len(img_list)} images")

    img_pairs = construct_img_pairs(
        img_list, args, strategy=args.img_pair_strategy,
        pair_path=osp.join(work_dir, 'pairs.txt'), verbose=verbose
    )

    if method == "DenseSfM":
        from .coarse_match.coarse_match import detector_free_coarse_matching
        from .sfm_runner import coarse_SfM_runner

        triangulation_mode = args.triangulation_mode
        enable_post_optimization = args.NEUSFM_enable_post_optimization
        coarse_match_type = args.NEUSFM_coarse_match_type
        coarse_matcher = args.NEUSFM_coarse_matcher
        coarse_match_thr = args.NEUSFM_coarse_match_thr
        coarse_match_round_ratio = args.NEUSFM_coarse_match_round
        suffix = args.suffix if 'suffix' in args else ''

        method_name = f"{method}_{coarse_matcher}_{'pri_pose' if triangulation_mode else 'scratch'}"
        if prior_intrin_dir is None:
            method_name += '_no_intrin'
        if suffix:
            method_name += f'_{suffix}'

        feature_out = osp.join(work_dir, method_name, "keypoints.h5")
        match_out = osp.join(work_dir, method_name, "matches.h5")
        colmap_coarse_dir = osp.join(work_dir, method_name, "colmap_coarse")
        colmap_refined_dir = osp.join(work_dir, method_name, "colmap_refined")
        vis_dir = osp.join(work_dir, "vis3d", method_name)

        if osp.exists(osp.join(work_dir, method_name)) and args.redo_all:
            os.system(f"rm -rf {osp.join(work_dir, method_name)}")
        os.makedirs(osp.join(work_dir, method_name), exist_ok=True)

        if not osp.exists(match_out) or args.redo_matching:
            logger.info("Matching begin...")
            detector_free_coarse_matching(
                img_list,
                img_pairs,
                feature_out=feature_out,
                match_out=match_out,
                img_resize=img_resize,
                img_preload=img_preload,
                matcher=coarse_matcher,
                match_type=coarse_match_type,
                match_round_ratio=coarse_match_round_ratio,
                match_thr=coarse_match_thr,
                use_ray=use_ray,
                ray_cfg=ray_cfg,
                verbose=verbose,
            )

        if not osp.exists(colmap_coarse_dir) or args.redo_sfm:
            logger.info("Coarse mapping begin...")
            if len(img_list) <= 3:
                colmap_configs["colmap_mapper_cfgs"]["tri_ignore_two_view_tracks"] = 0

            coarse_SfM_runner(
                img_list,
                img_pairs,
                osp.join(work_dir, method_name),
                feature_out=feature_out,
                match_out=match_out,
                colmap_coarse_dir=colmap_coarse_dir,
                colmap_configs=colmap_configs,
                triangulation_mode=triangulation_mode,
                prior_intrin_path=prior_intrin_dir,
                prior_pose_path=prior_pose_dir if triangulation_mode else None,
                prior_model_path=prior_colmap_dir if triangulation_mode else None,
                verbose=verbose,
            )

        best_model_id = '0' if triangulation_mode else get_best_colmap_index(colmap_coarse_dir)
        if visualize:
            save_colmap_ws_to_vis3d(osp.join(colmap_coarse_dir, best_model_id), vis_dir, name_prefix="coarse")

        if enable_post_optimization:
            from .post_optimization.post_optimization import post_optimization

            if not osp.exists(osp.join(colmap_refined_dir, "images.bin")) or args.redo_refine:
                post_optimization(
                    img_list,
                    img_pairs,
                    match_out_pth=match_out,
                    chunk_size=args.NEUSFM_refinement_chunk_size,
                    matcher_model_path=args.NEUSFM_fine_match_model_path,
                    matcher_cfg_path=args.NEUSFM_fine_match_cfg_path,
                    img_resize=img_resize,
                    img_preload=img_preload,
                    colmap_coarse_dir=osp.join(colmap_coarse_dir, best_model_id),
                    refined_model_save_dir=colmap_refined_dir,
                    only_basename_in_colmap=True,
                    fine_match_use_ray=use_ray,
                    ray_cfg=ray_cfg,
                    colmap_configs=colmap_configs,
                    refine_iter_n_times=args.refine_iter_n_times,
                    refine_3D_pts_only=triangulation_mode,
                    verbose=verbose,
                    use_pycolmap=colmap_configs['use_pycolmap'],
                )

            if visualize:
                save_colmap_ws_to_vis3d(colmap_refined_dir, vis_dir, name_prefix="after_refine")
    else:
        raise NotImplementedError
