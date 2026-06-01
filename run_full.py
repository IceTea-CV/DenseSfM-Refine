from typing import ChainMap
import hydra
import os
import os.path as osp
import multiprocessing
import math
import torch
import ray
from loguru import logger
from tqdm import tqdm
from omegaconf import DictConfig, OmegaConf

from src import DenseSfM
from src.utils.ray_utils import ProgressBar, chunks_balance


def cfg_constrain(args):
    if args.neuralsfm.redo_matching:
        args.neuralsfm.redo_sfm, args.neuralsfm.redo_refine = True, True
    elif args.neuralsfm.redo_sfm:
        args.neuralsfm.redo_refine = True

    if args.use_prior_intrin:
        if args.colmap_cfg.no_refine_intrinsics is not True:
            logger.warning(
                "Prior pose is provided, however no_refine_intrinsics is False and COLMAP will also optimize intrinsics"
            )
    assert not (args.ray.enable and args.sub_use_ray), \
        "Currently only support either global ray or local ray. Using both simultaneously will lead to erroneous GPU assignment."
    return args


def eval_core(scene_paths, cfg, worker_id=0, pba=None):
    logger.info(f"Worker: {worker_id} will process: {scene_paths}, total: {len(scene_paths)} scenes")

    ray_cfg = None
    if cfg.sub_use_ray:
        n_gpus = torch.cuda.device_count() if not cfg.ray.enable else cfg.ray.n_gpus_per_worker
        n_cpus = multiprocessing.cpu_count() if not cfg.ray.enable else cfg.ray.n_cpus_per_worker
        ray_cfg = {
            "slurm": False,
            "n_workers": cfg.sub_ray_n_worker,
            "n_cpus_per_worker": max(1, n_cpus / cfg.sub_ray_n_worker),
            "n_gpus_per_worker": n_gpus / cfg.sub_ray_n_worker,
            "local_mode": False,
        }
        logger.info(f"Sub ray use {max(1, n_cpus / cfg.sub_ray_n_worker)} CPUs, {n_gpus / cfg.sub_ray_n_worker} GPUs")

    scene_paths.sort()
    scene_paths = tqdm(scene_paths) if pba is None else scene_paths

    for scene_path in scene_paths:
        if 'phase' not in cfg or cfg.phase == 'reconstruction':
            DenseSfM(
                cfg.neuralsfm,
                method=cfg.method,
                work_dir=scene_path,
                gt_pose_dir=osp.join(scene_path, "poses"),
                prior_intrin_dir=osp.join(scene_path, "intrins")
                if cfg.use_prior_intrin or cfg.neuralsfm.triangulation_mode
                else None,
                prior_pose_dir=osp.join(scene_path, "poses") if cfg.neuralsfm.triangulation_mode else None,
                colmap_configs=cfg.colmap_cfg,
                use_ray=cfg.sub_use_ray,
                ray_cfg=ray_cfg,
                visualize=cfg.visualize,
                verbose=cfg.verbose,
            )
        else:
            raise NotImplementedError
        logger.info(f"Finish Processing {scene_path}.")
        if pba is not None:
            pba.update.remote(1)
    logger.info(f"Worker {worker_id} finish!")


@ray.remote(num_cpus=1, num_gpus=1, max_calls=1)
def eval_core_ray_wrapper(*args, **kwargs):
    try:
        return eval_core(*args, **kwargs)
    except Exception as e:
        logger.error(f"Error captured:{e}")


def run_densesfm(cfg):
    OmegaConf.resolve(cfg)
    os.chdir(hydra.utils.get_original_cwd())
    cfg = cfg_constrain(cfg)

    dataset_dir = osp.join(cfg.dataset_base_dir, cfg.dataset_name)
    scene_paths = [osp.join(dataset_dir, scene_name) for scene_name in os.listdir(dataset_dir)]

    if "scene_list" in cfg and cfg.scene_list is not None:
        scene_paths = [p for p in scene_paths if osp.basename(p) in cfg.scene_list]

    if "exclude_scene_list" in cfg and cfg.exclude_scene_list is not None:
        scene_paths = [p for p in scene_paths if osp.basename(p) not in cfg.exclude_scene_list]

    scene_paths = scene_paths[: cfg.n_scene]

    eval_core(scene_paths, cfg)


@hydra.main(config_path="hydra_configs/", config_name="base.yaml")
def main(cfg: DictConfig):
    globals()[cfg.type](cfg)


if __name__ == "__main__":
    main()
