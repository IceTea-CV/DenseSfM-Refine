import ray
import os
from loguru import logger

from torch.utils.data import DataLoader
# import pytorch_lightning as pl
import torch
import numpy as np
from tqdm import tqdm

from src.utils.misc import lower_config
from src.utils.torch_utils import update_state_dict, STATE_DICT_MAPPER
import cv2
import sys


from .utils.merge_kpts import agg_groupby_2d, refine_matches_bidirectional
from .utils.detector_wrapper import DetectorWrapper
from ..dataset.coarse_matching_dataset import CoarseMatchingDataset


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def names_to_pair(name0, name1):
    return '_'.join((name0.replace('/', '-'), name1.replace('/', '-')))

def draw_matches(img1, img2, kp1_coords, kp2_coords, output_path='matches.jpg'):
    if len(img1.shape) == 2:
        img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    if len(img2.shape) == 2:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)

    kp1 = [cv2.KeyPoint(x=int(pt[0]), y=int(pt[1]), size=1) for pt in kp1_coords]
    kp2 = [cv2.KeyPoint(x=int(pt[0]), y=int(pt[1]), size=1) for pt in kp2_coords]

    matches = [cv2.DMatch(_queryIdx=i, _trainIdx=i, _distance=0) for i in range(len(kp1))]

    matched_img = cv2.drawMatches(img1, kp1, img2, kp2, matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    cv2.imwrite(output_path, matched_img)
    print(f"Matching visualization saved to: {output_path}")


def kpts_match(matches, certainty, thres=1e-3):    
    certainty = certainty.clone()
    certainty[certainty <= thres] = 0
    
    certainty = certainty.reshape(-1)
    matches = matches.clone().reshape(-1,4)
    
    matches = matches[certainty > 1e-3]

    return matches        

def simple_nms(scores, nms_radius: int):
    """ Fast Non-maximum suppression to remove nearby points """
    assert(nms_radius >= 0)

    def max_pool(x):
        return torch.nn.functional.max_pool2d(
            x, kernel_size=nms_radius*2+1, stride=1, padding=nms_radius)

    scores = scores[None,None,:]
    zeros = torch.zeros_like(scores)
    
    max_mask = scores == max_pool(scores)
    
    for _ in range(2):
        supp_mask = max_pool(max_mask.float()) > 0
        supp_scores = torch.where(supp_mask, zeros, scores)
        new_max_mask = supp_scores == max_pool(supp_scores)
        max_mask = max_mask | (new_max_mask & (~supp_mask))
        
    return torch.where(max_mask, scores, zeros)


def bidirect_verify(kpts1, kpts2, H=None, W=None, certainty=None, flow=None, error_margin=3):
    kpts1_norm = torch.zeros_like(kpts1).float()
    kpts1_norm[:,0] = (kpts1[:,0] / (W-1)) * 2. - 1.
    kpts1_norm[:,1] = (kpts1[:,1] / (H-1)) * 2. - 1.
    kpts1_norm = kpts1_norm.unsqueeze(0).unsqueeze(0).float()

    flow_kpts2 = torch.nn.functional.grid_sample(flow.permute(2,0,1).unsqueeze(0), kpts1_norm, align_corners=False).squeeze().t()

    if len(flow_kpts2.shape) < 2:
        flow_kpts2 = flow_kpts2.reshape([1,2])

    flow_kpts2[:,0] = ((flow_kpts2[:,0]) + 1.) * (W-1)/2.
    flow_kpts2[:,1] = ((flow_kpts2[:,1]) + 1.) * (H-1)/2.

    flow_mask = (flow_kpts2 - kpts2).norm(dim=-1)
    flow_mask = flow_mask <= error_margin
    flow_mask = flow_mask.cpu()

    if certainty is not None:
        certainty_mask = torch.nn.functional.grid_sample(certainty.reshape([1,1,H,W]), kpts1_norm, align_corners=False)
        certainty_mask = (certainty_mask >= 0.5).squeeze()
        flow_mask = torch.logical_and(flow_mask, certainty_mask.cpu())
    return flow_mask.cpu()


def build_model(args):
    np.random.seed(seed);
    logger.info(f"Use {args['matcher']} as coarse matcher")
    model_type = args['type']
    match_thr = args['match_thr']
    if args['matcher'] == "loftr_official":
        from third_party.LoFTR.src.loftr.loftr import LoFTR
        from third_party.LoFTR.src.config.default import get_cfg_defaults as get_cfg_defaults_loftr

        matcher_args = args['loftr_official']
        cfg = get_cfg_defaults_loftr()
        cfg.merge_from_file(matcher_args[f'cfg_path_{model_type}'])
        match_cfg = lower_config(cfg)
        match_cfg['loftr']['match_coarse']['thr'] = match_thr
        match_cfg['loftr']['coarse']['temp_bug_fix'] = False
        matcher = LoFTR(config=match_cfg['loftr'])
        # load checkpoints
        state_dict = torch.load(matcher_args['weight_path'], map_location="cpu")["state_dict"]
        matcher.load_state_dict(state_dict, strict=True)

        detector = DetectorWrapper()
        detector.eval()
        matcher.eval()

    else:
        raise NotImplementedError

    return detector, matcher

def extract_preds(data):
    """extract predictions assuming bs==1"""
    m_bids = data["m_bids"].cpu().numpy()
    assert (np.unique(m_bids) == 0).all()
    mkpts0 = data["mkpts0_f"].cpu().numpy()
    mkpts1 = data["mkpts1_f"].cpu().numpy()
    mconfs = data["mconf"].cpu().numpy()

    return mkpts0, mkpts1, mconfs

@torch.no_grad()
def extract_matches(data, detector=None, matcher=None):
    detector(data)
    matcher(data)

    mkpts0, mkpts1, mconfs = extract_preds(data)
    return (mkpts0, mkpts1, mconfs)


@torch.no_grad()
def match_worker(subset_ids, image_lists, covis_pairs_out, cfgs, pba=None, verbose=True):
    """extract matches from part of the possible image pair permutations"""
    args = cfgs['matcher']
    dataset = CoarseMatchingDataset(cfgs["data"], image_lists, covis_pairs_out, subset_ids)
    dataloader = DataLoader(dataset, num_workers=4, pin_memory=True)

    tqdm_disable = True
    if not verbose:
        assert pba is None
    else:
        if pba is None:
            tqdm_disable = False

    if  args['model']['matcher'] == "RoMa" :
        verify_dense = True
        upsample_res_H = 800
        upsample_res_W = 1200
        
        sys.path.append("./third_party/RoMa")
        from romatch import roma_outdoor, roma_indoor
        dense_matcher = roma_indoor(device=device, coarse_res=672, upsample_res=(upsample_res_H, upsample_res_W))

        matches = {}
        for data in tqdm(dataloader):
            f_name0, f_name1 = data['pair_key'][0][0], data['pair_key'][1][0]
            data_c = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in data.items()}

            im1_path = data_c['pair_key'][0][0]
            im2_path = data_c['pair_key'][1][0]

            im1_H, im1_W = cv2.imread(im1_path).shape[:2]
            im2_H, im2_W = cv2.imread(im2_path).shape[:2]
                        
            # Match
            bi_warp, bi_certainty = dense_matcher.match(im1_path, im2_path, device=device)
            warp1 = bi_warp[:,:upsample_res_W,:] # on img1 => img2
            certainty1 = bi_certainty[:,:upsample_res_W] # on img1 => img2
            certainty1 = certainty1.squeeze()                                        
            nms_certainty1 = simple_nms(certainty1, nms_radius=2)
            
            dense_matches = kpts_match(warp1, certainty1, thres=0.2)
            mkpts0, mkpts1 = dense_matcher.to_pixel_coordinates(dense_matches, upsample_res_H, upsample_res_W, upsample_res_H, upsample_res_W)
            
            warp2, certainty2 = None, None
            if verify_dense:
                warp2, certainty2 =bi_warp[:,upsample_res_W:,:], bi_certainty[:,upsample_res_W:]
                flow2 = warp2[:,:,:2] #, dim=-1)
                verified_mask = bidirect_verify(mkpts1, mkpts0, H=upsample_res_H, W=upsample_res_W, certainty=certainty2, flow=flow2, error_margin=3)
                mkpts0 = mkpts0[verified_mask]
                mkpts1 = mkpts1[verified_mask]

            quantize_ratio = 4
            est_F = None
            if True:
                est_F, _ = cv2.findFundamentalMat(mkpts0.cpu().numpy(), mkpts1.cpu().numpy(), cv2.FM_RANSAC, ransacReprojThreshold=1.0, confidence=0.99) 
                mkpts0[:,0] = ((mkpts0[:,0] / quantize_ratio).round() * quantize_ratio) # * im1_W / upsample_res_W
                mkpts0[:,1] = ((mkpts0[:,1] / quantize_ratio).round() * quantize_ratio) # * im1_H / upsample_res_H
                
                mkpts1[:,0] = ((mkpts1[:,0] / quantize_ratio).round() * quantize_ratio) # * im2_W / upsample_res_W
                mkpts1[:,1] = ((mkpts1[:,1] / quantize_ratio).round() * quantize_ratio) # * im2_H / upsample_res_H
                
            else:
                mkpts0[:,0] = (mkpts0[:,0]) * im1_W / upsample_res_W
                mkpts0[:,1] = (mkpts0[:,1]) * im1_H / upsample_res_H
                
                mkpts1[:,0] = (mkpts1[:,0]) * im2_W / upsample_res_W
                mkpts1[:,1] = (mkpts1[:,1]) * im2_H / upsample_res_H

            mkpts0 = mkpts0.cpu().numpy()
            mkpts1 = mkpts1.cpu().numpy()
            if True:
                # est_F, _ = cv2.findFundamentalMat(kpts_a, kpts_b, cv2.FM_RANSAC, ransacReprojThreshold=1.0, confidence=0.99) 
                mkpts0_filtered, mkpts1_filtered = refine_matches_bidirectional(mkpts0, mkpts1, est_F=est_F)

                
                mkpts0_filtered[:,0] *= im1_W / upsample_res_W
                mkpts0_filtered[:,1] *= im1_H / upsample_res_H

                mkpts1_filtered[:,0] *= im2_W / upsample_res_W
                mkpts1_filtered[:,1] *= im2_H / upsample_res_H

                mconfs = np.ones(mkpts1_filtered.shape[0])

                # Extract matches (kpts-pairs & scores)
                matches[args['pair_name_split'].join([f_name0, f_name1])] = np.concatenate(
                    [mkpts0_filtered, mkpts1_filtered, mconfs[:, None]], -1
                )  # (N, 5)
            else:
                mkpts0[:,0] *= im1_W / upsample_res_W
                mkpts0[:,1] *= im1_H / upsample_res_H

                mkpts1[:,0] *= im2_W / upsample_res_W
                mkpts1[:,1] *= im2_H / upsample_res_H
                mconfs = np.ones(mkpts1.shape[0])

                matches[args['pair_name_split'].join([f_name0, f_name1])] = np.concatenate(
                    [mkpts0, mkpts1, mconfs[:, None]], -1
                )  # (N, 5)


            if pba is not None:
                pba.update.remote(1)

    elif args['model']['matcher'] == "ALIKED+LightGlue":
        from third_party.LightGlue.lightglue import ALIKED, LightGlue
        from third_party.LightGlue.lightglue.utils import load_image as lg_load_image, rbd

        extractor = ALIKED(max_num_keypoints=4096).eval().to(device)  # load the extractor
        matcher = LightGlue(features="aliked").eval().to(device)
        matches={}
        
        for data in tqdm(dataloader):
            f_name0, f_name1 = data['pair_key'][0][0], data['pair_key'][1][0]
            data_c = {
                k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in data.items()
            }
            im1_path = data_c['pair_key'][0][0]
            im2_path = data_c['pair_key'][1][0]

            image0 = lg_load_image(im1_path)
            image1 = lg_load_image(im2_path)

            feats0 = extractor.extract(image0.to(device))
            feats1 = extractor.extract(image1.to(device))
            matches01 = matcher({"image0": feats0, "image1": feats1})
            feats0, feats1, matches01 = [
                rbd(x) for x in [feats0, feats1, matches01]
            ]  # remove batch dimension

            kpts0, kpts1, matches_idx = feats0["keypoints"], feats1["keypoints"], matches01["matches"]
            mkpts0, mkpts1 = kpts0[matches_idx[..., 0]], kpts1[matches_idx[..., 1]]

            mkpts0 = mkpts0.cpu().numpy()
            mkpts1 = mkpts1.cpu().numpy()

            mconfs = np.ones(mkpts1.shape[0])
            # Extract matches (kpts-pairs & scores)
            matches[args['pair_name_split'].join([f_name0, f_name1])] = np.concatenate([mkpts0, mkpts1, mconfs[:, None]], -1 )  # (N, 5)

            if pba is not None:
                pba.update.remote(1)
        

    # LoFTR
    else:
        detector, matcher = build_model(args['model'])
        detector.cuda()
        matcher.cuda()
        matches = {}
        # Build dataset:

        # match all permutations
        for data in tqdm(dataloader):
            f_name0, f_name1 = data['pair_key'][0][0], data['pair_key'][1][0]
            data_c = {
                k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in data.items()
            }
            mkpts0, mkpts1, mconfs = extract_matches(
                data_c,
                detector=detector,
                matcher=matcher,
            )

            # mkpts0 = (mkpts0/8).round()*8
            # mkpts1 = (mkpts1/8).round()*8

            # Round mkpts to grid-level to construct feature tracks for the later SfM
            if args['model']['type'] is not 'coarse_only' and args['round_matches_ratio'] is not None:
                mkpts0 = np.round((mkpts0 / data['scale0'][:, [1, 0]]) / args['round_matches_ratio']) * args['round_matches_ratio'] * data['scale0'][:, [1, 0]]
                mkpts1 = np.round((mkpts1 / data['scale1'][:, [1, 0]]) / args['round_matches_ratio']) * args['round_matches_ratio'] * data['scale1'][:, [1, 0]]

            # Extract matches (kpts-pairs & scores)
            matches[args['pair_name_split'].join([f_name0, f_name1])] = np.concatenate(
                [mkpts0, mkpts1, mconfs[:, None]], -1
            )  # (N, 5)

            if pba is not None:
                pba.update.remote(1)

    return matches

@ray.remote(num_cpus=1, num_gpus=0.5, max_calls=1)  # release gpu after finishing
def match_worker_ray_wrapper(*args, **kwargs):
    return match_worker(*args, **kwargs)

def keypoint_worker(name_kpts, pba=None, verbose=True):
    """merge keypoints associated with one image.
    """
    keypoints = {}

    if verbose:
        name_kpts = tqdm(name_kpts) if pba is None else name_kpts
    else:
        assert pba is None

    for name, kpts in name_kpts:
        kpt2score = agg_groupby_2d(kpts[:, :2].astype(int), kpts[:, -1], agg="sum")
        kpt2id_score = {
            k: (i, v)
            for i, (k, v) in enumerate(
                sorted(kpt2score.items(), key=lambda kv: kv[1], reverse=True)
            )
        }
        keypoints[name] = kpt2id_score

        if pba is not None:
            pba.update.remote(1)
    return keypoints

@ray.remote(num_cpus=1)
def keypoints_worker_ray_wrapper(*args, **kwargs):
    return keypoint_worker(*args, **kwargs)


def update_matches(matches, keypoints, merge=False, pba=None, verbose=True, **kwargs):
    # convert match to indices
    ret_matches = {}

    if verbose:
        matches_items = tqdm(matches.items()) if pba is None else matches.items()
    else:
        assert pba is None
        matches_items = matches.items()

    for k, v in matches_items:
        mkpts0, mkpts1 = (
            map(tuple, v[:, :2].astype(int)),
            map(tuple, v[:, 2:4].astype(int)),
        )
        name0, name1 = k.split(kwargs['pair_name_split'])
        _kpts0, _kpts1 = keypoints[name0], keypoints[name1]

        mids = np.array(
            [
                [_kpts0[p0][0], _kpts1[p1][0]]
                for p0, p1 in zip(mkpts0, mkpts1)
                if p0 in _kpts0 and p1 in _kpts1
            ]
        )

        if len(mids) == 0:
            mids = np.empty((0, 2))

        def _merge_possible(name):  # only merge after dynamic nms (for now)
            return f'{name}_no-merge' not in keypoints

        if merge and _merge_possible(name0) and _merge_possible(name1):
            merge_ids = []
            mkpts0, mkpts1 = map(tuple, v[:, :2].astype(int)), map(tuple,  v[:, 2:4].astype(int))
            for p0, p1 in zip(mkpts0, mkpts1): 
                if (*p0, -2) in _kpts0 and (*p1, -2) in _kpts1:
                    merge_ids.append([_kpts0[(*p0, -2)][0], _kpts1[(*p1, -2)][0]])
                elif p0 in _kpts0 and (*p1, -2) in _kpts1:
                    merge_ids.append([_kpts0[p0][0], _kpts1[(*p1, -2)][0]])
                elif (*p0, -2) in _kpts0 and p1 in _kpts1:
                    merge_ids.append([_kpts0[(*p0, -2)][0], _kpts1[p1][0]]) 
            merge_ids = np.array(merge_ids)

            if len(merge_ids) == 0:
                merge_ids = np.empty((0, 2))
                logger.warning("merge failed! No matches have been merged!")
            else:
                logger.info(f'merge successful! Merge {len(merge_ids)} matches')
            
            try:
                mids_multiview = np.concatenate([mids, merge_ids], axis=0)
            except ValueError:
                pass
        
            mids = np.unique(mids_multiview, axis=0)
        else:
            assert (
                len(mids) == v.shape[0]
            ), f"len mids: {len(mids)}, num matches: {v.shape[0]}"

        ret_matches[k] = mids.astype(int)  # (N,2)
        if pba is not None:
            pba.update.remote(1)

    return ret_matches

@ray.remote(num_cpus=1)
def update_matches_ray_wrapper(*args, **kwargs):
    return update_matches(*args, **kwargs)


def transform_keypoints(keypoints, pba=None, verbose=True):
    """assume keypoints sorted w.r.t. score"""
    ret_kpts = {}
    ret_scores = {}

    if verbose:
        keypoints_items = tqdm(keypoints.items()) if pba is None else keypoints.items()
    else:
        assert pba is None
        keypoints_items = keypoints.items()

    for k, v in keypoints_items:
        v = {_k: _v for _k, _v in v.items() if len(_k) == 2}
        kpts = np.array([list(kpt) for kpt in v.keys()]).astype(np.float32)
        scores = np.array([s[-1] for s in v.values()]).astype(np.float32)
        if len(kpts) == 0:
            logger.warning("corner-case n_kpts=0 exists!")
            kpts = np.empty((0,2))
        ret_kpts[k] = kpts
        ret_scores[k] = scores
        if pba is not None:
            pba.update.remote(1)
    return ret_kpts, ret_scores

@ray.remote(num_cpus=1)
def transform_keypoints_ray_wrapper(*args, **kwargs):
    return transform_keypoints(*args, **kwargs)
