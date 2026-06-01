import numpy as np
from loguru import logger
import cv2
import collections


def agg_groupby_2d(keys, vals, agg='avg'):
    """
    Args:
        keys: (N, 2) 2d keys
        vals: (N,) values to average over
        agg: aggregation method
    Returns:
        dict: {key: agg_val}
    """
    assert agg in ['avg', 'sum']
    unique_keys, group, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    group_sums = np.bincount(group, weights=vals)
    values = group_sums if agg == 'sum' else group_sums / counts
    return dict(zip(map(tuple, unique_keys), values))

class Match2Kpts(object):
    """extract all possible keypoints for each image from all image-pair matches"""
    def __init__(self, matches, names, name_split='-', cov_threshold=0):
        self.names = names
        self.matches = matches
        self.cov_threshold = cov_threshold
        self.name2matches = {name: [] for name in names}
        for k in matches.keys():
            try:
                name0, name1 = k.split(name_split)
            except ValueError as _:
                name0, name1 = k.split('-')
            self.name2matches[name0].append((k, 0))
            self.name2matches[name1].append((k, 1))
    
    def __len__(self):
        return len(self.names)
    
    def __getitem__(self, idx):
        if isinstance(idx, int):
            name = self.names[idx]
            kpts = np.concatenate([self.matches[k][:, [2*id, 2*id+1, 4]]
                        for k, id in self.name2matches[name] if self.matches[k].shape[0] >= self.cov_threshold], 0)
            return name, kpts
        elif isinstance(idx, slice):
            names = self.names[idx]
            try:
                kpts = [np.concatenate([self.matches[k][:, [2*id, 2*id+1, 4]]
                            for k, id in self.name2matches[name] if self.matches[k].shape[0] >= self.cov_threshold], 0) for name in names]
            except:
                kpts = []
                for name in names:
                    kpt = [self.matches[k][:, [2*id, 2*id+1, 4]]
                            for k, id in self.name2matches[name] if self.matches[k].shape[0] >= self.cov_threshold]
                    if len(kpt) != 0:
                        kpts.append(np.concatenate(kpt,0))
                    else:
                        kpts.append(np.empty((0,3)))
                        logger.warning(f"no keypoints in image:{name}")
            return list(zip(names, kpts))
        else:
            raise TypeError(f'{type(self).__name__} indices must be integers')



def refine_matches_bidirectional(kpts_a, kpts_b, est_F=None):
    """
    Remove bidirectional duplicate matches and retain only high-confidence matches based on Fundamental Matrix

    Args:
    kpts_a: Keypoint coordinates in image A, (N,2) array
    kpts_b: Keypoint coordinates in image B, (N,2) array - matched with kpts_a
    
    Returns:
    refined_kpts_a, refined_kpts_b: Refined matching coordinate pairs
    """
    assert kpts_a.shape == kpts_b.shape, "keypoints array should have same number"
    assert kpts_a.shape[1] == 2, "keypoints should be pair of (x,y)"
    

    if est_F is None:
        est_F, _ = cv2.findFundamentalMat(kpts_a, kpts_b, cv2.FM_RANSAC, ransacReprojThreshold=4.0, confidence=0.99) 
    
    if est_F is None or est_F.shape != (3, 3):
        return kpts_a, kpts_b  
    
    indices = np.arange(len(kpts_a))
    
    # remove duplicated keypoints in Img A
    matches_by_a = collections.defaultdict(list)
    for i in range(len(kpts_a)):
        a_key = tuple(kpts_a[i])
        matches_by_a[a_key].append(i)
    
    # remove duplicated keypoints in Img B
    matches_by_b = collections.defaultdict(list)
    for i in range(len(kpts_b)):
        b_key = tuple(kpts_b[i])
        matches_by_b[b_key].append(i)
    
    # Initialize all index
    filtered_indices = set(range(len(kpts_a))) 
    
    # First, remove on Img A
    for a_key, idx_list in matches_by_a.items():
        if len(idx_list) <= 1:
            continue  # no duplicate
            
        # For duplicated keypoints in img A, find the pair who has minimized epipolar error
        best_idx = None
        min_error = float('inf')
        
        a_homogeneous = np.array([a_key[0], a_key[1], 1.0]).reshape(3, 1)
        
        for idx in idx_list:
            b_point = kpts_b[idx]
            b_homogeneous = np.array([b_point[0], b_point[1], 1.0]).reshape(3, 1)
            
            error = np.abs(np.dot(b_homogeneous.T, np.dot(est_F, a_homogeneous)))[0, 0]
            
            if error < min_error:
                min_error = error
                best_idx = idx
        
        # Retain only best, remove all rest
        for idx in idx_list:
            if idx != best_idx:
                filtered_indices.discard(idx)
    
    remaining_indices = list(filtered_indices)
    filtered_indices_after_b = set()
    
    # For duplicated keypoints in img B, find the pair who has minimized epipolar error
    matches_by_b_filtered = collections.defaultdict(list)
    for idx in remaining_indices:
        b_key = tuple(kpts_b[idx])
        matches_by_b_filtered[b_key].append(idx)
    
    for b_key, idx_list in matches_by_b_filtered.items():
        if len(idx_list) <= 1:
            filtered_indices_after_b.add(idx_list[0])  
            continue
            
        best_idx = None
        min_error = float('inf')
        
        b_homogeneous = np.array([b_key[0], b_key[1], 1.0]).reshape(3, 1)
        
        for idx in idx_list:
            a_point = kpts_a[idx]
            a_homogeneous = np.array([a_point[0], a_point[1], 1.0]).reshape(3, 1)
            
            error = np.abs(np.dot(a_homogeneous.T, np.dot(est_F.T, b_homogeneous)))[0, 0]
            
            if error < min_error:
                min_error = error
                best_idx = idx
        
        filtered_indices_after_b.add(best_idx)
    
    # Final index
    final_indices = list(filtered_indices_after_b)

    # Final keypoints
    refined_kpts_a = kpts_a[final_indices]
    refined_kpts_b = kpts_b[final_indices]
    
    # print(f"Number of changed: {len(kpts_a)} -> {len(refined_kpts_a)}")
    return refined_kpts_a, refined_kpts_b