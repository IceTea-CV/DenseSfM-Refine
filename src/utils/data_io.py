import pickle
import h5py
import os
import numpy as np
import torch
from tqdm import tqdm

def dict_to_cuda(data_dict):
    data_dict_cuda = {}
    for k, v in data_dict.items():
        if isinstance(v, torch.Tensor):
            data_dict_cuda[k] = v.cuda()
        elif isinstance(v, dict):
            data_dict_cuda[k] = dict_to_cuda(v)
        elif isinstance(v, list):
            data_dict_cuda[k] = list_to_cuda(v)
        else:
            data_dict_cuda[k] = v
    return data_dict_cuda

def list_to_cuda(data_list):
    data_list_cuda = []
    for obj in data_list:
        if isinstance(obj, torch.Tensor):
            data_list_cuda.append(obj.cuda())
        elif isinstance(obj, dict):
            data_list_cuda.append(dict_to_cuda(obj))
        elif isinstance(obj, list):
            data_list_cuda.append(list_to_cuda(obj))
        else:
            data_list_cuda.append(obj)
    return data_list_cuda

def save_obj(obj, name ):
    with open(name, 'wb') as f:
        pickle.dump(obj, f, pickle.HIGHEST_PROTOCOL)

def load_obj(name):
    with open(name, 'rb') as f:
        return pickle.load(f)

def load_h5(file_path, transform_slash=True, parallel=False):
    """load the whole h5 file into memory (not memmaped)
    TODO: Loading data in parallel
    """
    with h5py.File(file_path, 'r') as f:
        # if parallel:
        #     Parallel()
        data = {k if not transform_slash else k.replace('+', '/'): v.__array__() \
                    for k, v in f.items()}
    return data

def save_h5(dict_to_save, filename, transform_slash=True, verbose=False, as_half=False):
    """Saves dictionary to hdf5 file"""
    with h5py.File(filename, 'w') as f:
        for key in tqdm(dict_to_save, disable=not verbose):  # h5py doesn't allow '/' in object name (will leads to sub-group)
            if as_half:
                dt = dict_to_save[key].dtype
                if (dt == np.float32) and (dt != np.float16):
                    data = dict_to_save[key].astype(np.float16)
                else:
                    data = dict_to_save[key]
                f.create_dataset(key.replace('/', '+') if transform_slash else key,
                                data=data)
            else:
                f.create_dataset(key.replace('/', '+') if transform_slash else key,
                                data=dict_to_save[key])


# From Hloc https://github.com/cvg/Hierarchical-Localization/blob/master/hloc/extract_features.py
def save_h5_kpt(dict_to_save, filename, transform_slash=True, verbose=False, as_half=False):
     with h5py.File(str(filename), "w", libver="latest") as fd:
        try:
            for key in tqdm(dict_to_save, disable=not verbose):                    
                if key in fd:
                    del fd[key]
                grp = fd.create_group(key)
                grp.create_dataset('keypoints', data=dict_to_save[key])

        except OSError as error:
            if "No space left on device" in error.args[0]:
                logger.error(
                    "Out of disk space: storing features on disk can take "
                    "significant space, did you enable the as_half flag?"
                )
                del grp, fd[name]
            raise error


# From Hloc https://github.com/cvg/Hierarchical-Localization/blob/master/hloc/match_dense.py

def get_grouped_ids(array):
    # Group array indices based on its values
    # all duplicates are grouped as a set
    idx_sort = np.argsort(array)
    sorted_array = array[idx_sort]
    _, ids, _ = np.unique(sorted_array, return_counts=True, return_index=True)
    res = np.split(idx_sort, ids[1:])
    return res


def get_unique_matches(match_ids, scores):
    if len(match_ids.shape) == 1:
        return [0]

    isets1 = get_grouped_ids(match_ids[:, 0])
    isets2 = get_grouped_ids(match_ids[:, 1])
    uid1s = [ids[scores[ids].argmax()] for ids in isets1 if len(ids) > 0]
    uid2s = [ids[scores[ids].argmax()] for ids in isets2 if len(ids) > 0]
    uids = list(set(uid1s).intersection(uid2s))
    return match_ids[uids], scores[uids]


def matches_to_matches0(matches, scores):
    if len(matches) == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float16)
    n_kps0 = np.max(matches[:, 0]) + 1
    matches0 = -np.ones((n_kps0,))
    scores0 = np.zeros((n_kps0,))
    matches0[matches[:, 0]] = matches[:, 1]
    scores0[matches[:, 0]] = scores
    return matches0.astype(np.int32), scores0.astype(np.float16)


def kpids_to_matches0(kpt_ids0, kpt_ids1, scores):
    valid = (kpt_ids0 != -1) & (kpt_ids1 != -1)
    matches = np.dstack([kpt_ids0[valid], kpt_ids1[valid]])
    matches = matches.reshape(-1, 2)
    scores = scores[valid]

    # Remove n-to-1 matches
    matches, scores = get_unique_matches(matches, scores)

    return matches_to_matches0(matches, scores)


# From Hloc  https://github.com/cvg/Hierarchical-Localization/blob/master/hloc/match_features.py
def save_h5_match(inp, match_path, transform_slash=True, verbose=False, as_half=False):
    with h5py.File(str(match_path), "w", libver="latest") as fd:
        for pair in tqdm(inp, disable=not verbose):
            key_pair = pair
            if key_pair in fd:
                del fd[key_pair]
            grp = fd.create_group(key_pair)
            grp.create_dataset('matches0', data=inp[pair])
            # grp.create_dataset('matching_scores0', data=matching_scores0)


def load_calib(calib_fullpath_list, subset_index=None):
    """Load all IMC calibration files and create a dictionary."""

    calib = {}
    if subset_index is None:
        for _calib_file in calib_fullpath_list:
            img_name = os.path.splitext(os.path.basename(_calib_file))[0].replace(
                "calibration_", ""
            )
            calib[img_name] = load_h5(_calib_file)
    else:
        for idx in subset_index:
            _calib_file = calib_fullpath_list[idx]
            img_name = os.path.splitext(os.path.basename(_calib_file))[0].replace(
                "calibration_", ""
            )
            calib[img_name] = load_h5(_calib_file)
    return calib