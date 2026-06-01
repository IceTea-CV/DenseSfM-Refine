#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_ROOT="${SCRIPT_DIR}/SfM_dataset/eth3d_test_dataset"
METHOD_DIR="DetectorFreeSfM_loftr_official_coarse_only__pri_pose"

SCENES=(pipes)
# courtyard
# delivery_area
# electro
# facade
# kicker
# meadow
# office
# pipes
# playground
# relief
# relief_2
# terrace
# terrains

cd "${SCRIPT_DIR}"

for SCENE in "${SCENES[@]}"; do
    IMG_FOLDER="${DATASET_ROOT}/${SCENE}/images"
    COARSE_DIR="${DATASET_ROOT}/${SCENE}/${METHOD_DIR}/colmap_coarse/0"
    REFINED_DIR="${DATASET_ROOT}/${SCENE}/${METHOD_DIR}/colmap_refined"

    echo "=========================================="
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Processing: ${SCENE}"
    echo "  img_folder:        ${IMG_FOLDER}"
    echo "  colmap_coarse_dir: ${COARSE_DIR}"
    echo "  refined_colmap_dir: ${REFINED_DIR}"
    echo "=========================================="

    CUDA_VISIBLE_DEVICES=3 python run_refinement.py \
        --img_folder "${IMG_FOLDER}" \
        --colmap_coarse_dir "${COARSE_DIR}" \
        --refined_colmap_dir "${REFINED_DIR}" \
        --config "${SCRIPT_DIR}/hydra_configs/base.yaml"

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: ${SCENE}"
    echo ""
done

echo "All scenes processed."
