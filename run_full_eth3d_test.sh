#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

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

MATCHERS=(
    "ALIKED+LightGlue"
    "RoMa"
)

for MATCHER in "${MATCHERS[@]}"; do
    echo "=========================================="
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Matcher: ${MATCHER}"
    echo "=========================================="

    CUDA_VISIBLE_DEVICES=3 python run_full.py \
        --config-name base \
        "neuralsfm.NEUSFM_coarse_matcher=${MATCHER}" \
        "dataset_name=eth3d_test_dataset" \
        "scene_list=[$(IFS=,; echo "${SCENES[*]}")]"

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: ${MATCHER}"
    echo ""
done

echo "All matchers processed."
