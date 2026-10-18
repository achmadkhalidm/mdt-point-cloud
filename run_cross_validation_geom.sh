#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/beegfs/scratch/achmadkhalidm/mdt-point-cloud/CLIP-PCQA"
SIF="/beegfs/scratch/achmadkhalidm/clippcqa.sif"

MAIN_DATA="/beegfs/scratch/achmadkhalidm/mdt-point-cloud"
SJTU_POINTS="/beegfs/scratch/maithanhhung5/mdt-point-cloud/CLIP-PCQA/dataset/SJTU-PCQA_points"

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 <TRAIN_DATASET> <TEST_DATASET>"
    echo "Datasets: SJTU, LS_PCQA_part, BASICS"
    echo "Example: $0 SJTU LS_PCQA_part"
    exit 1
fi

TRAIN_DATASET="$1"
TEST_DATASET="$2"

mkdir -p "$PROJECT_DIR/logs" "$PROJECT_DIR/results"
cd "$PROJECT_DIR"

LOG_FILE="logs/cross_geom_${TRAIN_DATASET}_to_${TEST_DATASET}.log"

echo "=================================================="
echo "Geometry cross-dataset evaluation"
echo "Train: $TRAIN_DATASET"
echo "Test:  $TEST_DATASET"
echo "Log:   $PROJECT_DIR/$LOG_FILE"
echo "=================================================="

singularity exec --nv \
    --bind "${MAIN_DATA}:/mdt-point-cloud" \
    --bind "${SJTU_POINTS}:/sjtu-points" \
    "$SIF" \
    python -u /mdt-point-cloud/CLIP-PCQA/cross_validation_geom.py \
        --train_dataset "$TRAIN_DATASET" \
        --test_dataset "$TEST_DATASET" \
        --geom_num_points 2048 \
        --img_length_read 6 \
        --batch_size 1 \
    2>&1 | tee "$LOG_FILE"
