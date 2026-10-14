#!/usr/bin/env bash
# Ablation study: feature group masking
# Runs one experiment per feature group (zero it out, keep all others)
# Usage: bash run_ablation.sh
# Make it executable! --> chmod +x /beegfs/scratch/achmadkhalidm/mdt-point-cloud/CLIP-PCQA/run_ablation.sh

set -euo pipefail

DATABASE="${1:-LS_PCQA_part}"
K_FOLD="${2:-5}"
SIF="/beegfs/scratch/achmadkhalidm/clippcqa.sif"
BIND="/beegfs/scratch/achmadkhalidm/mdt-point-cloud:/mdt-point-cloud,/beegfs/scratch/maithanhhung5/mdt-point-cloud/CLIP-PCQA/dataset:/hung-dataset"
LOG_DIR="/beegfs/scratch/achmadkhalidm/mdt-point-cloud/CLIP-PCQA/logs/ablation_leaveoneout"

mkdir -p "$LOG_DIR"

# Set dataset-specific paths
case "$DATABASE" in
  SJTU)
    DATA_COLOR="/mdt-point-cloud/dataset/SJTU-PCQA_maps/6view"
    DATA_DEPTH="/mdt-point-cloud/dataset/SJTU-PCQA_maps/6view_depth"
    DATA_PC="/hung-dataset/SJTU-PCQA_points"
    ;;
  LS_PCQA_part)
    DATA_COLOR="/mdt-point-cloud/dataset/LS-PCQA_maps/6view"
    DATA_DEPTH="/mdt-point-cloud/dataset/LS-PCQA_maps/6view_depth"
    DATA_PC="/mdt-point-cloud/dataset/LS-PCQA_pc"
    ;;
  BASICS)
    DATA_COLOR="/mdt-point-cloud/dataset/BASICS_maps/6view"
    DATA_DEPTH="/mdt-point-cloud/dataset/BASICS_maps/6view_depth"
    DATA_PC="/mdt-point-cloud/dataset/BASICS_pc"
    ;;
  WPC)
    DATA_COLOR="/mdt-point-cloud/dataset/WPC_maps/6view"
    DATA_DEPTH="/mdt-point-cloud/dataset/WPC_maps/6view_depth"
    DATA_PC="/mdt-point-cloud/dataset/WPC_pc"
    ;;
  *)
    echo "ERROR: Unknown database '$DATABASE'" >&2
    exit 1
    ;;
esac

# Common training arguments
COMMON_ARGS="
  --database $DATABASE
  --k_fold_num $K_FOLD
  --learning_rate 0.000004
  --batch_size 4
  --img_length_read 6
  --use_geometry
  --geom_num_points 2048
  --num_epochs 50
  --data_dir_color $DATA_COLOR
  --data_dir_depth $DATA_DEPTH
  --data_dir_pc $DATA_PC
"

# All experiments: name and which group to zero out
declare -A EXPERIMENTS
EXPERIMENTS["all_features"]=""
EXPERIMENTS["no_density"]="density"
EXPERIMENTS["no_radial"]="radial"
EXPERIMENTS["no_bbox"]="bbox"
EXPERIMENTS["no_eigenvalues"]="eigenvalues"
EXPERIMENTS["no_shape"]="shape"
EXPERIMENTS["no_normal"]="normal"

for EXP_NAME in "${!EXPERIMENTS[@]}"; do
    MASK="${EXPERIMENTS[$EXP_NAME]}"
    LOG_FILE="$LOG_DIR/${DATABASE}_${EXP_NAME}.log"

    if [ -f "$LOG_FILE" ] && grep -q "mean val results" "$LOG_FILE"; then
        echo "=============================="
        echo "Skipping: $EXP_NAME (already done)"
        echo "=============================="
        continue
    fi

    echo "=============================="
    echo "Running: $EXP_NAME"
    echo "Mask: ${MASK:-none (all features)}"
    echo "Log: $LOG_FILE"
    echo "=============================="

    # Build mask argument
    if [ -n "$MASK" ]; then
        MASK_ARG="--ablation_mask $MASK"
    else
        MASK_ARG=""
    fi

    singularity exec --nv \
        --bind "$BIND" \
        "$SIF" \
        python -u main.py \
            $COMMON_ARGS \
            $MASK_ARG \
        2>&1 | tee "$LOG_FILE"

    echo "Done: $EXP_NAME"
    echo ""
done

echo "All ablation experiments finished!"
echo "Logs saved in: $LOG_DIR"
