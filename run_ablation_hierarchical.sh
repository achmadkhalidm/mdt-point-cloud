#!/usr/bin/env bash
# =============================================================================
# Hierarchical Greedy Feature Selection (Ablation Study)
# Supervisor's approach: group 6 features into 3 pairs, test within each group,
# then combine best across groups. Total: 9 + 4 = 13 experiments per dataset.
#
# Feature groups:
#   G1: eigenvalues + shape       (mathematically coupled)
#   G2: density + bbox            (spatial occupancy)
#   G3: radial + normal           (local geometry)
#
# Usage:
#   bash run_ablation_hierarchical.sh [DATABASE] [PHASE]
#   DATABASE: BASICS, LS_PCQA_part, SJTU, WPC (default: BASICS)
#   PHASE: 1, 2, or all (default: all)
#
# Run order recommended: BASICS → LS_PCQA_part → SJTU → WPC
# Dataset: 1 fold only (fold 1), as recommended by supervisor.
# =============================================================================

set -euo pipefail

DATABASE="${1:-BASICS}"
PHASE="${2:-all}"

# ── Paths ────────────────────────────────────────────────────────────────────
SIF="/beegfs/scratch/achmadkhalidm/clippcqa.sif"
BIND="/beegfs/scratch/achmadkhalidm/mdt-point-cloud:/mdt-point-cloud,/beegfs/scratch/maithanhhung5/mdt-point-cloud/CLIP-PCQA/dataset:/hung-dataset"
LOG_DIR="/beegfs/scratch/achmadkhalidm/mdt-point-cloud/CLIP-PCQA/logs/ablation_hierarchical/${DATABASE}"
mkdir -p "$LOG_DIR"

# ── Load container runtime ───────────────────────────────────────────────────
if command -v module &>/dev/null; then
    module load singularity 2>/dev/null || \
    module load apptainer  2>/dev/null || true
fi
CONTAINER_BIN="singularity"
if ! command -v singularity &>/dev/null && command -v apptainer &>/dev/null; then
    CONTAINER_BIN="apptainer"
fi

# ── Dataset-specific paths ───────────────────────────────────────────────────
case "$DATABASE" in
  BASICS)
    DATA_COLOR="/mdt-point-cloud/dataset/BASICS_maps/6view"
    DATA_DEPTH="/mdt-point-cloud/dataset/BASICS_maps/6view_depth"
    DATA_PC="/mdt-point-cloud/dataset/BASICS_pc"
    K_FOLD=1
    ;;
  LS_PCQA_part)
    DATA_COLOR="/mdt-point-cloud/dataset/LS-PCQA_maps/6view"
    DATA_DEPTH="/mdt-point-cloud/dataset/LS-PCQA_maps/6view_depth"
    DATA_PC="/mdt-point-cloud/dataset/LS-PCQA_pc"
    K_FOLD=1
    ;;
  SJTU)
    DATA_COLOR="/mdt-point-cloud/dataset/SJTU-PCQA_maps/6view"
    DATA_DEPTH="/mdt-point-cloud/dataset/SJTU-PCQA_maps/6view_depth"
    DATA_PC="/hung-dataset/SJTU-PCQA_points"
    K_FOLD=1
    ;;
  WPC)
    DATA_COLOR="/mdt-point-cloud/dataset/WPC_maps/6view"
    DATA_DEPTH="/mdt-point-cloud/dataset/WPC_maps/6view_depth"
    DATA_PC="/mdt-point-cloud/dataset/WPC_pc"
    K_FOLD=1
    ;;
  *)
    echo "ERROR: Unknown database '$DATABASE'" >&2
    echo "Valid: BASICS, LS_PCQA_part, SJTU, WPC" >&2
    exit 1
    ;;
esac

# ── Common training arguments ────────────────────────────────────────────────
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

# ── Phase 2 best results — EDIT AFTER PHASE 1 FINISHES ──────────────────────
# Set per-dataset best groups after checking Phase 1 logs
# Options for G1: "eigenvalues", "shape", "eigenvalues,shape"
# Options for G2: "density", "bbox", "density,bbox"
# Options for G3: "radial", "normal", "radial,normal"

case "$DATABASE" in
  BASICS)
    BEST_G1="eigenvalues,shape"   # ← update after Phase 1
    BEST_G2="density"        	  # ← update after Phase 1
    BEST_G3="radial"       	  # ← update after Phase 1
    ;;
  LS_PCQA_part)
    BEST_G1="eigenvalues"         # ← update after Phase 1
    BEST_G2="bbox"                # ← update after Phase 1
    BEST_G3="radial"              #   update after Phase 1
    ;;
  SJTU)
    BEST_G1="shape"   		  # ← update after Phase 1
    BEST_G2="density,bbox"        # ← update after Phase 1
    BEST_G3="radial,normal"       # ← update after Phase 1
    ;;
  WPC)
    BEST_G1="eigenvalues,shape"   # ← update after Phase 1
    BEST_G2="density,bbox"        # ← update after Phase 1
    BEST_G3="radial,normal"       # ← update after Phase 1
    ;;
esac

# ── Helper: invert selection ─────────────────────────────────────────────────
invert() {
    local keep="$1"
    local all=("density" "radial" "bbox" "eigenvalues" "shape" "normal")
    local result=()
    for g in "${all[@]}"; do
        if [[ ",$keep," != *",$g,"* ]]; then
            result+=("$g")
        fi
    done
    local IFS=","
    echo "${result[*]}"
}

# ── Runner function ───────────────────────────────────────────────────────────
run_experiment() {
    local exp_name="$1"
    local active_groups="$2"
    local log_file="$LOG_DIR/${exp_name}.log"
    local mask
    mask=$(invert "$active_groups")

    echo "=============================="
    echo "Dataset    : $DATABASE"
    echo "Experiment : $exp_name"
    echo "Active     : $active_groups"
    echo "Zeroed out : ${mask:-none}"
    echo "Log        : $log_file"
    echo "=============================="

    # Resume check
    if [ -f "$log_file" ] && grep -q "mean val results" "$log_file"; then
        echo "→ Already completed, skipping."
        echo ""
        return
    fi

    if [ -n "$mask" ]; then
        MASK_ARG="--ablation_mask $mask"
    else
        MASK_ARG=""
    fi

    "$CONTAINER_BIN" exec --nv \
        --bind "$BIND" \
        "$SIF" \
        python -u main.py \
            $COMMON_ARGS \
            $MASK_ARG \
        2>&1 | tee "$log_file"

    echo "Done: $exp_name"
    echo ""
}

# =============================================================================
# PHASE 1 — Within-group (9 experiments)
# =============================================================================
run_phase1() {
    echo "============================================================"
    echo "PHASE 1: Within-group experiments — $DATABASE"
    echo "============================================================"

    echo "--- All Features active ---"
    run_experiment "all_features" "density,radial,bbox,eigenvalues,shape,normal"

    # Group 1: eigenvalues vs shape
    echo "--- Group 1: eigenvalues vs shape ---"
    run_experiment "G1a_eigenvalues_only"  "eigenvalues"
    run_experiment "G1b_shape_only"        "shape"
    run_experiment "G1ab_eigen_shape"      "eigenvalues,shape"

    # Group 2: density vs bbox
    echo "--- Group 2: density vs bbox ---"
    run_experiment "G2a_density_only"      "density"
    run_experiment "G2b_bbox_only"         "bbox"
    run_experiment "G2ab_density_bbox"     "density,bbox"

    # Group 3: radial vs normal
    echo "--- Group 3: radial vs normal ---"
    run_experiment "G3a_radial_only"       "radial"
    run_experiment "G3b_normal_only"       "normal"
    run_experiment "G3ab_radial_normal"    "radial,normal"

    echo "============================================================"
    echo "PHASE 1 COMPLETE — $DATABASE"
    echo "Check logs in: $LOG_DIR"
    echo "Update BEST_G1, BEST_G2, BEST_G3 then run Phase 2"
    echo "============================================================"
}

# =============================================================================
# PHASE 2 — Across-group (4 experiments)
# =============================================================================
run_phase2() {
    echo "============================================================"
    echo "PHASE 2: Across-group experiments — $DATABASE"
    echo "G1=$BEST_G1 | G2=$BEST_G2 | G3=$BEST_G3"
    echo "============================================================"

    run_experiment "G12_best_G1_G2"   "$BEST_G1,$BEST_G2"
    run_experiment "G13_best_G1_G3"   "$BEST_G1,$BEST_G3"
    run_experiment "G23_best_G2_G3"   "$BEST_G2,$BEST_G3"
    run_experiment "G123_all_best"    "$BEST_G1,$BEST_G2,$BEST_G3"

    echo "============================================================"
    echo "PHASE 2 COMPLETE — $DATABASE"
    echo "============================================================"
}

# =============================================================================
# MAIN
# =============================================================================
echo "Starting hierarchical ablation — $DATABASE | Phase: $PHASE"
echo "Logs: $LOG_DIR"
echo ""

case "$PHASE" in
    1)   run_phase1 ;;
    2)   run_phase2 ;;
    all) run_phase1; run_phase2 ;;
    *)
        echo "ERROR: Unknown phase '$PHASE'. Use 1, 2, or all." >&2
        exit 1
        ;;
esac
