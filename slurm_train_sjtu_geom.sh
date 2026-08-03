#!/usr/bin/env bash
#SBATCH --job-name=clip-pcqa-sjtu-geom
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --partition=gpu
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

HOST_CLIP_DIR="${HOST_CLIP_DIR:-${SCRIPT_DIR}}"
CONTAINER_CLIP_DIR="${CONTAINER_CLIP_DIR:-/workspace/mdt-point-cloud/CLIP-PCQA}"
SIF_IMAGE="${SIF_IMAGE:-${REPO_ROOT}/clip-pcqa-geom.sif}"

mkdir -p "${SCRIPT_DIR}/logs"

echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: $(hostname)"
echo "Host CLIP-PCQA dir: ${HOST_CLIP_DIR}"
echo "Container CLIP-PCQA dir: ${CONTAINER_CLIP_DIR}"
echo "Container image: ${SIF_IMAGE}"

if [[ ! -f "${SIF_IMAGE}" ]]; then
  echo "ERROR: Singularity image not found: ${SIF_IMAGE}" >&2
  echo "Set SIF_IMAGE=/path/to/clip-pcqa-geom.sif or move the image to ${REPO_ROOT}." >&2
  exit 1
fi

if command -v module >/dev/null 2>&1; then
  module load apptainer 2>/dev/null || module load singularity 2>/dev/null || true
fi

CONTAINER_BIN="singularity"
if command -v apptainer >/dev/null 2>&1; then
  CONTAINER_BIN="apptainer"
fi

"${CONTAINER_BIN}" exec --nv \
  --bind "${HOST_CLIP_DIR}:${CONTAINER_CLIP_DIR}" \
  "${SIF_IMAGE}" \
  bash "${CONTAINER_CLIP_DIR}/train.sh"
