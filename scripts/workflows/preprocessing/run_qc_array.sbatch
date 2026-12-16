#!/bin/bash
#SBATCH --job-name=scrna_qc
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00

set -euo pipefail

PYTHON=${SCRNA_PYTHON:-${PYTHON:-python3}}
if [[ $# == 1 ]]; then
    case "$1" in
        Gray_2022)
            runs=(SRR15254360 SRR15254362)
            exec "$PYTHON" "$SCRNA_REPO_ROOT/scripts/datasets/Gray_2022/01_preprocessing_qc/preprocess_gray_sample.py" \
                --gray-root "$SCRNA_PROJECT_ROOT/Gray_2022" --run-id "${runs[${SLURM_ARRAY_TASK_ID:?Missing array index}]}" ;;
        Murrow_2022)
            exec "$PYTHON" "$SCRNA_REPO_ROOT/scripts/datasets/Murrow_2022/02_preprocessing_qc/preprocess_murrow_all.py" ;;
    esac
fi

if [[ $# -ne 4 ]]; then
    echo "Usage: sbatch --array=1-N $0 <qc_samplesheet.csv> <cellranger_out> <output_root> <dataset_name>"
    exit 1
fi

SAMPLESHEET=$(realpath "$1")
CELLRANGER_OUT=$(realpath "$2")
mkdir -p "$3"
OUTPUT_ROOT=$(realpath "$3")
DATASET_NAME=$4

PROJECT_ROOT=${SCRNA_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../../.." && pwd)}}
SCRIPT="$PROJECT_ROOT/scripts/workflows/preprocessing/preprocess_sample.py"
case "$DATASET_NAME" in
    Kumar_2023|Reed_2024) RATE=auto ;;
    *) RATE=0.06 ;;
esac
[[ -f "$SCRIPT" ]] || { echo "Set SCRNA_REPO_ROOT to the repository root" >&2; exit 1; }

[[ -z "${SLURM_ARRAY_TASK_ID:-}" ]] && { echo "ERROR: submit as a SLURM array"; exit 1; }

SAMPLE=$(awk -F',' -v task="$SLURM_ARRAY_TASK_ID" 'NR == task + 1 {gsub(/\r|"/, "", $1); print $1}' "$SAMPLESHEET")
[[ -z "$SAMPLE" ]] && { echo "ERROR: no sample for task $SLURM_ARRAY_TASK_ID"; exit 1; }

mkdir -p "$OUTPUT_ROOT/logs" "$OUTPUT_ROOT/tmp/$SAMPLE"
cd "$OUTPUT_ROOT/tmp/$SAMPLE"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

"$PYTHON" "$SCRIPT" \
    --sample-id "$SAMPLE" \
    --dataset-name "$DATASET_NAME" \
    --cellranger-out "$CELLRANGER_OUT" \
    --samplesheet "$SAMPLESHEET" \
    --output-root "$OUTPUT_ROOT" \
    --doublet-rate "${SCRNA_DOUBLET_RATE:-$RATE}"
