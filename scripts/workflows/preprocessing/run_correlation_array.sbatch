#!/bin/bash
# Resource limits and array ranges are set by submit.sh validate.
set -euo pipefail
study=${1:?Study required}
base="$SCRNA_PROJECT_ROOT/$study"
code="$SCRNA_REPO_ROOT/scripts/datasets/$study/paper_validation"
py=${SCRNA_PYTHON:-python3}
task=${SLURM_ARRAY_TASK_ID:?Submit as an array}
matrix="$base/analysis/paper_matrix"

case "$study" in
  Kumar_2023) manifest="$matrix/metadata/Kumar_2023_correlation_manifest.tsv" ;;
  Reed_2024) manifest="$matrix/metadata/Reed_2024_raw_vs_raw_correlation_manifest.tsv" ;;
  Murrow_2022) manifest="$base/analysis/inputs/04_paper_validation/murrow_final_h5ad_manifest.tsv" ;;
  *) echo "Unknown study: $study" >&2; exit 2 ;;
esac
sample=$(awk -F '\t' -v task="$task" 'NR == task + 1 {sub(/\r$/, "", $1); print $1}' "$manifest")
[[ -n "$sample" ]] || { echo "Missing sample for task $task" >&2; exit 1; }

if [[ $study == Murrow_2022 ]]; then
    cd "$base"
    exec "$py" "$code/matched_cell_correlation.py" --only-label "$sample"
fi

threads=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads MKL_NUM_THREADS=$threads NUMEXPR_NUM_THREADS=$threads
out="$matrix/correlation/results"
mkdir -p "$out"
exec "$py" "$code/matched_cell_correlation.py" --manifest "$manifest" --only-sample "$sample" --outdir "$out"
