#!/usr/bin/env bash
#SBATCH --job-name=murrow_demux
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=murrow_demux_%j.out
#SBATCH --error=murrow_demux_%j.err

set -euo pipefail

PROJECT=${SCRNA_PROJECT_ROOT:?Set SCRNA_PROJECT_ROOT}
MURROW="$PROJECT/Murrow_2022"
SCRIPTS="${SCRNA_REPO_ROOT:?Set SCRNA_REPO_ROOT}/scripts/datasets/Murrow_2022/01_demultiplexing"
WORK="$MURROW/analysis/demultiplexing/rds_rematch"
PYTHON=${SCRNA_PYTHON:-python3}

mkdir -p "$MURROW/analysis/logs" "$WORK/output" "$WORK/qc"
cd "$WORK"

Rscript "$SCRIPTS/01_export_batch3_barcode_counts.R"
"$PYTHON" "$SCRIPTS/02_make_batch3_h5ad_from_barcode_rds.py"
"$PYTHON" "$SCRIPTS/03_map_barcodes_to_donors.py"
"$PYTHON" "$SCRIPTS/04_assign_donors.py"
"$PYTHON" "$SCRIPTS/05_keep_target_donors.py"
"$PYTHON" "$SCRIPTS/06_prepare_batch3_qc_input.py"
