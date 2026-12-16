#!/usr/bin/env bash
# Submit one analysis stage. Each invocation has its own resources and job ID.
set -euo pipefail

dry=false
if [[ ${1:-} == --dry-run ]]; then dry=true; shift; fi
stage=${1:-help}
case "$stage" in
  help|-h|--help)
    cat <<'HELP'
Usage: bash scripts/submit.sh [--dry-run] STAGE [arguments]
  cellranger STUDY SHEET REFERENCE OUTDIR
  qc STUDY QC_SHEET CELLRANGER_OUT OUTPUT_ROOT
  gray-qc | gray-filter | murrow-qc
  validate STUDY
  merge-studies | merge-all | normalize MERGED_H5AD
  harmony LOGNORM_H5AD PCA_TSV META_TSV HVG_CSV
  scvi RAW_H5AD HVG_CSV
  cluster METHOD H5AD EMBEDDING
  review SCVI_RANK SCVI_TEMPLATE SCVI_QC HARMONY_RANK HARMONY_TEMPLATE HARMONY_QC
  annotate METHOD H5AD REVIEWED_CSV
Cell Ranger: Gray_2022, Kumar_2023, Reed_2024 or shared
Shared QC: Kumar_2023 or Reed_2024. Validation accepts all four study IDs.
METHOD: harmony or scvi
HELP
    exit 0 ;;
esac
shift
root=${SCRNA_PROJECT_ROOT:?Set SCRNA_PROJECT_ROOT to the absolute project directory}
[[ $root == /* ]] || { echo "Use an absolute project path" >&2; exit 2; }
scripts=$(cd "$(dirname "$0")" && pwd)
export SCRNA_REPO_ROOT="${scripts%/scripts}"
py=${SCRNA_PYTHON:-python3}
integration="$scripts/workflows/integration"
prep="$scripts/workflows/preprocessing"
gray="$scripts/datasets/Gray_2022"
logs="$root/logs"
extra=()

fail() { echo "$*" >&2; exit 2; }
check_args() { [[ $1 == "$2" ]] || fail "Expected $2 arguments for $stage. See --help."; }
submit() {
    local cpus=$1 mem=$2 hours=$3
    shift 3
    local args=(sbatch "--job-name=scrna_$stage" "--cpus-per-task=$cpus" "--mem=${mem}G"
        "--time=${hours}:00:00" "--output=$logs/$stage-%A_%a.out" "--error=$logs/$stage-%A_%a.err")
    if (( ${#extra[@]} )); then args+=("${extra[@]}"); fi
    if "$dry"; then printf '%q ' "${args[@]}" "$@"; printf '\n'; return; fi
    mkdir -p "$logs"
    "${args[@]}" "$@"
}

# Bash quoting keeps each file path a single argument in the submitted script.
run_python() {
    local cpus=$1 mem=$2 hours=$3 command
    shift 3
    printf -v command '%q ' "$py" "$@"
    if "$dry"; then
        submit "$cpus" "$mem" "$hours"
        echo "exec $command"
    else
        printf '#!/bin/bash\nexec %s\n' "$command" | submit "$cpus" "$mem" "$hours"
    fi
}

case "$stage" in
  cellranger)
    check_args "$#" 4
    study=$1
    case "$study" in
      Gray_2022) mem=64; hours=24 ;;
      Kumar_2023|Reed_2024|shared)
        mem=96; hours=120
        n=$(python3 -c 'import csv,sys
with open(sys.argv[1], newline="") as f:
    print(sum(bool(row) for row in csv.reader(f)) - 1)' "$2")
        (( n > 0 )) || fail "No samples in $2"
        extra=("--array=1-$n") ;;
      *) fail "Unknown Cell Ranger study. Use shared for a standard sample sheet." ;;
    esac
    run_python 8 "$mem" "$hours" "$prep/run_cellranger.py" "$@" ;;
  qc)
    check_args "$#" 4
    [[ $1 == Kumar_2023 || $1 == Reed_2024 ]] || fail 'Use gray-qc or murrow-qc for study-specific QC'
    n=$(awk 'END {print NR-1}' "$2")
    (( n > 0 )) || fail "No samples in $2"
    extra=("--array=1-$n")
    submit 8 24 12 "$prep/run_qc_array.sbatch" "$2" "$3" "$4" "$1" ;;
  gray-qc)
    check_args "$#" 0
    extra=(--array=0-1)
    submit 8 64 24 "$prep/run_qc_array.sbatch" Gray_2022 ;;
  gray-filter)
    check_args "$#" 0
    run_python 2 32 4 "$gray/02_gene_filtering/filter_unexpressed_genes.py" \
      --gray-root "$root/Gray_2022" --min-cells 1 ;;
  murrow-qc)
    check_args "$#" 0
    submit 8 120 36 "$prep/run_qc_array.sbatch" Murrow_2022 ;;
  validate)
    check_args "$#" 1
    case "$1" in
      Gray_2022) run_python 4 64 12 "$gray/paper_validation/compare_reprocessed_to_paper.py" ;;
      Kumar_2023|Reed_2024)
        if [[ $1 == Kumar_2023 ]]; then n=87; else n=41; fi
        extra=("--array=1-$n")
        submit 4 12 1 "$prep/run_correlation_array.sbatch" "$1" ;;
      Murrow_2022)
        extra=(--array=1-10%1)
        submit 2 64 12 "$prep/run_correlation_array.sbatch" "$1" ;;
      *) fail "Unknown validation study: $1" ;;
    esac ;;
  merge-studies|merge-all)
    check_args "$#" 0
    script=01_merge_samples_by_study.py
    if [[ $stage == merge-all ]]; then script=02_merge_studies.py; fi
    run_python 8 180 24 "$integration/01_merged/$script" --project-root "$root" ;;
  normalize)
    check_args "$#" 1
    run_python 8 180 24 "$integration/02_normalization/01_normalize_and_run_pca.py" \
      --input "$1" --outdir "$root/integration/merged/outputs/normalized_h5ad" \
      --n-top-genes 3000 --n-pcs 50 --batch-key Dataset ;;
  harmony)
    check_args "$#" 4
    run_python 16 180 24 "$integration/03_batch_integration/run_harmony.py" \
      --lognorm-h5ad "$1" --pca "$2" --meta "$3" --hvg-genes "$4" \
      --outdir "$root/integration/batch_integration/harmony/outputs" \
      --batch-key Dataset --n-pcs 50 --label CP10K_log1p_HVG5000_harmony_Dataset ;;
  scvi)
    check_args "$#" 2
    extra=(--gres=gpu:1)
    py=${SCRNA_SCVI_PYTHON:-$py}
    run_python 12 180 12 "$integration/03_batch_integration/run_scvi.py" \
      --input "$1" --hvg "$2" --outdir "$root/integration/batch_integration/scvi/outputs" \
      --prefix All4_scVI_Dataset --max-epochs 400 --early-stopping-patience 45 --limit-train-batches 20 ;;
  cluster|annotate)
    check_args "$#" 3
    [[ $1 == harmony || $1 == scvi ]] || fail 'METHOD must be harmony or scvi'
    if [[ $stage == cluster ]]; then
        run_python 16 180 24 "$integration/04_clustering/01_cluster_markers_annotation.py" \
          --input "$2" --outdir "$root/integration/clustering/$1/outputs" --label "$1" \
          --embedding-rep "$3" --resolutions 0.2,0.5,0.8,1.0,1.5 \
          --marker-cluster-key leiden_0_5 --n-marker-genes 100
    else
        run_python 8 180 12 "$integration/05_annotation/02_apply_manual_annotations.py" \
          --input "$2" --annotation-csv "$3" --cluster-key leiden_0_5 \
          --outdir "$root/integration/annotation/outputs/$1" --label "${1}_broad_annotated"
    fi ;;
  review)
    check_args "$#" 6
    resources="${SCRNA_HBCA_DIR:-$root/references/hbca}"
    run_python 2 16 2 "$integration/05_annotation/01_prepare_hbca_review.py" \
      --hbca-reference "$resources/HBCA_Supplementary_Table_3_top100_markers.tsv" \
      --hbca-level2-reference "$resources/HBCA_Supplementary_Table_4_level2_top100_markers.tsv" \
      --scvi-rank "$1" --scvi-template "$2" --scvi-qc "$3" \
      --harmony-rank "$4" --harmony-template "$5" --harmony-qc "$6" \
      --outdir "$root/integration/annotation/inputs/review_tables" ;;
  *) fail "Unknown stage: $stage. See --help." ;;
esac
