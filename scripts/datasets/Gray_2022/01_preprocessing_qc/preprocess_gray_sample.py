#!/usr/bin/env python3

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scrublet as scr
import scipy.stats


# ----------------------------
# Fixed project paths
# ----------------------------
DEFAULT_GRAY_ROOT = Path(os.environ["SCRNA_PROJECT_ROOT"]) / "Gray_2022"
BASE = DEFAULT_GRAY_ROOT
METADATA_FILE = BASE / "metadata" / "merged" / "Gray_2022_merged_metadata.csv"
INTERMEDIATE_OUTPUT_DIR = BASE / "analysis" / "outputs" / "01_preprocessing_qc" / "intermediate_h5ad"
FINAL_OUTPUT_DIR = BASE / "analysis" / "outputs" / "01_preprocessing_qc" / "final_qc_h5ad"

# ----------------------------
# Parameters
# ----------------------------
MIN_COUNTS = 500
MAX_MT_PCT = 15.0

UMI_NMADS = 3
DETECTED_NMADS = 3
MT_NMADS = 3

SCRUBLET_EXPECTED_DOUBLET_RATE = 0.06
SCRUBLET_BH_PVAL_THRESHOLD = 0.10


# ----------------------------
# Helpers
# ----------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Gray single-sample QC script in a Reed-like style: "
            "metadata + QC metrics + rough filtering + Scrublet + "
            "over-clustering + MAD-based filtering."
        )
    )
    parser.add_argument(
        "--run-id",
        required=True,
        help="Run ID, e.g. SRR15254360"
    )
    parser.add_argument(
        "--gray-root",
        type=Path,
        default=DEFAULT_GRAY_ROOT,
        help="Gray_2022 project root on the HPC filesystem."
    )
    parser.add_argument(
        "--metadata-file",
        type=Path,
        default=None,
        help="Optional metadata CSV override."
    )
    return parser.parse_args()


def get_matrix_dir(run_id: str) -> Path:
    return BASE / "cellranger" / "out" / run_id / "outs" / "filtered_feature_bc_matrix"


def validate_paths(matrix_dir: Path) -> None:
    if not matrix_dir.exists():
        raise FileNotFoundError(f"Matrix directory not found: {matrix_dir}")
    if not METADATA_FILE.exists():
        raise FileNotFoundError(f"Metadata file not found: {METADATA_FILE}")


def load_metadata(metadata_file: Path) -> pd.DataFrame:
    meta = pd.read_csv(metadata_file, sep=";")
    meta.columns = meta.columns.str.strip()

    required_cols = ["Run", "Donor", "Age", "Menopause", "Parity", "Ethnicity"]
    missing_cols = [col for col in required_cols if col not in meta.columns]
    if missing_cols:
        raise ValueError(f"Missing required metadata columns: {missing_cols}")

    meta["Run"] = meta["Run"].astype(str).str.strip()
    return meta


def get_metadata_row(meta: pd.DataFrame, run_id: str) -> pd.Series:
    matched = meta.loc[meta["Run"] == run_id].copy()

    if matched.shape[0] == 0:
        raise ValueError(f"Run {run_id} was not found in metadata.")
    if matched.shape[0] > 1:
        raise ValueError(f"Run {run_id} appears multiple times in metadata.")

    return matched.iloc[0]


def bh(pvalues: np.ndarray) -> np.ndarray:
    n = int(pvalues.shape[0])
    new_pvalues = np.empty(n)
    values = [(pvalue, i) for i, pvalue in enumerate(pvalues)]
    values.sort()
    values.reverse()

    new_values = []
    for i, vals in enumerate(values):
        rank = n - i
        pvalue, index = vals
        new_values.append((n / rank) * pvalue)

    for i in range(0, n - 1):
        if new_values[i] < new_values[i + 1]:
            new_values[i + 1] = new_values[i]

    for i, vals in enumerate(values):
        pvalue, index = vals
        new_pvalues[index] = min(new_values[i], 1.0)

    return new_pvalues


def mad_lower_mask(values: pd.Series, nmads: float, log1p: bool = False) -> pd.Series:
    x = values.astype(float).copy()
    if log1p:
        x = np.log1p(x)

    med = np.median(x)
    mad = np.median(np.abs(x - med))

    if mad == 0:
        return pd.Series([True] * len(values), index=values.index)

    lower_bound = med - nmads * mad
    keep = x >= lower_bound
    return pd.Series(keep, index=values.index)


def mad_upper_mask(values: pd.Series, nmads: float) -> pd.Series:
    x = values.astype(float).copy()

    med = np.median(x)
    mad = np.median(np.abs(x - med))

    if mad == 0:
        return pd.Series([True] * len(values), index=values.index)

    upper_bound = med + nmads * mad
    keep = x <= upper_bound
    return pd.Series(keep, index=values.index)


def print_summaries(adata, label: str):
    print(f"\n{label} summary:")
    print(adata)

    qc_cols = ["n_genes_by_counts", "total_counts", "pct_counts_mt"]
    present_qc_cols = [col for col in qc_cols if col in adata.obs.columns]
    if present_qc_cols:
        print("\nQC metric summary:")
        print(adata.obs[present_qc_cols].describe())

    meta_cols = ["Run", "Donor", "Age", "Menopause", "Parity", "Ethnicity"]
    present_meta_cols = [col for col in meta_cols if col in adata.obs.columns]
    if present_meta_cols:
        print("\nUnique metadata values attached to cells:")
        print(adata.obs[present_meta_cols].drop_duplicates())


# ----------------------------
# Main processing steps
# ----------------------------
def read_and_attach_metadata(run_id: str, matrix_dir: Path, meta: pd.DataFrame):
    print(f"Reading 10x matrix for sample: {run_id}")
    adata = sc.read_10x_mtx(
        matrix_dir,
        var_names="gene_symbols",
        cache=True
    )
    adata.var_names_make_unique()

    print("Making cell barcodes sample-specific")
    adata.obs_names = [f"{run_id}_{barcode}" for barcode in adata.obs_names]

    print("Adding sample identifier")
    adata.obs["Run"] = run_id

    print("Attaching metadata to adata.obs")
    meta_row = get_metadata_row(meta, run_id)
    for col in ["Donor", "Age", "Menopause", "Parity", "Ethnicity"]:
        adata.obs[col] = meta_row[col]

    print("Adding provenance fields")
    adata.uns["dataset"] = "Gray_2022"
    adata.uns["run_id"] = run_id
    adata.uns["input_type"] = "cellranger_filtered_feature_bc_matrix"
    adata.uns["metadata_file"] = str(METADATA_FILE)
    adata.uns["emptydrops_applied"] = False
    adata.uns["emptydrops_reason_skipped"] = "Started from Cell Ranger filtered_feature_bc_matrix"

    return adata


def add_qc_metrics(adata):
    print("Annotating mitochondrial genes")
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")

    print("Calculating QC metrics")
    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt"],
        percent_top=[20],
        log1p=False,
        inplace=True
    )
    return adata


def rough_filter_cells(adata):
    print("Applying rough initial QC filters")
    print(f"- Keep cells with total_counts >= {MIN_COUNTS}")
    print(f"- Keep cells with pct_counts_mt <= {MAX_MT_PCT}")

    n_before = adata.n_obs

    keep_mask = (
        (adata.obs["total_counts"] >= MIN_COUNTS) &
        (adata.obs["pct_counts_mt"] <= MAX_MT_PCT)
    )

    removed_low_counts = int((adata.obs["total_counts"] < MIN_COUNTS).sum())
    removed_high_mt = int((adata.obs["pct_counts_mt"] > MAX_MT_PCT).sum())
    removed_total = int((~keep_mask).sum())

    adata_filt = adata[keep_mask].copy()

    n_after = adata_filt.n_obs
    removed_pct = (removed_total / n_before) * 100 if n_before > 0 else 0.0

    print("\nRough filtering summary:")
    print(f"- Cells before filtering:   {n_before}")
    print(f"- Cells after filtering:    {n_after}")
    print(f"- Cells removed:            {removed_total}")
    print(f"- Percent removed:          {removed_pct:.2f}%")
    print(f"- Cells below min counts:   {removed_low_counts}")
    print(f"- Cells above max mt:       {removed_high_mt}")

    adata_filt.uns["rough_filtering"] = {
        "min_total_counts": MIN_COUNTS,
        "max_pct_counts_mt": MAX_MT_PCT,
        "cells_before": int(n_before),
        "cells_after": int(n_after),
        "cells_removed": int(removed_total),
        "percent_removed": float(removed_pct),
    }

    return adata_filt


def run_scrublet_overcluster(adata):
    print("Running Scrublet")
    counts_matrix = adata.X
    if not hasattr(counts_matrix, "tocsr"):
        counts_matrix = np.asarray(counts_matrix)

    scrub = scr.Scrublet(
        counts_matrix,
        expected_doublet_rate=SCRUBLET_EXPECTED_DOUBLET_RATE
    )
    doublet_scores, predicted_doublets = scrub.scrub_doublets(verbose=False)

    adata.obs["scrublet_score"] = doublet_scores
    adata.obs["scrublet_predicted_raw"] = predicted_doublets.astype(bool)

    print("Preparing temporary AnnData for over-clustering")
    adata_tmp = adata.copy()

    # Temporary preprocessing only for over-clustering
    sc.pp.filter_genes(adata_tmp, min_cells=3)
    sc.pp.normalize_total(adata_tmp, target_sum=1e4)
    sc.pp.log1p(adata_tmp)
    sc.pp.highly_variable_genes(
        adata_tmp,
        min_mean=0.0125,
        max_mean=3,
        min_disp=0.5
    )
    adata_tmp = adata_tmp[:, adata_tmp.var["highly_variable"]].copy()
    sc.pp.scale(adata_tmp, max_value=10)
    sc.tl.pca(adata_tmp, svd_solver="arpack")
    sc.pp.neighbors(adata_tmp)

    # Initial Leiden clustering
    sc.tl.leiden(
        adata_tmp,
        key_added="leiden",
        flavor="igraph",
        directed=False,
        n_iterations=2
    )
    adata_tmp.obs["leiden"] = adata_tmp.obs["leiden"].astype("category")

    # Reed-like over-clustering by recursively splitting each cluster once
    base_clusters = list(adata_tmp.obs["leiden"].cat.categories)
    final_labels = pd.Series(index=adata_tmp.obs_names, dtype="object")

    for clus in base_clusters:
        sc.tl.leiden(
            adata_tmp,
            restrict_to=("leiden", [clus]),
            key_added="leiden_R",
            flavor="igraph",
            directed=False,
            n_iterations=2
        )

        sublabels = adata_tmp.obs.loc[
            adata_tmp.obs["leiden"] == clus, "leiden_R"
        ].astype(str)

        # make globally unique labels like "0,0", "0,1", ...
        final_labels.loc[sublabels.index] = sublabels.values

    adata_tmp.obs["leiden_over"] = pd.Categorical(final_labels)
    adata_tmp.obs["scrublet_score"] = adata.obs.loc[adata_tmp.obs_names, "scrublet_score"].values

    adata_tmp.obs["scrublet_cluster_score"] = np.nan
    for clus in adata_tmp.obs["leiden_over"].cat.categories:
        mask = adata_tmp.obs["leiden_over"] == clus
        med_score = np.median(adata_tmp.obs.loc[mask, "scrublet_score"])
        adata_tmp.obs.loc[mask, "scrublet_cluster_score"] = med_score

    med = np.median(adata_tmp.obs["scrublet_cluster_score"])
    mask_high = adata_tmp.obs["scrublet_cluster_score"] > med

    if mask_high.sum() == 0:
        mad = 0.0
    else:
        mad = np.median(adata_tmp.obs.loc[mask_high, "scrublet_cluster_score"] - med)

    if mad == 0:
        pvals = np.ones(adata_tmp.n_obs)
    else:
        pvals = 1 - scipy.stats.norm.cdf(
            adata_tmp.obs["scrublet_cluster_score"],
            loc=med,
            scale=1.4826 * mad
        )

    adata_tmp.obs["bh_pval"] = bh(np.asarray(pvals))

    # transfer back to main adata
    adata.obs["scrublet_cluster_score"] = adata_tmp.obs["scrublet_cluster_score"]
    adata.obs["scrublet_bh_pval"] = adata_tmp.obs["bh_pval"]
    adata.obs["predicted_doublet"] = adata.obs["scrublet_bh_pval"] < SCRUBLET_BH_PVAL_THRESHOLD

    n_doublets = int(adata.obs["predicted_doublet"].sum())
    pct_doublets = (n_doublets / adata.n_obs) * 100 if adata.n_obs > 0 else 0.0

    print("\nScrublet over-clustering summary:")
    print(f"- Cells input to Scrublet:      {adata.n_obs}")
    print(f"- Final predicted doublets:     {n_doublets}")
    print(f"- Percent doublets:             {pct_doublets:.2f}%")

    adata.uns["scrublet"] = {
        "expected_doublet_rate": SCRUBLET_EXPECTED_DOUBLET_RATE,
        "bh_pval_threshold": SCRUBLET_BH_PVAL_THRESHOLD,
        "cells_input": int(adata.n_obs),
        "predicted_doublets": int(n_doublets),
        "percent_doublets": float(pct_doublets),
    }

    return adata


def apply_mad_filtering(adata):
    print("Applying MAD-based QC")

    pass_umi = mad_lower_mask(
        adata.obs["total_counts"],
        nmads=UMI_NMADS,
        log1p=True
    )
    pass_detected = mad_lower_mask(
        adata.obs["n_genes_by_counts"],
        nmads=DETECTED_NMADS,
        log1p=True
    )
    pass_mt = mad_upper_mask(
        adata.obs["pct_counts_mt"],
        nmads=MT_NMADS
    )
    pass_scrublet = ~adata.obs["predicted_doublet"]

    adata.obs["pass_umi_mad"] = pass_umi
    adata.obs["pass_detected_mad"] = pass_detected
    adata.obs["pass_mt_mad"] = pass_mt
    adata.obs["pass_scrublet"] = pass_scrublet

    adata.obs["pass_all_qc"] = (
        adata.obs["pass_umi_mad"] &
        adata.obs["pass_detected_mad"] &
        adata.obs["pass_mt_mad"] &
        adata.obs["pass_scrublet"]
    )

    n_before = adata.n_obs
    n_after = int(adata.obs["pass_all_qc"].sum())
    n_removed = n_before - n_after
    removed_pct = (n_removed / n_before) * 100 if n_before > 0 else 0.0

    print("\nMAD-based QC summary:")
    print(f"- Cells before MAD QC:      {n_before}")
    print(f"- Cells after MAD QC:       {n_after}")
    print(f"- Cells removed:            {n_removed}")
    print(f"- Percent removed:          {removed_pct:.2f}%")
    print(f"- Failed UMI MAD:           {int((~pass_umi).sum())}")
    print(f"- Failed detected MAD:      {int((~pass_detected).sum())}")
    print(f"- Failed mito MAD:          {int((~pass_mt).sum())}")
    print(f"- Failed Scrublet:          {int((~pass_scrublet).sum())}")

    adata.uns["mad_filtering"] = {
        "umi_nmads": UMI_NMADS,
        "detected_nmads": DETECTED_NMADS,
        "mt_nmads": MT_NMADS,
        "cells_before": int(n_before),
        "cells_after": int(n_after),
        "cells_removed": int(n_removed),
        "percent_removed": float(removed_pct),
    }

    adata_final = adata[adata.obs["pass_all_qc"]].copy()
    return adata, adata_final


def main():
    global BASE, METADATA_FILE, INTERMEDIATE_OUTPUT_DIR, FINAL_OUTPUT_DIR

    args = parse_args()
    run_id = args.run_id.strip()

    BASE = args.gray_root.resolve()
    METADATA_FILE = (
        args.metadata_file.resolve()
        if args.metadata_file is not None
        else BASE / "metadata" / "merged" / "Gray_2022_merged_metadata.csv"
    )
    INTERMEDIATE_OUTPUT_DIR = (
        BASE / "analysis" / "outputs" / "01_preprocessing_qc" / "intermediate_h5ad"
    )
    FINAL_OUTPUT_DIR = (
        BASE / "analysis" / "outputs" / "01_preprocessing_qc" / "final_qc_h5ad"
    )
    INTERMEDIATE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    matrix_dir = get_matrix_dir(run_id)
    validate_paths(matrix_dir)

    meta = load_metadata(METADATA_FILE)

    # Step 1: read + metadata
    adata = read_and_attach_metadata(run_id, matrix_dir, meta)
    raw_file = INTERMEDIATE_OUTPUT_DIR / f"{run_id}.raw_with_metadata.h5ad"
    print(f"\nSaving raw+metadata AnnData: {raw_file}")
    adata.write(raw_file)

    # Step 2: QC metrics
    adata = add_qc_metrics(adata)
    print_summaries(adata, label="Post-QC-metrics AnnData")
    qc_file = INTERMEDIATE_OUTPUT_DIR / f"{run_id}.qc_metrics.h5ad"
    print(f"\nSaving QC-annotated AnnData: {qc_file}")
    adata.write(qc_file)

    # Step 3: rough filtering
    adata_rough = rough_filter_cells(adata)
    print_summaries(adata_rough, label="Rough-filtered AnnData")
    rough_file = INTERMEDIATE_OUTPUT_DIR / f"{run_id}.rough_filtered.h5ad"
    print(f"\nSaving rough-filtered AnnData: {rough_file}")
    adata_rough.write(rough_file)

    # Step 4: Scrublet + over-clustering
    adata_scrub = run_scrublet_overcluster(adata_rough)
    scrub_file = INTERMEDIATE_OUTPUT_DIR / f"{run_id}.scrublet.h5ad"
    print(f"\nSaving Scrublet-annotated AnnData: {scrub_file}")
    adata_scrub.write(scrub_file)

    # Step 5: MAD-based QC
    adata_scrub, adata_final = apply_mad_filtering(adata_scrub)
    print_summaries(adata_final, label="Final QC-filtered AnnData")
    final_file = FINAL_OUTPUT_DIR / f"{run_id}.final_qc_filtered.h5ad"
    print(f"\nSaving final QC-filtered AnnData: {final_file}")
    adata_final.write(final_file)

    print("\nDone.")


if __name__ == "__main__":
    main()
