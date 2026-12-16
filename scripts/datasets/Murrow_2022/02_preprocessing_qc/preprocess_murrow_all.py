#!/usr/bin/env python3

from pathlib import Path
import argparse
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.stats
import scanpy as sc
import scrublet as scr


# ----------------------------
# Project paths
# ----------------------------
BASE = Path(os.path.join(os.environ["SCRNA_PROJECT_ROOT"], "Murrow_2022"))

CELLRANGER_OUT = BASE / "cellranger" / "out"

ANALYSIS_DIR = BASE / "analysis"
OUTPUT_DIR = ANALYSIS_DIR / "outputs" / "02_preprocessing_qc" / "h5ad"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH3_H5AD = (
    CELLRANGER_OUT
    / "Murrow_batch3_rematched_final"
    / "Murrow_batch3_matrix.h5ad"
)

MERGED_METADATA = (
    BASE
    / "metadata"
    / "merged"
    / "Murrow_2022_RM_KTB_merged_metadata.csv"
)


# ----------------------------
# Samples
# ----------------------------
sample_table = pd.read_csv(BASE / "metadata" / "individual_samples.tsv", sep="\t", dtype=str)
INDIVIDUAL_SAMPLES = sample_table.set_index("sample_id", verify_integrity=True)["batch"].to_dict()

ALL_TARGETS = ["Murrow_batch3"] + list(INDIVIDUAL_SAMPLES.keys())


# ----------------------------
# QC parameters
# ----------------------------
MIN_COUNTS = 500
MAX_MT_PCT = 15.0

UMI_NMADS = 3
DETECTED_NMADS = 3
MT_NMADS = 3

SCRUBLET_EXPECTED_DOUBLET_RATE = 0.06
SCRUBLET_BH_PVAL_THRESHOLD = 0.10

CELLRANGER_VERSION = "10.0.0"
REFERENCE = "refdata-gex-GRCh38-2024-A"


# ----------------------------
# Harmonized metadata columns
# ----------------------------
HARMONIZED_COLS = [
    "Dataset",
    "Sample",
    "Run",
    "Donor",
    "Sample_type",
    "Batch",
    "Age",
    "Menopause",
    "Parity",
    "Parity_Y_N",
    "Ethnicity",
    "Chemistry",
    "Sequencer",
    "CellRanger_version",
    "Reference",
    "Digestion_time",
    "Technical_replicate_group",
    "Input_type",
]

STRING_COLS = [
    "Dataset",
    "Sample",
    "Run",
    "Donor",
    "Sample_type",
    "Batch",
    "Menopause",
    "Parity_Y_N",
    "Ethnicity",
    "Chemistry",
    "Sequencer",
    "CellRanger_version",
    "Reference",
    "Digestion_time",
    "Technical_replicate_group",
    "Input_type",
]


# ----------------------------
# Argument parser
# ----------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Murrow 2022 QC pipeline for Batch 3 rematched h5ad and "
            "individual Cell Ranger samples."
        )
    )
    parser.add_argument(
        "--only",
        default="all",
        help=(
            "Run only one target, e.g. Murrow_batch3. "
            "Default: all"
        ),
    )
    return parser.parse_args()


# ----------------------------
# General helpers
# ----------------------------
def write_h5ad_atomic(adata, out_file: Path):
    tmp_file = out_file.with_suffix(".tmp.h5ad")
    adata.write(tmp_file)
    os.replace(tmp_file, out_file)


def read_metadata() -> pd.DataFrame:
    if not MERGED_METADATA.exists():
        raise FileNotFoundError(f"Metadata file not found: {MERGED_METADATA}")

    try:
        meta = pd.read_csv(MERGED_METADATA)
        if meta.shape[1] == 1:
            raise ValueError("Only one column detected with comma separator.")
    except Exception:
        meta = pd.read_csv(MERGED_METADATA, sep=";")

    meta.columns = meta.columns.astype(str).str.strip()
    return meta


def require_columns(df: pd.DataFrame, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required metadata columns: {missing}")


def collect_runs(values: pd.Series) -> str:
    vals = sorted(
        set(
            str(v).strip()
            for v in values
            if pd.notna(v) and str(v).strip() != ""
        )
    )
    return ";".join(vals) if vals else "NA"


def first_non_missing(values: pd.Series, default="NA"):
    vals = [
        str(v).strip()
        for v in values
        if pd.notna(v) and str(v).strip() != "" and str(v).strip().lower() != "nan"
    ]
    return vals[0] if vals else default


def parity_to_yes_no(x):
    try:
        val = float(x)
        return "yes" if val > 0 else "no"
    except Exception:
        sx = str(x).strip().lower()
        if sx in ["yes", "y", "parous"]:
            return "yes"
        if sx in ["no", "n", "nulliparous"]:
            return "no"
        return "NA"


def standardize_menopause(x):
    sx = str(x).strip().lower()
    if sx in ["pre", "premenopausal", "pre-menopausal"]:
        return "pre"
    if sx in ["post", "postmenopausal", "post-menopausal"]:
        return "post"
    return "NA"


def normalize_missing_strings(adata):
    for col in STRING_COLS:
        if col not in adata.obs.columns:
            adata.obs[col] = "NA"
        adata.obs[col] = adata.obs[col].astype(object)
        adata.obs[col] = adata.obs[col].where(pd.notna(adata.obs[col]), "NA")
        adata.obs[col] = adata.obs[col].astype(str)
    return adata


def put_harmonized_cols_first(adata):
    other_cols = [c for c in adata.obs.columns if c not in HARMONIZED_COLS]
    adata.obs = adata.obs[HARMONIZED_COLS + other_cols]
    return adata


def print_counts_sanity_check(adata, label: str):
    print(f"\n{label} count sanity check:")

    X = adata.X
    if sp.issparse(X):
        values = X.data
        print("- Sparse matrix: True")
    else:
        values = np.asarray(X).ravel()
        print("- Sparse matrix: False")

    if values.size == 0:
        print("- WARNING: no stored/nonzero values.")
        return

    sample = values[: min(values.size, 100000)]
    integer_like = float(np.isclose(sample, np.round(sample)).mean())

    print(f"- Shape: {adata.n_obs} cells x {adata.n_vars} genes")
    print(f"- Min sampled value: {float(sample.min())}")
    print(f"- Max sampled value: {float(sample.max())}")
    print(f"- Fraction integer-like: {integer_like}")

    if integer_like < 0.95:
        print("WARNING: Matrix may not be raw counts.")


# ----------------------------
# Metadata helpers
# ----------------------------
def get_individual_metadata(meta: pd.DataFrame, donor: str, expected_batch: str) -> dict:
    required = [
        "Run",
        "Donor name",
        "Batch",
        "Age",
        "Parity",
        "Menopause",
        "Sample Name",
        "10x_chemistry",
        "Instrument",
        "sample_type",
    ]
    require_columns(meta, required)

    sub = meta.loc[meta["Donor name"].astype(str) == donor].copy()

    if sub.empty:
        raise ValueError(f"No metadata rows found for donor {donor}")

    sub_batch = sub.loc[sub["Batch"].astype(str) == expected_batch].copy()

    if sub_batch.empty:
        available = sorted(sub["Batch"].astype(str).unique())
        raise ValueError(
            f"No metadata rows found for donor {donor} with batch {expected_batch}. "
            f"Available batches: {available}"
        )

    return {
        "Dataset": "Murrow_2022",
        "Sample": first_non_missing(sub_batch["Sample Name"]),
        "Run": collect_runs(sub_batch["Run"]),
        "Donor": donor,
        "Sample_type": first_non_missing(sub_batch["sample_type"]),
        "Batch": first_non_missing(sub_batch["Batch"]),
        "Age": sub_batch.iloc[0]["Age"],
        "Menopause": standardize_menopause(sub_batch.iloc[0]["Menopause"]),
        "Parity": sub_batch.iloc[0]["Parity"],
        "Parity_Y_N": parity_to_yes_no(sub_batch.iloc[0]["Parity"]),
        "Ethnicity": "NA",
        "Chemistry": first_non_missing(sub_batch["10x_chemistry"]),
        "Sequencer": first_non_missing(sub_batch["Instrument"]),
        "CellRanger_version": CELLRANGER_VERSION,
        "Reference": REFERENCE,
        "Digestion_time": "NA",
        "Technical_replicate_group": "NA",
        "Input_type": "cellranger_filtered_feature_bc_matrix",
        "source_metadata_rows": int(sub_batch.shape[0]),
    }


def get_batch3_metadata(meta: pd.DataFrame) -> dict:
    required = [
        "Run",
        "Batch",
        "Sample Name",
        "10x_chemistry",
        "Instrument",
        "sample_type",
        "Menopause",
    ]
    require_columns(meta, required)

    sub = meta.loc[
        (meta["Batch"].astype(str) == "Batch 3")
        & (meta["Sample Name"].astype(str) == "GSM5955968")
    ].copy()

    if sub.empty:
        raise ValueError("Could not find Batch 3 / GSM5955968 in merged metadata.")

    return {
        "Dataset": "Murrow_2022",
        "Sample": first_non_missing(sub["Sample Name"]),
        "Run": collect_runs(sub["Run"]),
        "Sample_type": first_non_missing(sub["sample_type"]),
        "Batch": first_non_missing(sub["Batch"]),
        "Menopause": standardize_menopause(first_non_missing(sub["Menopause"], "Pre")),
        "Ethnicity": "NA",
        "Chemistry": first_non_missing(sub["10x_chemistry"]),
        "Sequencer": first_non_missing(sub["Instrument"]),
        "CellRanger_version": CELLRANGER_VERSION,
        "Reference": REFERENCE,
        "Digestion_time": "NA",
        "Technical_replicate_group": "NA",
        "Input_type": "rematched_multiplexed_h5ad",
        "source_metadata_rows": int(sub.shape[0]),
    }


# ----------------------------
# QC functions
# ----------------------------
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
        _, index = vals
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
    return pd.Series(x >= lower_bound, index=values.index)


def mad_upper_mask(values: pd.Series, nmads: float) -> pd.Series:
    x = values.astype(float).copy()

    med = np.median(x)
    mad = np.median(np.abs(x - med))

    if mad == 0:
        return pd.Series([True] * len(values), index=values.index)

    upper_bound = med + nmads * mad
    return pd.Series(x <= upper_bound, index=values.index)


def add_qc_metrics(adata):
    print("Annotating mitochondrial genes")
    adata.var["mt"] = adata.var_names.astype(str).str.upper().str.startswith("MT-")

    n_mt = int(adata.var["mt"].sum())
    print(f"- MT genes detected: {n_mt}")

    if n_mt == 0:
        raise ValueError("No mitochondrial genes detected from var_names.")

    print("Calculating QC metrics")
    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt"],
        percent_top=[20],
        log1p=False,
        inplace=True,
    )

    return adata


def rough_filter_cells(adata):
    print("Applying rough initial QC filters")
    print(f"- Keep cells with total_counts >= {MIN_COUNTS}")
    print(f"- Keep cells with pct_counts_mt <= {MAX_MT_PCT}")

    n_before = adata.n_obs

    keep_mask = (
        (adata.obs["total_counts"] >= MIN_COUNTS)
        & (adata.obs["pct_counts_mt"] <= MAX_MT_PCT)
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
    if sp.issparse(counts_matrix):
        counts_matrix = counts_matrix.tocsr()
    else:
        counts_matrix = np.asarray(counts_matrix)

    scrub = scr.Scrublet(
        counts_matrix,
        expected_doublet_rate=SCRUBLET_EXPECTED_DOUBLET_RATE,
    )

    doublet_scores, predicted_doublets = scrub.scrub_doublets(verbose=False)

    adata.obs["scrublet_score"] = doublet_scores
    adata.obs["scrublet_predicted_raw"] = predicted_doublets.astype(bool)

    print("Preparing temporary AnnData for over-clustering")
    adata_tmp = adata.copy()

    sc.pp.filter_genes(adata_tmp, min_cells=3)
    sc.pp.normalize_total(adata_tmp, target_sum=1e4)
    sc.pp.log1p(adata_tmp)
    sc.pp.highly_variable_genes(
        adata_tmp,
        min_mean=0.0125,
        max_mean=3,
        min_disp=0.5,
    )

    adata_tmp = adata_tmp[:, adata_tmp.var["highly_variable"]].copy()

    sc.pp.scale(adata_tmp, max_value=10)
    sc.tl.pca(adata_tmp, svd_solver="arpack")
    sc.pp.neighbors(adata_tmp)

    sc.tl.leiden(
        adata_tmp,
        key_added="leiden",
        flavor="igraph",
        directed=False,
        n_iterations=2,
    )

    adata_tmp.obs["leiden"] = adata_tmp.obs["leiden"].astype("category")

    base_clusters = list(adata_tmp.obs["leiden"].cat.categories)
    final_labels = pd.Series(index=adata_tmp.obs_names, dtype="object")

    for clus in base_clusters:
        sc.tl.leiden(
            adata_tmp,
            restrict_to=("leiden", [clus]),
            key_added="leiden_R",
            flavor="igraph",
            directed=False,
            n_iterations=2,
        )

        sublabels = adata_tmp.obs.loc[
            adata_tmp.obs["leiden"] == clus, "leiden_R"
        ].astype(str)

        final_labels.loc[sublabels.index] = sublabels.values

    adata_tmp.obs["leiden_over"] = pd.Categorical(final_labels)

    adata_tmp.obs["scrublet_score"] = adata.obs.loc[
        adata_tmp.obs_names, "scrublet_score"
    ].values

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
        mad = np.median(
            adata_tmp.obs.loc[mask_high, "scrublet_cluster_score"] - med
        )

    if mad == 0:
        pvals = np.ones(adata_tmp.n_obs)
    else:
        pvals = 1 - scipy.stats.norm.cdf(
            adata_tmp.obs["scrublet_cluster_score"],
            loc=med,
            scale=1.4826 * mad,
        )

    adata_tmp.obs["bh_pval"] = bh(np.asarray(pvals))

    adata.obs["scrublet_cluster_score"] = adata_tmp.obs["scrublet_cluster_score"]
    adata.obs["scrublet_bh_pval"] = adata_tmp.obs["bh_pval"]
    adata.obs["predicted_doublet"] = (
        adata.obs["scrublet_bh_pval"] < SCRUBLET_BH_PVAL_THRESHOLD
    )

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


def apply_mad_filtering_and_gene_filter(adata):
    print("Applying MAD-based QC")

    pass_umi = mad_lower_mask(
        adata.obs["total_counts"],
        nmads=UMI_NMADS,
        log1p=True,
    )

    pass_detected = mad_lower_mask(
        adata.obs["n_genes_by_counts"],
        nmads=DETECTED_NMADS,
        log1p=True,
    )

    pass_mt = mad_upper_mask(
        adata.obs["pct_counts_mt"],
        nmads=MT_NMADS,
    )

    pass_scrublet = ~adata.obs["predicted_doublet"]

    adata.obs["pass_umi_mad"] = pass_umi
    adata.obs["pass_detected_mad"] = pass_detected
    adata.obs["pass_mt_mad"] = pass_mt
    adata.obs["pass_scrublet"] = pass_scrublet

    adata.obs["pass_all_qc"] = (
        adata.obs["pass_umi_mad"]
        & adata.obs["pass_detected_mad"]
        & adata.obs["pass_mt_mad"]
        & adata.obs["pass_scrublet"]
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

    print("Applying final gene filtering: min_cells=1")

    before_cells, before_genes = adata_final.shape
    before_expressed_genes = int((adata_final.X.sum(axis=0) > 0).sum())

    sc.pp.filter_genes(adata_final, min_cells=1)

    after_cells, after_genes = adata_final.shape
    after_expressed_genes = int((adata_final.X.sum(axis=0) > 0).sum())

    adata_final.uns["gene_filtering"] = {
        "applied": True,
        "min_cells": 1,
        "cells_before": int(before_cells),
        "genes_before": int(before_genes),
        "expressed_genes_before": int(before_expressed_genes),
        "cells_after": int(after_cells),
        "genes_after": int(after_genes),
        "expressed_genes_after": int(after_expressed_genes),
    }

    print("\nGene filtering summary:")
    print(f"- Before: {before_cells} cells x {before_genes} genes")
    print(f"- After:  {after_cells} cells x {after_genes} genes")

    return adata, adata_final


# ----------------------------
# Input readers
# ----------------------------
def read_batch3(meta: pd.DataFrame):
    print("\nReading Murrow Batch 3 rematched h5ad")

    if not BATCH3_H5AD.exists():
        raise FileNotFoundError(f"Batch 3 h5ad not found: {BATCH3_H5AD}")

    adata = sc.read_h5ad(BATCH3_H5AD)
    batch3_meta = get_batch3_metadata(meta)

    prefix = "Murrow_batch3_"
    adata.obs_names = [
        x if str(x).startswith(prefix) else f"{prefix}{x}"
        for x in adata.obs_names.astype(str)
    ]
    adata.obs_names_make_unique()

    if "Donor" not in adata.obs.columns:
        if "inferred_sample" in adata.obs.columns:
            adata.obs["Donor"] = adata.obs["inferred_sample"].astype(str)
        else:
            raise ValueError("Batch 3 h5ad has neither Donor nor inferred_sample column.")

    if "Age" not in adata.obs.columns and "sample_Age" in adata.obs.columns:
        adata.obs["Age"] = adata.obs["sample_Age"]

    if "Parity" not in adata.obs.columns and "sample_Parity" in adata.obs.columns:
        adata.obs["Parity"] = adata.obs["sample_Parity"]

    if "Parity_Y_N" not in adata.obs.columns and "sample_Parity_Y_N" in adata.obs.columns:
        adata.obs["Parity_Y_N"] = adata.obs["sample_Parity_Y_N"]

    adata.obs["Dataset"] = batch3_meta["Dataset"]
    adata.obs["Sample"] = batch3_meta["Sample"]
    adata.obs["Run"] = batch3_meta["Run"]
    adata.obs["Sample_type"] = batch3_meta["Sample_type"]
    adata.obs["Batch"] = batch3_meta["Batch"]
    adata.obs["Menopause"] = batch3_meta["Menopause"]
    adata.obs["Ethnicity"] = batch3_meta["Ethnicity"]
    adata.obs["Chemistry"] = batch3_meta["Chemistry"]
    adata.obs["Sequencer"] = batch3_meta["Sequencer"]
    adata.obs["CellRanger_version"] = batch3_meta["CellRanger_version"]
    adata.obs["Reference"] = batch3_meta["Reference"]
    adata.obs["Digestion_time"] = batch3_meta["Digestion_time"]
    adata.obs["Technical_replicate_group"] = batch3_meta["Technical_replicate_group"]
    adata.obs["Input_type"] = batch3_meta["Input_type"]

    adata = normalize_missing_strings(adata)
    adata = put_harmonized_cols_first(adata)

    adata.uns["dataset"] = "Murrow_2022"
    adata.uns["sample_id"] = "Murrow_batch3"
    adata.uns["source_h5ad"] = str(BATCH3_H5AD)
    adata.uns["metadata_file"] = str(MERGED_METADATA)
    adata.uns["metadata_source_rows"] = batch3_meta["source_metadata_rows"]
    adata.uns["input_type"] = "rematched_multiplexed_h5ad"
    adata.uns["cellranger_version"] = CELLRANGER_VERSION
    adata.uns["reference"] = REFERENCE
    adata.uns["emptydrops_applied"] = False
    adata.uns["emptydrops_reason_skipped"] = "Started from Cell Ranger filtered/rematched h5ad"

    return "Murrow_batch3", adata


def read_individual_sample(meta: pd.DataFrame, donor: str, expected_batch: str):
    print(f"\nReading individual sample: {donor}")

    matrix_dir = CELLRANGER_OUT / donor / "outs" / "filtered_feature_bc_matrix"

    if not matrix_dir.exists():
        raise FileNotFoundError(f"Matrix directory not found: {matrix_dir}")

    m = get_individual_metadata(meta, donor, expected_batch)

    adata = sc.read_10x_mtx(
        matrix_dir,
        var_names="gene_symbols",
        cache=True,
    )
    adata.var_names_make_unique()

    adata.obs_names = [f"{donor}_{x}" for x in adata.obs_names.astype(str)]
    adata.obs_names_make_unique()

    for col in HARMONIZED_COLS:
        adata.obs[col] = m.get(col, "NA")

    adata = normalize_missing_strings(adata)
    adata = put_harmonized_cols_first(adata)

    adata.uns["dataset"] = "Murrow_2022"
    adata.uns["sample_id"] = donor
    adata.uns["cellranger_matrix_dir"] = str(matrix_dir)
    adata.uns["metadata_file"] = str(MERGED_METADATA)
    adata.uns["metadata_source_rows"] = m["source_metadata_rows"]
    adata.uns["input_type"] = "cellranger_filtered_feature_bc_matrix"
    adata.uns["cellranger_version"] = CELLRANGER_VERSION
    adata.uns["reference"] = REFERENCE
    adata.uns["emptydrops_applied"] = False
    adata.uns["emptydrops_reason_skipped"] = "Started from Cell Ranger filtered_feature_bc_matrix"

    return donor, adata


# ----------------------------
# Processing
# ----------------------------
def process_one(sample_id: str, adata):
    print("\n" + "=" * 80)
    print(f"Processing sample: {sample_id}")
    print("=" * 80)

    print_counts_sanity_check(adata, sample_id)

    raw_file = OUTPUT_DIR / f"{sample_id}.raw_with_metadata.h5ad"
    qc_file = OUTPUT_DIR / f"{sample_id}.qc_metrics.h5ad"
    rough_file = OUTPUT_DIR / f"{sample_id}.rough_filtered.h5ad"
    scrub_file = OUTPUT_DIR / f"{sample_id}.scrublet.h5ad"
    final_file = OUTPUT_DIR / f"{sample_id}.final_qc_filtered.h5ad"

    print(f"\nSaving raw+metadata AnnData: {raw_file}")
    write_h5ad_atomic(adata, raw_file)

    adata = add_qc_metrics(adata)
    print(f"\nSaving QC-annotated AnnData: {qc_file}")
    write_h5ad_atomic(adata, qc_file)

    adata_rough = rough_filter_cells(adata)
    print(f"\nSaving rough-filtered AnnData: {rough_file}")
    write_h5ad_atomic(adata_rough, rough_file)

    adata_scrub = run_scrublet_overcluster(adata_rough)
    print(f"\nSaving Scrublet-annotated AnnData: {scrub_file}")
    write_h5ad_atomic(adata_scrub, scrub_file)

    _, adata_final = apply_mad_filtering_and_gene_filter(adata_scrub)

    print(f"\nSaving final QC-filtered AnnData: {final_file}")
    write_h5ad_atomic(adata_final, final_file)

    print("\nFinal summary:")
    print(adata_final)

    print("\nUnique harmonized metadata:")
    print(
        adata_final.obs[HARMONIZED_COLS]
        .drop_duplicates()
        .to_string(index=False)
    )

    print(f"\nDone sample: {sample_id}")


def main():
    args = parse_args()
    meta = read_metadata()

    print("Merged metadata loaded:")
    print(meta.shape)
    print(list(meta.columns))

    if args.only != "all":
        if args.only not in ALL_TARGETS:
            raise ValueError(
                f"Unknown target: {args.only}. Available targets: {ALL_TARGETS}"
            )

        if args.only == "Murrow_batch3":
            sample_id, adata = read_batch3(meta)
        else:
            expected_batch = INDIVIDUAL_SAMPLES[args.only]
            sample_id, adata = read_individual_sample(meta, args.only, expected_batch)

        process_one(sample_id, adata)
        print("\nSelected Murrow QC job completed.")
        return

    sample_id, adata = read_batch3(meta)
    process_one(sample_id, adata)

    for donor, expected_batch in INDIVIDUAL_SAMPLES.items():
        sample_id, adata = read_individual_sample(meta, donor, expected_batch)
        process_one(sample_id, adata)

    print("\nAll Murrow QC jobs completed.")


if __name__ == "__main__":
    main()
