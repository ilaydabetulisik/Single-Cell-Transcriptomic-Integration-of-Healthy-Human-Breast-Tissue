#!/usr/bin/env python3
"""Per-sample quality control for single-cell RNA-seq."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scrublet as scr
import scipy.stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--sample-id", required=True)
    p.add_argument("--dataset-name", required=True)
    p.add_argument("--cellranger-out", type=Path, required=True)
    p.add_argument("--samplesheet", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--cellranger-version", default="10.0.0")
    p.add_argument("--reference", default="refdata-gex-GRCh38-2024-A")
    p.add_argument("--min-counts", type=int, default=500)
    p.add_argument("--max-mt-pct", type=float, default=15.0)
    p.add_argument("--umi-nmads", type=float, default=3)
    p.add_argument("--detected-nmads", type=float, default=3)
    p.add_argument("--mt-nmads", type=float, default=3)
    p.add_argument("--doublet-rate", default="0.06", help="numeric fraction; use auto to estimate from cell count")
    p.add_argument("--scrublet-bh-pval", type=float, default=0.10)
    return p.parse_args()


def read_samplesheet(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=";")
    df.columns = df.columns.astype(str).str.strip()
    if "sample_id" not in df.columns:
        raise ValueError("QC samplesheet requires a sample_id column")
    df["sample_id"] = df["sample_id"].astype(str).str.strip()
    return df


def write_atomic(adata, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.h5ad")
    adata.write_h5ad(tmp)
    os.replace(tmp, path)


def bh(pvalues: np.ndarray) -> np.ndarray:
    n = len(pvalues)
    order = np.argsort(pvalues)
    ranked = pvalues[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty(n, dtype=float)
    result[order] = np.minimum(ranked, 1.0)
    return result


def lower_mad(values: pd.Series, nmads: float, log1p: bool = False) -> pd.Series:
    x = values.astype(float).to_numpy()
    if log1p:
        x = np.log1p(x)
    median = np.median(x)
    mad = np.median(np.abs(x - median))
    keep = np.ones(len(x), dtype=bool) if mad == 0 else x >= median - nmads * mad
    return pd.Series(keep, index=values.index)


def upper_mad(values: pd.Series, nmads: float) -> pd.Series:
    x = values.astype(float).to_numpy()
    median = np.median(x)
    mad = np.median(np.abs(x - median))
    keep = np.ones(len(x), dtype=bool) if mad == 0 else x <= median + nmads * mad
    return pd.Series(keep, index=values.index)


def estimate_doublet_rate(n_cells: int) -> float:
    return round(min(n_cells * 8e-6, 0.10), 4)


def run_scrublet_overcluster(adata, expected_rate: float, bh_threshold: float):
    counts = adata.X if hasattr(adata.X, "tocsr") else np.asarray(adata.X)
    scrub = scr.Scrublet(counts, expected_doublet_rate=expected_rate)
    scores, predicted = scrub.scrub_doublets(verbose=False)
    adata.obs["scrublet_score"] = scores
    adata.obs["scrublet_predicted_raw"] = predicted.astype(bool)

    tmp = adata.copy()
    sc.pp.filter_genes(tmp, min_cells=3)
    sc.pp.normalize_total(tmp, target_sum=1e4)
    sc.pp.log1p(tmp)
    sc.pp.highly_variable_genes(tmp, min_mean=0.0125, max_mean=3, min_disp=0.5)
    tmp = tmp[:, tmp.var["highly_variable"]].copy()
    sc.pp.scale(tmp, max_value=10)
    sc.tl.pca(tmp, svd_solver="arpack")
    sc.pp.neighbors(tmp)
    sc.tl.leiden(tmp, key_added="leiden", flavor="igraph", directed=False, n_iterations=2)
    tmp.obs["leiden"] = tmp.obs["leiden"].astype("category")

    labels = pd.Series(index=tmp.obs_names, dtype="object")
    for cluster in tmp.obs["leiden"].cat.categories:
        sc.tl.leiden(
            tmp,
            restrict_to=("leiden", [cluster]),
            key_added="leiden_R",
            flavor="igraph",
            directed=False,
            n_iterations=2,
        )
        subset = tmp.obs.loc[tmp.obs["leiden"] == cluster, "leiden_R"].astype(str)
        labels.loc[subset.index] = subset.values

    tmp.obs["leiden_over"] = pd.Categorical(labels)
    tmp.obs["scrublet_score"] = adata.obs.loc[tmp.obs_names, "scrublet_score"]
    tmp.obs["scrublet_cluster_score"] = np.nan
    for cluster in tmp.obs["leiden_over"].cat.categories:
        mask = tmp.obs["leiden_over"] == cluster
        tmp.obs.loc[mask, "scrublet_cluster_score"] = np.median(tmp.obs.loc[mask, "scrublet_score"])

    median = np.median(tmp.obs["scrublet_cluster_score"])
    high = tmp.obs["scrublet_cluster_score"] > median
    mad = 0.0 if high.sum() == 0 else np.median(tmp.obs.loc[high, "scrublet_cluster_score"] - median)
    if mad == 0:
        pvalues = np.ones(tmp.n_obs)
    else:
        pvalues = 1 - scipy.stats.norm.cdf(
            tmp.obs["scrublet_cluster_score"], loc=median, scale=1.4826 * mad
        )

    tmp.obs["scrublet_bh_pval"] = bh(np.asarray(pvalues))
    adata.obs["scrublet_cluster_score"] = tmp.obs["scrublet_cluster_score"]
    adata.obs["scrublet_bh_pval"] = tmp.obs["scrublet_bh_pval"]
    adata.obs["predicted_doublet"] = adata.obs["scrublet_bh_pval"] < bh_threshold
    adata.uns["scrublet"] = {
        "expected_doublet_rate": expected_rate,
        "bh_pval_threshold": bh_threshold,
        "predicted_doublets": int(adata.obs["predicted_doublet"].sum()),
    }
    return adata


def main() -> None:
    args = parse_args()
    sheet = read_samplesheet(args.samplesheet)
    rows = sheet.loc[sheet["sample_id"] == args.sample_id]
    if len(rows) != 1:
        raise ValueError(f"Expected one metadata row for {args.sample_id}; found {len(rows)}")

    matrix_dir = args.cellranger_out / args.sample_id / "outs" / "filtered_feature_bc_matrix"
    if not matrix_dir.exists():
        raise FileNotFoundError(matrix_dir)

    intermediate = args.output_root / "intermediate_h5ad"
    final_dir = args.output_root / "final_qc_h5ad"
    final_gene_dir = args.output_root / "final_genefiltered_h5ad"
    for directory in (intermediate, final_dir, final_gene_dir):
        directory.mkdir(parents=True, exist_ok=True)

    adata = sc.read_10x_mtx(matrix_dir, var_names="gene_symbols", cache=True)
    adata.var_names_make_unique()
    adata.obs_names = [f"{args.sample_id}_{barcode}" for barcode in adata.obs_names.astype(str)]
    for column, value in rows.iloc[0].items():
        adata.obs[column] = "NA" if pd.isna(value) else str(value)
    adata.obs["Dataset"] = args.dataset_name
    adata.obs["CellRanger_version"] = args.cellranger_version
    adata.obs["Reference"] = args.reference
    adata.uns.update({
        "dataset": args.dataset_name,
        "sample_id": args.sample_id,
        "input_type": "cellranger_filtered_feature_bc_matrix",
        "cellranger_matrix_dir": str(matrix_dir),
        "emptydrops_applied": False,
        "emptydrops_reason_skipped": "Started from Cell Ranger filtered_feature_bc_matrix",
    })
    write_atomic(adata, intermediate / f"{args.sample_id}.raw_with_metadata.h5ad")

    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=[20], log1p=False, inplace=True)
    write_atomic(adata, intermediate / f"{args.sample_id}.qc_metrics.h5ad")

    rough_keep = (adata.obs["total_counts"] >= args.min_counts) & (adata.obs["pct_counts_mt"] <= args.max_mt_pct)
    rough = adata[rough_keep].copy()
    rough.uns["rough_filtering"] = {
        "min_total_counts": args.min_counts,
        "max_pct_counts_mt": args.max_mt_pct,
        "cells_before": int(adata.n_obs),
        "cells_after": int(rough.n_obs),
    }
    write_atomic(rough, intermediate / f"{args.sample_id}.rough_filtered.h5ad")

    rate = estimate_doublet_rate(rough.n_obs) if args.doublet_rate == "auto" else float(args.doublet_rate)
    scrubbed = run_scrublet_overcluster(rough, rate, args.scrublet_bh_pval)
    write_atomic(scrubbed, intermediate / f"{args.sample_id}.scrublet.h5ad")

    scrubbed.obs["pass_umi_mad"] = lower_mad(scrubbed.obs["total_counts"], args.umi_nmads, log1p=True)
    scrubbed.obs["pass_detected_mad"] = lower_mad(scrubbed.obs["n_genes_by_counts"], args.detected_nmads, log1p=True)
    scrubbed.obs["pass_mt_mad"] = upper_mad(scrubbed.obs["pct_counts_mt"], args.mt_nmads)
    scrubbed.obs["pass_scrublet"] = ~scrubbed.obs["predicted_doublet"]
    scrubbed.obs["pass_all_qc"] = (
        scrubbed.obs["pass_umi_mad"]
        & scrubbed.obs["pass_detected_mad"]
        & scrubbed.obs["pass_mt_mad"]
        & scrubbed.obs["pass_scrublet"]
    )
    final = scrubbed[scrubbed.obs["pass_all_qc"]].copy()
    final.uns["mad_filtering"] = {
        "umi_nmads": args.umi_nmads,
        "detected_nmads": args.detected_nmads,
        "mt_nmads": args.mt_nmads,
        "cells_before": int(scrubbed.n_obs),
        "cells_after": int(final.n_obs),
    }
    write_atomic(final, final_dir / f"{args.sample_id}.final_qc_filtered.h5ad")

    before_genes = final.n_vars
    sc.pp.filter_genes(final, min_cells=1)
    final.uns["gene_filtering"] = {
        "applied": True,
        "min_cells": 1,
        "genes_before": int(before_genes),
        "genes_after": int(final.n_vars),
    }
    write_atomic(final, final_gene_dir / f"{args.sample_id}.final_qc_genefiltered.h5ad")


if __name__ == "__main__":
    main()
