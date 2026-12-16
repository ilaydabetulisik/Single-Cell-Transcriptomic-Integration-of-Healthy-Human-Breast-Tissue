#!/usr/bin/env python3

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.stats import pearsonr, spearmanr

# =========================
# Paths
# =========================
BASE = os.path.join(os.environ["SCRNA_PROJECT_ROOT"], "Gray_2022")

PAPER_COUNTS = os.path.join(
    BASE,
    "analysis",
    "inputs",
    "04_paper_validation",
    "paper_matrix",
    "GSE180878_Li_Brugge_10XscRNAseq_GeneCellMatrix_RNAcounts_human.csv.gz"
)

OUR_H5AD = os.path.join(
    BASE,
    "FINAL",
    "h5ad",
    "Gray_2022_SRR15254360_final_QC_genefiltered.h5ad"
)

OUTDIR = os.path.join(
    BASE,
    "analysis",
    "outputs",
    "04_paper_validation",
    "tables"
)
os.makedirs(OUTDIR, exist_ok=True)

PAPER_PREFIX = "RM-A"
OUR_PREFIX = "SRR15254360"
N_TOP_HVG = 2000

# =========================
# Helpers
# =========================
def extract_paper_barcode(cell_id: str) -> str:
    return cell_id.split("_", 1)[1]

def extract_our_barcode(cell_id: str) -> str:
    x = cell_id.split("_", 1)[1]
    if x.endswith("-1"):
        x = x[:-2]
    return x

def compute_correlations(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan
    return pearsonr(x, y)[0], spearmanr(x, y)[0]

def dense_row(X, idx):
    x = X[idx, :]
    if sparse.issparse(x):
        return x.toarray().ravel()
    return np.asarray(x).ravel()

def normalize_log1p_adata(adata):
    ad = adata.copy()
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    return ad

def normalize_log1p_df_genes_x_cells(df):
    # df: genes x cells
    arr = df.to_numpy(dtype=float)
    col_sums = arr.sum(axis=0, keepdims=True)
    col_sums[col_sums == 0] = 1.0
    arr = arr / col_sums * 1e4
    arr = np.log1p(arr)
    return pd.DataFrame(arr, index=df.index, columns=df.columns)

def compute_hvg_mask_adata(adata, n_top_genes=2000):
    ad = adata.copy()
    sc.pp.highly_variable_genes(ad, flavor="seurat", n_top_genes=n_top_genes)
    return pd.Series(ad.var["highly_variable"].values, index=ad.var_names)

def compute_hvg_mask_paper_from_df(df_genes_x_cells, n_top_genes=2000):
    # df: genes x cells
    ad = sc.AnnData(X=df_genes_x_cells.T.values)
    ad.obs_names = df_genes_x_cells.columns.astype(str)
    ad.var_names = df_genes_x_cells.index.astype(str)
    sc.pp.highly_variable_genes(ad, flavor="seurat", n_top_genes=n_top_genes)
    return pd.Series(ad.var["highly_variable"].values, index=ad.var_names)

def run_pairwise_correlations(paper_df, our_adata, mode_label):
    # paper_df: genes x cells
    # our_adata: cells x genes
    paper_barcode_to_cell = {extract_paper_barcode(c): c for c in paper_df.columns}
    our_barcode_to_cell = {extract_our_barcode(c): c for c in our_adata.obs_names}

    shared_barcodes = sorted(set(paper_barcode_to_cell) & set(our_barcode_to_cell))
    shared_genes = sorted(set(paper_df.index) & set(our_adata.var_names))

    if len(shared_barcodes) == 0:
        raise ValueError(f"[{mode_label}] No matched barcodes found.")
    if len(shared_genes) == 0:
        raise ValueError(f"[{mode_label}] No shared genes found.")

    paper_sub = paper_df.loc[shared_genes].copy()
    our_sub = our_adata[:, shared_genes].copy()
    our_cell_to_idx = {c: i for i, c in enumerate(our_sub.obs_names)}

    rows = []
    for i, bc in enumerate(shared_barcodes, start=1):
        paper_cell = paper_barcode_to_cell[bc]
        our_cell = our_barcode_to_cell[bc]

        x = paper_sub[paper_cell].to_numpy(dtype=float)
        y = dense_row(our_sub.X, our_cell_to_idx[our_cell])

        pearson_val, spearman_val = compute_correlations(x, y)

        rows.append({
            "mode": mode_label,
            "barcode": bc,
            "paper_cell": paper_cell,
            "our_cell": our_cell,
            "n_shared_genes": len(shared_genes),
            "pearson": pearson_val,
            "spearman": spearman_val,
        })

        if i % 500 == 0:
            print(f"[{mode_label}] processed {i}/{len(shared_barcodes)} matched cells")

    corr_df = pd.DataFrame(rows)
    summary_df = pd.DataFrame([{
        "mode": mode_label,
        "paper_sample": PAPER_PREFIX,
        "our_sample": OUR_PREFIX,
        "n_matched_cells": int(len(shared_barcodes)),
        "n_shared_genes": int(len(shared_genes)),
        "median_pearson": float(corr_df["pearson"].median(skipna=True)),
        "mean_pearson": float(corr_df["pearson"].mean(skipna=True)),
        "median_spearman": float(corr_df["spearman"].median(skipna=True)),
        "mean_spearman": float(corr_df["spearman"].mean(skipna=True)),
    }])

    return corr_df, summary_df

# =========================
# Load base data
# =========================
print("Loading paper matrix...")
paper = pd.read_csv(PAPER_COUNTS, index_col=0)
paper.index = paper.index.astype(str)
paper.columns = paper.columns.astype(str)
paper_cols = [c for c in paper.columns if c.startswith(f"{PAPER_PREFIX}_")]
paper = paper.loc[:, paper_cols].copy()

print("Loading our h5ad...")
adata = sc.read_h5ad(OUR_H5AD)
adata.var_names = adata.var_names.astype(str)
adata.obs_names = adata.obs_names.astype(str)
our_cells = [c for c in adata.obs_names if c.startswith(f"{OUR_PREFIX}_")]
adata = adata[our_cells].copy()

# initial alignment to shared genes only
base_shared_genes = sorted(set(paper.index) & set(adata.var_names))
paper = paper.loc[base_shared_genes].copy()
adata = adata[:, base_shared_genes].copy()

all_summary = []

# =========================
# 1) Raw counts — all genes
# =========================
mode = "raw_all_genes"
print(f"Running: {mode}")
corr_df, summary_df = run_pairwise_correlations(paper, adata, mode)
corr_df.to_csv(os.path.join(OUTDIR, f"{OUR_PREFIX}_vs_RMA_{mode}_correlations.csv"), index=False)
summary_df.to_csv(os.path.join(OUTDIR, f"{OUR_PREFIX}_vs_RMA_{mode}_summary.csv"), index=False)
all_summary.append(summary_df)

# =========================
# 2) Log-normalized — all genes
# =========================
print("Normalizing...")
paper_log = normalize_log1p_df_genes_x_cells(paper)
adata_log = normalize_log1p_adata(adata)

mode = "lognorm_all_genes"
print(f"Running: {mode}")
corr_df, summary_df = run_pairwise_correlations(paper_log, adata_log, mode)
corr_df.to_csv(os.path.join(OUTDIR, f"{OUR_PREFIX}_vs_RMA_{mode}_correlations.csv"), index=False)
summary_df.to_csv(os.path.join(OUTDIR, f"{OUR_PREFIX}_vs_RMA_{mode}_summary.csv"), index=False)
all_summary.append(summary_df)

# =========================
# 3) Log-normalized — HVG intersection
# =========================
print("Selecting HVGs...")
paper_hvg = compute_hvg_mask_paper_from_df(paper_log, n_top_genes=N_TOP_HVG)
our_hvg = compute_hvg_mask_adata(adata_log, n_top_genes=N_TOP_HVG)

shared_hvg = sorted(set(paper_hvg[paper_hvg].index) & set(our_hvg[our_hvg].index))
print(f"HVG intersection: {len(shared_hvg)}")

if len(shared_hvg) == 0:
    raise ValueError("No genes in HVG intersection.")

paper_log_hvg = paper_log.loc[shared_hvg].copy()
adata_log_hvg = adata_log[:, shared_hvg].copy()

mode = "lognorm_hvg_intersection"
print(f"Running: {mode}")
corr_df, summary_df = run_pairwise_correlations(paper_log_hvg, adata_log_hvg, mode)
corr_df.to_csv(os.path.join(OUTDIR, f"{OUR_PREFIX}_vs_RMA_{mode}_correlations.csv"), index=False)
summary_df.to_csv(os.path.join(OUTDIR, f"{OUR_PREFIX}_vs_RMA_{mode}_summary.csv"), index=False)
all_summary.append(summary_df)

# =========================
# Combined summary
# =========================
combined_summary = pd.concat(all_summary, ignore_index=True)
combined_summary.to_csv(
    os.path.join(OUTDIR, f"{OUR_PREFIX}_vs_RMA_combined_summary.csv"),
    index=False
)

print("\nDone.")
print(combined_summary.to_string(index=False))
