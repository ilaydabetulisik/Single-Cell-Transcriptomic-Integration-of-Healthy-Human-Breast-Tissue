#!/usr/bin/env python3

import os
from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc

BASE = Path(os.environ["SCRNA_PROJECT_ROOT"]) / "Murrow_2022/cellranger"
MATRIX_DIR = BASE / "out" / "Murrow_batch3_GSM" / "outs" / "filtered_feature_bc_matrix"
WORK = BASE.parent / "analysis" / "demultiplexing" / "rds_rematch"
OUTPUT = WORK / "output"
OUTPUT.mkdir(parents=True, exist_ok=True)

BARCODE_COUNTS = WORK / "batch3_live_barcode_counts.tsv"

OUT_FULL_H5AD = OUTPUT / "Murrow_batch3_GSM_with_barcode_rds_metadata_FULL.h5ad"
OUT_MATCHED_H5AD = OUTPUT / "Murrow_batch3_GSM_with_barcode_rds_metadata_MATCHED_ONLY.h5ad"
OUT_OBS_CSV = OUTPUT / "Murrow_batch3_GSM_obs_with_barcode_rds_metadata.csv"

print("Reading Cell Ranger matrix...")
adata = sc.read_10x_mtx(
    MATRIX_DIR,
    var_names="gene_symbols",
    cache=False
)
adata.var_names_make_unique()

print(f"Cell Ranger matrix: {adata.n_obs} cells x {adata.n_vars} genes")

print("Reading barcode count RDS export...")
bc = pd.read_csv(BARCODE_COUNTS, sep="\t")

if "barcode_clean" not in bc.columns:
    raise ValueError("barcode_clean column not found in barcode count table.")

bc = bc.set_index("barcode_clean")
bc.index = bc.index.astype(str)

print(f"Barcode count table: {bc.shape[0]} barcodes x {bc.shape[1]} barcode-count columns")

adata.obs["cellranger_barcode"] = adata.obs_names.astype(str)
adata.obs["barcode_clean"] = adata.obs["cellranger_barcode"].str.replace(r"-[0-9]+$", "", regex=True)

print("Merging barcode count table into adata.obs...")
bc_sub = bc.reindex(adata.obs["barcode_clean"].values)

adata.obs["paper_barcode_matched"] = ~bc_sub.isna().all(axis=1).values

n_matched = int(adata.obs["paper_barcode_matched"].sum())
n_total = adata.n_obs

print(f"Matched cells: {n_matched} / {n_total}")
print(f"Matched fraction: {n_matched / n_total:.6f}")

# Add barcode count columns
for col in bc_sub.columns:
    adata.obs[col] = bc_sub[col].values

# Compute dominant barcode-count column per cell
bar_cols = list(bc_sub.columns)
arr = bc_sub.to_numpy(dtype=float)
valid = ~np.isnan(arr).all(axis=1)

arr_for_rank = np.where(np.isnan(arr), -np.inf, arr)
top_idx = np.argmax(arr_for_rank, axis=1)

sorted_arr = np.sort(arr_for_rank, axis=1)
top_count = sorted_arr[:, -1]
second_count = sorted_arr[:, -2] if arr.shape[1] >= 2 else np.full(arr.shape[0], np.nan)

total_count = np.nansum(arr, axis=1)

top_barcode = np.array([bar_cols[i] for i in top_idx], dtype=object)

top_barcode[~valid] = pd.NA
top_count[~valid] = np.nan
second_count[~valid] = np.nan
total_count[~valid] = np.nan

adata.obs["top_barcode"] = top_barcode
adata.obs["top_barcode_count"] = top_count
adata.obs["second_barcode_count"] = second_count
adata.obs["total_barcode_count"] = total_count
adata.obs["top_barcode_fraction"] = adata.obs["top_barcode_count"] / adata.obs["total_barcode_count"]

print("\nTop barcode counts among matched cells:")
print(adata.obs.loc[adata.obs["paper_barcode_matched"], "top_barcode"].value_counts(dropna=False).to_string())

print("\nSaving obs metadata CSV...")
adata.obs.to_csv(OUT_OBS_CSV)

print("Saving full h5ad...")
adata.write_h5ad(OUT_FULL_H5AD)

print("Saving matched-only h5ad...")
adata_matched = adata[adata.obs["paper_barcode_matched"].values].copy()
adata_matched.write_h5ad(OUT_MATCHED_H5AD)

print("\nDone.")
print(f"Saved full h5ad: {OUT_FULL_H5AD}")
print(f"Saved matched-only h5ad: {OUT_MATCHED_H5AD}")
print(f"Saved obs CSV: {OUT_OBS_CSV}")
