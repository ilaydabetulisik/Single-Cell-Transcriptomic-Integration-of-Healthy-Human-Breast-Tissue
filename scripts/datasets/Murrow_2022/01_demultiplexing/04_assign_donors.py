#!/usr/bin/env python3

import os
from pathlib import Path
import pandas as pd
import scanpy as sc

WORK = Path(os.environ["SCRNA_PROJECT_ROOT"]) / "Murrow_2022/analysis/demultiplexing/rds_rematch"

IN_H5AD = WORK / "output" / "Murrow_batch3_GSM_with_barcode_rds_metadata_MATCHED_ONLY.h5ad"
MAPPING = WORK / "qc" / "bar_to_RM_mapping_FROM_SHARED_BARCODES.tsv"
RM_METADATA = Path(os.environ["SCRNA_PROJECT_ROOT"]) / "Murrow_2022/analysis/demultiplexing/metadata_deep_inspect/RM_metadata_full.tsv"

OUT_H5AD = WORK / "output" / "Murrow_batch3_GSM_MATCHED_ONLY_BAR_RM_ASSIGNED.h5ad"
OUT_OBS = WORK / "output" / "Murrow_batch3_GSM_MATCHED_ONLY_BAR_RM_ASSIGNED_obs.csv"

print("Reading matched h5ad...")
adata = sc.read_h5ad(IN_H5AD)
print(adata)

print("\nReading BAR -> RM mapping...")
mapping = pd.read_csv(MAPPING, sep="\t")

needed_cols = {"top_barcode", "inferred_sample"}
missing_cols = needed_cols - set(mapping.columns)
if missing_cols:
    raise ValueError(f"Missing columns in mapping file: {missing_cols}")

print(mapping[[
    "top_barcode",
    "inferred_sample",
    "n_cells_with_this_BAR_in_matched_h5ad",
    "best_fraction_ge_0.7",
    "best_sample_consistent_across_cutoffs"
]].to_string(index=False))

# Check BARs match exactly
h5ad_bars = set(adata.obs["top_barcode"].astype(str).unique())
mapping_bars = set(mapping["top_barcode"].astype(str).unique())

print("\nBAR check:")
print("BARs in h5ad:", len(h5ad_bars), sorted(h5ad_bars))
print("BARs in mapping:", len(mapping_bars), sorted(mapping_bars))
print("Only in h5ad:", sorted(h5ad_bars - mapping_bars))
print("Only in mapping:", sorted(mapping_bars - h5ad_bars))

if h5ad_bars != mapping_bars:
    raise ValueError("BARs in h5ad and mapping do not match exactly.")

# Add inferred RM sample
bar_to_rm = dict(zip(mapping["top_barcode"].astype(str), mapping["inferred_sample"].astype(str)))

adata.obs["inferred_sample"] = adata.obs["top_barcode"].astype(str).map(bar_to_rm)
adata.obs["inferred_sample_batch"] = adata.obs["inferred_sample"].astype(str) + ".Batch_3"

print("\nAssigned sample counts:")
print(adata.obs["inferred_sample"].value_counts().sort_index().to_string())

# Add sample-level metadata from RM metadata
print("\nReading RM metadata...")
meta = pd.read_csv(RM_METADATA, sep="\t")
b3 = meta[meta["Batch"].astype(str) == "Batch_3"].copy()

sample_meta = (
    b3[[
        "Sample", "Sample.Batch", "Age", "BMI", "Obesity",
        "Parity", "Parity.Y.N", "HC_use"
    ]]
    .drop_duplicates()
    .rename(columns={
        "Sample": "inferred_sample",
        "Sample.Batch": "inferred_sample_batch",
        "Age": "sample_Age",
        "BMI": "sample_BMI",
        "Obesity": "sample_Obesity",
        "Parity": "sample_Parity",
        "Parity.Y.N": "sample_Parity_Y_N",
        "HC_use": "sample_HC_use",
    })
)

print("\nSample metadata table:")
print(sample_meta.sort_values("inferred_sample").to_string(index=False))

obs = adata.obs.reset_index(names="cell_barcode_index")
obs = obs.merge(
    sample_meta,
    on=["inferred_sample", "inferred_sample_batch"],
    how="left"
)
obs = obs.set_index("cell_barcode_index")
adata.obs = obs

print("\nMissing metadata check:")
print(adata.obs[[
    "inferred_sample",
    "sample_Age",
    "sample_BMI",
    "sample_Obesity",
    "sample_Parity",
    "sample_Parity_Y_N",
    "sample_HC_use"
]].isna().sum().to_string())

print("\nFinal object:")
print(adata)

print("\nSaving outputs...")
adata.write_h5ad(OUT_H5AD)
adata.obs.to_csv(OUT_OBS)

print("Saved h5ad:", OUT_H5AD)
print("Saved obs csv:", OUT_OBS)
