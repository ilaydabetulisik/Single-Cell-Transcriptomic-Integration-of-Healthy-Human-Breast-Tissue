#!/usr/bin/env python3

import os
from pathlib import Path
import pandas as pd

WORK = Path(os.environ["SCRNA_PROJECT_ROOT"]) / "Murrow_2022/analysis/demultiplexing/rds_rematch"

OBS_FILE = WORK / "output" / "Murrow_batch3_GSM_obs_with_barcode_rds_metadata.csv"
RM_METADATA = Path(os.environ["SCRNA_PROJECT_ROOT"]) / "Murrow_2022/analysis/demultiplexing/metadata_deep_inspect/RM_metadata_full.tsv"

OUT_MAPPING = WORK / "qc" / "bar_to_RM_mapping_FROM_SHARED_BARCODES.tsv"
OUT_CROSSTAB_ALL = WORK / "qc" / "bar_to_RM_crosstab_all_shared_barcodes.tsv"
OUT_CROSSTAB_HIGHCONF = WORK / "qc" / "bar_to_RM_crosstab_top_fraction_ge_0.7.tsv"
OUT_SHARED = WORK / "qc" / "shared_barcodes_with_BAR_and_RM_assignment.tsv"

print("Reading barcode-RDS obs metadata...")
obs = pd.read_csv(OBS_FILE, index_col=0)

print("Reading paper RM metadata...")
meta = pd.read_csv(RM_METADATA, sep="\t")

b3 = meta[meta["Batch"].astype(str) == "Batch_3"].copy()

b3["barcode_clean"] = (
    b3["rownames_original"].astype(str)
    .str.replace(r"^V3\.RMs_", "", regex=True)
    .str.replace(r"-[0-9]+$", "", regex=True)
)

# Merge barcode-RDS top_barcode with paper sample metadata via shared cell barcode
shared = obs.merge(
    b3[[
        "barcode_clean", "Sample", "Sample.Batch", "Sort",
        "Age", "BMI", "Obesity", "Parity", "Parity.Y.N", "HC_use", "Type"
    ]],
    on="barcode_clean",
    how="inner"
)

print(f"Shared barcode cells: {shared.shape[0]}")

if shared.shape[0] == 0:
    raise ValueError("No shared barcodes found between barcode RDS obs and paper metadata.")

shared.to_csv(OUT_SHARED, sep="\t", index=False)

# All shared cells crosstab
ct_all = pd.crosstab(shared["top_barcode"], shared["Sample"])
ct_all.to_csv(OUT_CROSSTAB_ALL, sep="\t")

# High-confidence subset crosstab
high = shared[shared["top_barcode_fraction"] >= 0.7].copy()
ct_high = pd.crosstab(high["top_barcode"], high["Sample"])
ct_high.to_csv(OUT_CROSSTAB_HIGHCONF, sep="\t")

print(f"High-confidence shared cells, top_barcode_fraction >= 0.7: {high.shape[0]}")

# Build mapping summary across multiple confidence cutoffs
cutoffs = {
    "all": None,
    "ge_0.5": 0.5,
    "ge_0.7": 0.7,
    "ge_0.8": 0.8,
    "ge_0.9": 0.9,
}

rows = []

bar_counts_in_h5ad = obs["top_barcode"].value_counts()
paper_sample_counts = b3["Sample"].value_counts()

for bar in sorted(shared["top_barcode"].dropna().unique()):
    row = {"top_barcode": bar}

    # H5AD total cells assigned to this BAR
    row["n_cells_with_this_BAR_in_matched_h5ad"] = int(bar_counts_in_h5ad.get(bar, 0))

    for label, cutoff in cutoffs.items():
        if cutoff is None:
            sub = shared[shared["top_barcode"] == bar].copy()
        else:
            sub = shared[
                (shared["top_barcode"] == bar) &
                (shared["top_barcode_fraction"] >= cutoff)
            ].copy()

        if sub.shape[0] == 0:
            row[f"best_sample_{label}"] = pd.NA
            row[f"best_n_{label}"] = 0
            row[f"total_shared_cells_{label}"] = 0
            row[f"best_fraction_{label}"] = pd.NA
            continue

        counts = sub["Sample"].value_counts()
        best_sample = counts.index[0]
        best_n = int(counts.iloc[0])
        total = int(counts.sum())
        frac = best_n / total

        row[f"best_sample_{label}"] = best_sample
        row[f"best_n_{label}"] = best_n
        row[f"total_shared_cells_{label}"] = total
        row[f"best_fraction_{label}"] = frac

    # Final inferred sample: use high-confidence ge_0.7 if available, otherwise all
    final_sample = row["best_sample_ge_0.7"]
    if pd.isna(final_sample):
        final_sample = row["best_sample_all"]

    row["inferred_sample"] = final_sample
    row["paper_metadata_sample_cell_count"] = int(paper_sample_counts.get(final_sample, 0))

    rows.append(row)

mapping = pd.DataFrame(rows)

# Consistency checks: same best sample across thresholds
best_cols = [
    "best_sample_all",
    "best_sample_ge_0.5",
    "best_sample_ge_0.7",
    "best_sample_ge_0.8",
    "best_sample_ge_0.9",
]

def consistent_best(row):
    vals = [row[c] for c in best_cols if pd.notna(row[c])]
    return len(set(vals)) == 1

mapping["best_sample_consistent_across_cutoffs"] = mapping.apply(consistent_best, axis=1)

# Flag lower-confidence all-shared mapping, but final can still be reliable if high-confidence subsets agree
mapping["all_shared_best_fraction_ge_0.75"] = mapping["best_fraction_all"] >= 0.75
mapping["ge_0.7_best_fraction_ge_0.95"] = mapping["best_fraction_ge_0.7"] >= 0.95

mapping = mapping.sort_values("top_barcode")
mapping.to_csv(OUT_MAPPING, sep="\t", index=False)

print("\nFinal BAR -> RM mapping:")
print(mapping[[
    "top_barcode",
    "inferred_sample",
    "n_cells_with_this_BAR_in_matched_h5ad",
    "paper_metadata_sample_cell_count",
    "best_fraction_all",
    "best_fraction_ge_0.5",
    "best_fraction_ge_0.7",
    "best_fraction_ge_0.8",
    "best_fraction_ge_0.9",
    "best_sample_consistent_across_cutoffs"
]].to_string(index=False))

print("\nSaved:")
print(OUT_MAPPING)
print(OUT_CROSSTAB_ALL)
print(OUT_CROSSTAB_HIGHCONF)
print(OUT_SHARED)
