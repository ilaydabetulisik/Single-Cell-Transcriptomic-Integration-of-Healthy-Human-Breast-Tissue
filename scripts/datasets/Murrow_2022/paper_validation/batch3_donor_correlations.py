#!/usr/bin/env python3

import os
from pathlib import Path
import pandas as pd

MURROW = Path(os.environ["SCRNA_PROJECT_ROOT"]) / "Murrow_2022"
RESULTS = MURROW / "analysis/outputs/04_paper_validation/detailed_correlations"
SUMMARY_DIR = MURROW / "analysis/outputs/04_paper_validation/summaries"
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "raw": RESULTS / "Murrow_batch3_vs_paper_RM_raw_all_genes_correlations.csv",
    "lognorm": RESULTS / "Murrow_batch3_vs_paper_RM_lognorm_all_genes_correlations.csv",
}

DONOR_COL = "paper_sample"

SUMMARY_OUT = SUMMARY_DIR / "Murrow_batch3_donor_level_correlation_summary.csv"


def summarize(df, data_type):
    rows = []

    for donor, sub in df.groupby(DONOR_COL):
        donor = str(donor)

        out_file = RESULTS / f"Murrow_batch3_{donor}_vs_paper_RM_{data_type}_all_genes_correlations.csv"
        sub.to_csv(out_file, index=False)

        rows.append({
            "processing_unit": f"Murrow_batch3_{donor}",
            "donor": donor,
            "data_type": data_type,
            "n_matched_cells": len(sub),
            "pearson_median": sub["pearson"].median(),
            "pearson_mean": sub["pearson"].mean(),
            "pearson_min": sub["pearson"].min(),
            "pearson_max": sub["pearson"].max(),
            "spearman_median": sub["spearman"].median(),
            "spearman_mean": sub["spearman"].mean(),
            "spearman_min": sub["spearman"].min(),
            "spearman_max": sub["spearman"].max(),
            "per_donor_file": out_file.name,
        })

    return pd.DataFrame(rows)


all_summary = []

for data_type, path in FILES.items():
    if not path.exists():
        print(f"Missing: {path}")
        continue

    df = pd.read_csv(path)

    required = [DONOR_COL, "pearson", "spearman"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns in {path.name}: {missing}")

    summary = summarize(df, data_type)
    all_summary.append(summary)


final_summary = pd.concat(all_summary, ignore_index=True)
final_summary = final_summary.sort_values(["data_type", "donor"])
final_summary.to_csv(SUMMARY_OUT, index=False)

print(final_summary.to_string(index=False))
print(f"\nSaved summary: {SUMMARY_OUT}")
