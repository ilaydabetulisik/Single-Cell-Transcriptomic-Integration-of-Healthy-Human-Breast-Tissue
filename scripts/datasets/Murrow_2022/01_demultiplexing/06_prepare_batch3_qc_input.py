#!/usr/bin/env python3

"""Reconstruct the historical Batch 3 handoff into the QC pipeline."""

import argparse
import os
from pathlib import Path

import pandas as pd
import scanpy as sc


DEFAULT_ROOT = Path(os.environ["SCRNA_PROJECT_ROOT"]) / "Murrow_2022"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--murrow-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    rematch = args.murrow_root / "analysis/demultiplexing/rds_rematch/output"
    input_path = rematch / "Murrow_batch3_GSM_SELECTED_RM_DONORS.h5ad"
    output_path = (
        args.murrow_root
        / "cellranger/out/Murrow_batch3_rematched_final/Murrow_batch3_matrix.h5ad"
    )
    summary_path = (
        args.murrow_root
        / "analysis/outputs/01_demultiplexing/tables/batch3_qc_input_summary.csv"
    )

    if not input_path.exists():
        raise FileNotFoundError(input_path)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; use --overwrite to replace it: {output_path}")

    adata = sc.read_h5ad(input_path)
    if "top_barcode_fraction" not in adata.obs:
        raise KeyError("Missing required obs column: top_barcode_fraction")

    fraction = pd.to_numeric(adata.obs["top_barcode_fraction"], errors="coerce")
    keep = fraction.notna()
    removed = adata.obs.loc[~keep, "inferred_sample"].value_counts(dropna=False)
    filtered = adata[keep].copy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    filtered.write_h5ad(output_path)

    rows = [
        {"metric": "cells_input", "value": int(adata.n_obs)},
        {"metric": "cells_output", "value": int(filtered.n_obs)},
        {"metric": "cells_removed_missing_top_barcode_fraction", "value": int((~keep).sum())},
    ]
    rows.extend(
        {"metric": f"removed_donor_{donor}", "value": int(count)}
        for donor, count in removed.items()
    )
    pd.DataFrame(rows).to_csv(summary_path, index=False)

    print(f"Input:  {input_path} ({adata.n_obs:,} cells)")
    print(f"Output: {output_path} ({filtered.n_obs:,} cells)")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
