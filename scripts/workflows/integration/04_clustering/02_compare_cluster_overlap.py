#!/usr/bin/env python3
import argparse
from pathlib import Path

import anndata as ad
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def main():
    p = argparse.ArgumentParser(description="Compare Harmony and scVI clusters using shared cell barcodes.")
    p.add_argument("--harmony", required=True)
    p.add_argument("--scvi", required=True)
    p.add_argument("--cluster-key", default="leiden_0_5")
    p.add_argument("--outdir", required=True)
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Reading obs tables in backed mode...", flush=True)
    h = ad.read_h5ad(args.harmony, backed="r")
    s = ad.read_h5ad(args.scvi, backed="r")
    if args.cluster_key not in h.obs or args.cluster_key not in s.obs:
        raise RuntimeError(f"Missing {args.cluster_key} in one of the objects")

    h_labels = h.obs[args.cluster_key].astype(str)
    s_labels = s.obs[args.cluster_key].astype(str)
    shared = h_labels.index.intersection(s_labels.index, sort=False)
    print(f"Harmony cells: {len(h_labels):,}", flush=True)
    print(f"scVI cells: {len(s_labels):,}", flush=True)
    print(f"Exact shared barcodes: {len(shared):,}", flush=True)
    if len(shared) == 0:
        raise RuntimeError("No exact shared obs_names. Barcode formatting must be harmonized before comparison.")

    pairs = pd.DataFrame({
        "harmony_cluster": h_labels.loc[shared].to_numpy(),
        "scvi_cluster": s_labels.loc[shared].to_numpy(),
    }, index=shared)
    pairs.index.name = "cell_barcode"
    pairs.to_csv(outdir / "shared_cell_cluster_assignments.csv.gz", compression="gzip")

    counts = pd.crosstab(pairs["harmony_cluster"], pairs["scvi_cluster"])
    counts.to_csv(outdir / "harmony_by_scvi_cluster_overlap_counts.csv")
    row_fraction = counts.div(counts.sum(axis=1), axis=0)
    row_fraction.to_csv(outdir / "harmony_to_scvi_overlap_row_fraction.csv")
    col_fraction = counts.div(counts.sum(axis=0), axis=1)
    col_fraction.to_csv(outdir / "harmony_to_scvi_overlap_column_fraction.csv")

    best_h_to_s = pd.DataFrame({
        "harmony_cluster": counts.index,
        "best_scvi_cluster": row_fraction.idxmax(axis=1).values,
        "fraction_of_harmony_cluster": row_fraction.max(axis=1).values,
        "n_shared_cells": counts.sum(axis=1).values,
    })
    best_h_to_s.to_csv(outdir / "best_scvi_match_for_each_harmony_cluster.csv", index=False)

    best_s_to_h = pd.DataFrame({
        "scvi_cluster": counts.columns,
        "best_harmony_cluster": col_fraction.idxmax(axis=0).values,
        "fraction_of_scvi_cluster": col_fraction.max(axis=0).values,
        "n_shared_cells": counts.sum(axis=0).values,
    })
    best_s_to_h.to_csv(outdir / "best_harmony_match_for_each_scvi_cluster.csv", index=False)

    metrics = pd.DataFrame([{
        "n_harmony_cells": len(h_labels),
        "n_scvi_cells": len(s_labels),
        "n_shared_barcodes": len(shared),
        "shared_fraction_harmony": len(shared) / len(h_labels),
        "shared_fraction_scvi": len(shared) / len(s_labels),
        "adjusted_rand_index": adjusted_rand_score(pairs.harmony_cluster, pairs.scvi_cluster),
        "normalized_mutual_information": normalized_mutual_info_score(pairs.harmony_cluster, pairs.scvi_cluster),
    }])
    metrics.to_csv(outdir / "harmony_scvi_cluster_agreement_metrics.csv", index=False)
    print(metrics.to_string(index=False), flush=True)
    print("Saved overlap outputs to", outdir, flush=True)


if __name__ == "__main__":
    main()
