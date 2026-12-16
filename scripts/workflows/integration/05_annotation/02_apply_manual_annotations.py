#!/usr/bin/env python3

from pathlib import Path
import argparse
import re

import pandas as pd
import scanpy as sc



def sanitize_filename(x):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(x)).strip("_")


def main():
    parser = argparse.ArgumentParser(
        description="Apply manual cluster annotations to a clustered h5ad object."
    )
    parser.add_argument("--input", required=True, help="Clustered h5ad from 01_cluster_markers_annotation.py.")
    parser.add_argument("--annotation-csv", required=True, help="Filled manual_annotation_template CSV.")
    parser.add_argument("--cluster-key", default="leiden_0_5")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--label", default=None)
    args = parser.parse_args()

    in_h5ad = Path(args.input)
    annotation_csv = Path(args.annotation_csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    label = sanitize_filename(args.label if args.label else in_h5ad.stem)

    print("Reading object:", in_h5ad, flush=True)
    adata = sc.read_h5ad(in_h5ad)

    print("Reading annotations:", annotation_csv, flush=True)
    anno = pd.read_csv(annotation_csv, dtype=str).fillna("")

    required = {"cluster", "broad_annotation", "sub_annotation"}
    missing = required - set(anno.columns)
    if missing:
        raise RuntimeError(f"Annotation CSV missing required columns: {sorted(missing)}")

    if args.cluster_key not in adata.obs.columns:
        raise RuntimeError(f"cluster-key not found in adata.obs: {args.cluster_key}")

    broad_map = dict(zip(anno["cluster"].astype(str), anno["broad_annotation"].astype(str)))
    sub_map = dict(zip(anno["cluster"].astype(str), anno["sub_annotation"].astype(str)))

    clusters = adata.obs[args.cluster_key].astype(str)
    adata.obs["broad_cell_type"] = clusters.map(broad_map).fillna("Unannotated")
    adata.obs["cell_subtype"] = clusters.map(sub_map).fillna("Unannotated")

    if "notes" in anno.columns:
        notes_map = dict(zip(anno["cluster"].astype(str), anno["notes"].astype(str)))
        adata.obs["annotation_notes"] = clusters.map(notes_map).fillna("")
        adata.obs["annotation_confidence"] = (
            adata.obs["annotation_notes"].str.extract(r"^(high|medium|low) confidence", expand=False)
            .fillna("not assigned")
        )

    adata.obs.loc[adata.obs["broad_cell_type"] == "", "broad_cell_type"] = "Unannotated"
    adata.obs.loc[adata.obs["cell_subtype"] == "", "cell_subtype"] = "Unannotated"

    out_h5ad = outdir / f"{label}_annotated.h5ad"
    print("Writing:", out_h5ad, flush=True)
    adata.write_h5ad(out_h5ad, compression="gzip")

    print("DONE", flush=True)
    print("Annotated object:", out_h5ad, flush=True)


if __name__ == "__main__":
    main()
