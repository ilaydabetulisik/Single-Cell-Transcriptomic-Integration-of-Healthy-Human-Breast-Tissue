#!/usr/bin/env python3
"""
Run a full normalization sensitivity grid for the merged scRNA-seq object.

This script compares:
  1. CP10K + log1p + centering/scaling
  2. CPM + log1p + centering/scaling
  3. Analytic Pearson residuals + optional centering/scaling

For each method it runs two HVG settings, by default 3,000 and 5,000 genes, and
two UMAP random seeds. Each run exports cell coordinates.

The original raw-count input h5ad is never modified. The merged object
must store raw counts in adata.X.

This follows the standard Scanpy tutorial logic for count-depth scaling:
normalize_total -> log1p -> highly_variable_genes -> scale -> PCA -> neighbors -> UMAP.
For Pearson residuals it follows Scanpy's experimental Pearson residual workflow:
Pearson-residual HVG selection -> Pearson residual normalization -> PCA -> neighbors -> UMAP.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


METHODS = ["CP10K_log1p", "CPM_log1p", "pearson_residuals"]

def parse_csv_list(x: str, cast=str) -> list:
    return [cast(v.strip()) for v in str(x).split(",") if v.strip()]


def ensure_sparse_csr(adata: sc.AnnData) -> sc.AnnData:
    if sparse.issparse(adata.X):
        adata.X = adata.X.tocsr()
    else:
        adata.X = sparse.csr_matrix(adata.X)
    return adata


def add_log_qc_columns(adata: sc.AnnData) -> None:
    if "total_counts" in adata.obs.columns:
        adata.obs["log1p_total_counts"] = np.log1p(
            pd.to_numeric(adata.obs["total_counts"], errors="coerce").astype(float)
        )
    if "n_genes_by_counts" in adata.obs.columns:
        adata.obs["log1p_n_genes_by_counts"] = np.log1p(
            pd.to_numeric(adata.obs["n_genes_by_counts"], errors="coerce").astype(float)
        )
    if "pct_counts_mt" in adata.obs.columns:
        adata.obs["log1p_pct_counts_mt"] = np.log1p(
            pd.to_numeric(adata.obs["pct_counts_mt"], errors="coerce").astype(float)
        )


def write_json(path: Path, payload: dict) -> None:
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def save_hvg_table(adata: sc.AnnData, out: Path) -> None:
    hvg = adata.var.loc[adata.var["highly_variable"].astype(bool)].copy()
    if "gene_id" in hvg.columns:
        hvg.insert(0, "gene_id_index", hvg.index.astype(str))
    else:
        hvg.insert(0, "gene_id", hvg.index.astype(str))
    hvg.to_csv(out, index=False)


def save_pca_variance(adata: sc.AnnData, out: Path) -> None:
    pca = adata.uns["pca"]
    pd.DataFrame(
        {
            "PC": [f"PC{i + 1}" for i in range(len(pca["variance"]))],
            "variance": pca["variance"],
            "variance_ratio": pca["variance_ratio"],
        }
    ).to_csv(out, index=False)


def export_umap_table(adata: sc.AnnData, method: str, n_hvg: int, seed: int, out: Path) -> None:
    coords = adata.obsm["X_umap"]
    cols = [
        "Dataset",
        "Paper",
        "Chemistry",
        "Sample_type",
        "Parity_Y_N",
        "Menopause",
        "pct_counts_mt",
        "log1p_pct_counts_mt",
        "total_counts",
        "log1p_total_counts",
        "n_genes_by_counts",
        "log1p_n_genes_by_counts",
    ]
    keep = [c for c in cols if c in adata.obs.columns]
    df = adata.obs[keep].copy()
    df.insert(0, "cell_id", adata.obs_names.astype(str))
    df.insert(1, "method", method)
    df.insert(2, "n_hvg", n_hvg)
    df.insert(3, "umap_seed", seed)
    df.insert(4, "UMAP1", coords[:, 0])
    df.insert(5, "UMAP2", coords[:, 1])
    df.to_csv(out, sep="\t", index=False, compression="gzip")


def run_count_depth_method(
    raw_counts,
    obs: pd.DataFrame,
    var: pd.DataFrame,
    method: str,
    n_hvg: int,
    args,
    dirs: dict[str, Path],
) -> sc.AnnData:
    target_sum = 1e4 if method == "CP10K_log1p" else 1e6
    print("\n" + "=" * 100)
    print(f"Method: {method}")
    print(f"HVGs:   {n_hvg}")
    print(f"Target sum: {target_sum:g}")

    adata = sc.AnnData(X=raw_counts.copy(), obs=obs.copy(), var=var.copy())
    ensure_sparse_csr(adata)
    add_log_qc_columns(adata)

    print("Normalizing total counts per cell...")
    sc.pp.normalize_total(adata, target_sum=target_sum)
    print("Applying log1p transformation...")
    sc.pp.log1p(adata)

    print("Selecting HVGs on log-normalized data...")
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_hvg,
        flavor=args.count_hvg_flavor,
        batch_key=args.batch_key if args.batch_key in adata.obs.columns else None,
    )

    if "highly_variable" not in adata.var.columns:
        raise RuntimeError("HVG selection failed: adata.var['highly_variable'] missing.")

    hvg_mask = adata.var["highly_variable"].astype(bool).to_numpy()
    print(f"Selected HVGs: {int(hvg_mask.sum())}")
    save_hvg_table(adata, dirs["tables"] / f"{method}_HVG{n_hvg}_genes.csv")

    print("Subsetting to HVGs...")
    adata = adata[:, hvg_mask].copy()

    print("Centering and scaling genes...")
    sc.pp.scale(adata, zero_center=True, max_value=args.scale_max_value)

    print("Running PCA...")
    sc.tl.pca(
        adata,
        n_comps=args.n_pcs,
        svd_solver=args.svd_solver,
        random_state=args.seed,
    )
    save_pca_variance(adata, dirs["tables"] / f"{method}_HVG{n_hvg}_pca_variance.csv")

    return adata


def run_pearson_residual_method(
    raw_counts,
    obs: pd.DataFrame,
    var: pd.DataFrame,
    n_hvg: int,
    args,
    dirs: dict[str, Path],
) -> sc.AnnData:
    method = "pearson_residuals"
    print("\n" + "=" * 100)
    print(f"Method: {method}")
    print(f"HVGs:   {n_hvg}")
    print(f"Theta:  {args.theta}")

    adata = sc.AnnData(X=raw_counts.copy(), obs=obs.copy(), var=var.copy())
    ensure_sparse_csr(adata)
    add_log_qc_columns(adata)

    print("Selecting HVGs with analytic Pearson residuals...")
    sc.experimental.pp.highly_variable_genes(
        adata,
        flavor="pearson_residuals",
        n_top_genes=n_hvg,
        batch_key=args.batch_key if args.batch_key in adata.obs.columns else None,
    )

    if "highly_variable" not in adata.var.columns:
        raise RuntimeError("Pearson residual HVG selection failed.")

    hvg_mask = adata.var["highly_variable"].astype(bool).to_numpy()
    print(f"Selected HVGs: {int(hvg_mask.sum())}")
    save_hvg_table(adata, dirs["tables"] / f"{method}_HVG{n_hvg}_genes.csv")

    print("Subsetting to HVGs...")
    adata = adata[:, hvg_mask].copy()

    print("Normalizing selected HVGs with analytic Pearson residuals...")
    sc.experimental.pp.normalize_pearson_residuals(
        adata,
        theta=args.theta,
        clip=None,
        inplace=True,
    )

    if args.scale_pearson:
        print("Centering and scaling Pearson residual values...")
        sc.pp.scale(adata, zero_center=True, max_value=args.scale_max_value)
    else:
        print("Skipping additional scaling for Pearson residuals.")

    print("Running PCA...")
    sc.tl.pca(
        adata,
        n_comps=args.n_pcs,
        svd_solver=args.svd_solver,
        random_state=args.seed,
    )
    save_pca_variance(adata, dirs["tables"] / f"{method}_HVG{n_hvg}_pca_variance.csv")

    return adata


def run_neighbors_umap_for_seeds(
    adata: sc.AnnData,
    method: str,
    n_hvg: int,
    args,
    dirs: dict[str, Path],
) -> None:
    print("Computing neighbors on PCA representation...")
    sc.pp.neighbors(
        adata,
        use_rep="X_pca",
        n_neighbors=args.n_neighbors,
        n_pcs=args.n_pcs,
        random_state=args.seed,
    )

    object_out = dirs["objects"] / f"{method}_HVG{n_hvg}_PCA_neighbors_base.h5ad"
    print(f"Writing base object: {object_out}")
    adata.write_h5ad(object_out, compression="gzip")

    for umap_seed in args.umap_seeds:
        print(f"Computing UMAP seed={umap_seed}...")
        sc.tl.umap(
            adata,
            random_state=umap_seed,
            min_dist=args.min_dist,
        )

        coords_out = dirs["tables"] / f"{method}_HVG{n_hvg}_seed{umap_seed}_umap_coordinates.tsv.gz"
        export_umap_table(adata, method, n_hvg, umap_seed, coords_out)
        print(f"Saved: {coords_out}")

        if args.write_umap_objects:
            umap_object_out = dirs["objects"] / f"{method}_HVG{n_hvg}_seed{umap_seed}_PCA_neighbors_UMAP.h5ad"
            print(f"Writing UMAP object: {umap_object_out}")
            adata.write_h5ad(umap_object_out, compression="gzip")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Merged raw-count h5ad. Raw counts must be in X.")
    parser.add_argument("--outdir", required=True, help="Output directory.")
    parser.add_argument("--methods", default="CP10K_log1p,CPM_log1p,pearson_residuals")
    parser.add_argument("--hvg-list", default="3000,5000")
    parser.add_argument("--umap-seeds", default="0,1")
    parser.add_argument("--batch-key", default="Dataset")
    parser.add_argument("--count-hvg-flavor", default="seurat")
    parser.add_argument("--n-pcs", type=int, default=50)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--svd-solver", default="arpack")
    parser.add_argument("--scale-max-value", type=float, default=10.0)
    parser.add_argument("--theta", type=float, default=100.0)
    parser.add_argument("--scale-pearson", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--write-umap-objects", action="store_true")
    args = parser.parse_args()

    args.methods = parse_csv_list(args.methods, str)
    args.hvg_list = parse_csv_list(args.hvg_list, int)
    args.umap_seeds = parse_csv_list(args.umap_seeds, int)

    unknown = [m for m in args.methods if m not in METHODS]
    if unknown:
        raise RuntimeError(f"Unknown methods requested: {unknown}. Valid methods: {METHODS}")

    outdir = Path(args.outdir)
    dirs = {
        "root": outdir,
        "objects": outdir / "objects",
        "tables": outdir / "tables",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    write_json(
        dirs["tables"] / "run_parameters.json",
        {
            "input": str(args.input),
            "methods": args.methods,
            "hvg_list": args.hvg_list,
            "umap_seeds": args.umap_seeds,
            "batch_key": args.batch_key,
            "count_hvg_flavor": args.count_hvg_flavor,
            "n_pcs": args.n_pcs,
            "n_neighbors": args.n_neighbors,
            "min_dist": args.min_dist,
            "seed": args.seed,
            "svd_solver": args.svd_solver,
            "scale_max_value": args.scale_max_value,
            "theta": args.theta,
            "scale_pearson": args.scale_pearson,
            "scanpy_version": sc.__version__,
        },
    )

    print("Scanpy version:", sc.__version__)
    print("Input:", args.input)
    print("Output:", outdir)
    print("Methods:", args.methods)
    print("HVGs:", args.hvg_list)
    print("UMAP seeds:", args.umap_seeds)

    print("\nReading raw merged object into memory...")
    raw = sc.read_h5ad(args.input)
    ensure_sparse_csr(raw)

    if args.batch_key not in raw.obs.columns:
        raise RuntimeError(f"batch_key '{args.batch_key}' not found in adata.obs.")

    print(raw)
    print("Raw counts are assumed to be in X. The input object will not be modified on disk.")

    raw_counts = raw.X.tocsr().copy()
    obs = raw.obs.copy()
    var = raw.var.copy()

    del raw
    gc.collect()

    for method in args.methods:
        for n_hvg in args.hvg_list:
            if method in {"CP10K_log1p", "CPM_log1p"}:
                adata = run_count_depth_method(raw_counts, obs, var, method, n_hvg, args, dirs)
            else:
                adata = run_pearson_residual_method(raw_counts, obs, var, n_hvg, args, dirs)

            run_neighbors_umap_for_seeds(adata, method, n_hvg, args, dirs)

            del adata
            gc.collect()

    print("\nDONE")
    print("Output directory:", outdir)
    print("Objects:", dirs["objects"])
    print("Tables:", dirs["tables"])


if __name__ == "__main__":
    main()
