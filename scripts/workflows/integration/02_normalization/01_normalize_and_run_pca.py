#!/usr/bin/env python3

from pathlib import Path
import argparse
import gc
import pandas as pd
import scanpy as sc
from scipy import sparse


def ensure_sparse_x(a):
    if not sparse.issparse(a.X):
        a.X = sparse.csr_matrix(a.X)
    else:
        a.X = a.X.tocsr()
    return a


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-top-genes", type=int, default=3000)
    parser.add_argument("--n-pcs", type=int, default=50)
    parser.add_argument("--batch-key", default="Dataset")
    args = parser.parse_args()

    in_h5ad = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    out_h5ad = outdir / f"{in_h5ad.stem}_HVG{args.n_top_genes}_lognorm_PCA.h5ad"
    out_hvg = outdir / f"{in_h5ad.stem}_HVG{args.n_top_genes}_genes.csv"
    out_pca = outdir / f"{in_h5ad.stem}_HVG{args.n_top_genes}_pca_variance.csv"

    print("Scanpy version:", sc.__version__)
    print("Reading raw merged object:")
    print(in_h5ad)

    adata = sc.read_h5ad(in_h5ad)
    adata = ensure_sparse_x(adata)

    print("\nInput:")
    print(adata)
    print("Raw counts are assumed to be in adata.X")
    print("Layers in input:", list(adata.layers.keys()))

    if args.batch_key not in adata.obs.columns:
        raise RuntimeError(f"batch_key not found in obs: {args.batch_key}")

    print("\nNormalizing all genes in X without creating a full raw-count layer...")
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    print("\nSelecting HVGs from log-normalized data...")
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=args.n_top_genes,
        batch_key=args.batch_key,
    )

    if "highly_variable" not in adata.var.columns:
        raise RuntimeError("HVG selection did not create adata.var['highly_variable'].")

    hvg_mask = adata.var["highly_variable"].astype(bool).values
    selected_genes = adata.var_names[hvg_mask].astype(str).tolist()

    print(f"Selected HVGs: {len(selected_genes)}")

    if len(selected_genes) == 0:
        raise RuntimeError("No HVGs selected.")

    hvg_table = adata.var.loc[hvg_mask].copy()
    if "gene_id" in hvg_table.columns:
        hvg_table.insert(0, "gene_id_index", hvg_table.index.astype(str))
    else:
        hvg_table.insert(0, "gene_id", hvg_table.index.astype(str))
    hvg_table.to_csv(out_hvg, index=False)
    print(f"Written HVG table: {out_hvg}")

    print("\nSubsetting to HVG log-normalized object...")
    adata_hvg = adata[:, selected_genes].copy()

    del adata
    gc.collect()

    adata_hvg = ensure_sparse_x(adata_hvg)

    print("\nComputing PCA on HVG log-normalized X...")
    sc.tl.pca(
        adata_hvg,
        n_comps=args.n_pcs,
        svd_solver="arpack",
        random_state=0,
    )

    pca_var = pd.DataFrame({
        "PC": [f"PC{i+1}" for i in range(len(adata_hvg.uns["pca"]["variance"]))],
        "variance": adata_hvg.uns["pca"]["variance"],
        "variance_ratio": adata_hvg.uns["pca"]["variance_ratio"],
    })
    pca_var.to_csv(out_pca, index=False)
    print(f"Written PCA variance: {out_pca}")

    print("\nOutput object:")
    print(adata_hvg)
    print("Output X = log-normalized HVG expression")
    print("Raw counts remain stored in the original merged raw object.")

    print("\nWriting:")
    print(out_h5ad)
    adata_hvg.write_h5ad(out_h5ad, compression="gzip")

    print("\nDONE")
    print(f"HVG PCA object: {out_h5ad}")
    print(f"HVG table:      {out_hvg}")
    print(f"PCA variance:   {out_pca}")


if __name__ == "__main__":
    main()
