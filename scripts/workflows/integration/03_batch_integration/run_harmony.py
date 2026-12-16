#!/usr/bin/env python3

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import scanpy as sc


def read_table(path):
    path = Path(path)
    df = pd.read_csv(path, sep="\t", compression="infer")
    first = df.columns[0]
    if first.lower() in {"cell_id", "cellid", "barcode", "index", "obs_names"}:
        df = df.set_index(first)
    elif not first.startswith(("PC", "UMAP", "X")):
        df = df.set_index(first)
    df.index = df.index.astype(str)
    return df


def numeric_cols(df, prefix, n=None):
    cols = [c for c in df.columns if str(c).startswith(prefix)]
    if not cols:
        cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if n is not None:
        cols = cols[:n]
    return cols


def read_hvg_genes(path):
    df = pd.read_csv(path)
    for col in ["gene_id_from_index", "gene_id_index", "gene_id", "index"]:
        if col in df.columns:
            vals = df[col].dropna().astype(str).tolist()
            return list(dict.fromkeys(vals))
    vals = df.iloc[:, 0].dropna().astype(str).tolist()
    return list(dict.fromkeys(vals))


def add_meta_columns(adata, meta):
    common = adata.obs_names.intersection(meta.index)
    if len(common) != adata.n_obs:
        raise RuntimeError(f"Metadata rows do not match all cells: {len(common)} / {adata.n_obs}")

    meta = meta.loc[adata.obs_names]
    for col in meta.columns:
        if col in {"UMAP1", "UMAP2"} or str(col).startswith("PC"):
            continue
        if col not in adata.obs.columns:
            adata.obs[col] = meta[col].values
    return adata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lognorm-h5ad", required=True)
    parser.add_argument("--pca", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--hvg-genes", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--batch-key", default="Dataset")
    parser.add_argument("--n-pcs", type=int, default=50)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--theta", type=float, default=2.0)
    parser.add_argument("--lambda-harmony", type=float, default=1.0)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--max-iter-harmony", type=int, default=10)
    parser.add_argument("--label", default="CP10K_log1p_HVG5000_harmony_Dataset")
    args = parser.parse_args()

    import harmonypy as hm

    outdir = Path(args.outdir)
    tables = outdir / "tables"
    outdir.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    print("Reading PCA table:", args.pca)
    pca = read_table(args.pca)
    pc_cols = numeric_cols(pca, "PC", args.n_pcs)
    if len(pc_cols) == 0:
        raise RuntimeError("No PCA columns found.")
    print("Using PCs:", pc_cols[:3], "...", pc_cols[-1])

    print("Reading metadata table:", args.meta)
    meta = read_table(args.meta)

    common_cells = pca.index.intersection(meta.index)
    if len(common_cells) == 0:
        raise RuntimeError("No shared cells between PCA and metadata.")
    pca = pca.loc[common_cells]
    meta = meta.loc[common_cells]

    if args.batch_key not in meta.columns:
        raise RuntimeError(f"batch key not found in metadata: {args.batch_key}")

    print("Reading HVG genes:", args.hvg_genes)
    hvg_genes = read_hvg_genes(args.hvg_genes)
    print("HVG genes requested:", len(hvg_genes))

    print("Reading log-normalized object backed:", args.lognorm_h5ad)
    raw = sc.read_h5ad(args.lognorm_h5ad, backed="r")
    common_genes = pd.Index(hvg_genes).intersection(raw.var_names.astype(str))
    print("HVG genes found in object:", len(common_genes))
    if len(common_genes) == 0:
        raise RuntimeError("No HVG genes found in log-normalized object.")

    cells_in_object = pd.Index(common_cells).intersection(raw.obs_names.astype(str))
    print("Cells found in object:", len(cells_in_object))
    if len(cells_in_object) == 0:
        raise RuntimeError("No PCA cells found in log-normalized object.")

    print("Loading HVG object into memory...")
    adata = raw[cells_in_object.tolist(), common_genes.tolist()].to_memory()
    try:
        raw.file.close()
    except Exception:
        pass

    pca = pca.loc[adata.obs_names, pc_cols]
    meta = meta.loc[adata.obs_names]
    adata = add_meta_columns(adata, meta)
    adata.obsm["X_pca"] = pca.to_numpy(dtype=np.float32)

    print("Running Harmony on:", args.batch_key)
    harmony = hm.run_harmony(
        data_mat=adata.obsm["X_pca"],
        meta_data=adata.obs[[args.batch_key]],
        vars_use=[args.batch_key],
        theta=args.theta,
        lamb=args.lambda_harmony,
        sigma=args.sigma,
        max_iter_harmony=args.max_iter_harmony,
    )

    Z = np.asarray(harmony.Z_corr)
    if Z.shape[0] == args.n_pcs and Z.shape[1] == adata.n_obs:
        Z = Z.T
    adata.obsm["X_pca_harmony"] = Z.astype(np.float32)

    print("Computing neighbors and UMAP from X_pca_harmony")
    sc.pp.neighbors(
        adata,
        use_rep="X_pca_harmony",
        n_neighbors=args.n_neighbors,
        n_pcs=min(args.n_pcs, adata.obsm["X_pca_harmony"].shape[1]),
        random_state=args.seed,
    )
    sc.tl.umap(adata, random_state=args.seed, min_dist=args.min_dist)

    pd.DataFrame(
        adata.obsm["X_pca_harmony"],
        index=adata.obs_names,
        columns=[f"Harmony{i+1}" for i in range(adata.obsm["X_pca_harmony"].shape[1])],
    ).to_csv(tables / f"{args.label}_X_pca_harmony.tsv.gz", sep="\t", compression="gzip")

    umap = pd.DataFrame(adata.obsm["X_umap"], index=adata.obs_names, columns=["UMAP1", "UMAP2"])
    for col in ["Dataset", "Paper", "Sample", "Donor", "Batch", "Chemistry", "Parity_Y_N", "Menopause"]:
        if col in adata.obs.columns:
            umap[col] = adata.obs[col].astype(str).values
    umap.to_csv(tables / f"{args.label}_seed{args.seed}_umap_coordinates.tsv.gz", sep="\t", compression="gzip")

    params = vars(args).copy()
    params["n_cells"] = int(adata.n_obs)
    params["n_genes"] = int(adata.n_vars)
    with open(outdir / "run_parameters.json", "w") as f:
        json.dump(params, f, indent=2)

    out_h5ad = outdir / f"{args.label}.h5ad"
    print("Writing:", out_h5ad)
    adata.write_h5ad(out_h5ad, compression="gzip")
    print("DONE")


if __name__ == "__main__":
    main()
