#!/usr/bin/env python3

from pathlib import Path
import argparse
import re

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse



MARKER_SETS = {
    "Epithelial_basal": [
        "EPCAM", "KRT8", "KRT18", "KRT19", "KRT14", "KRT5", "KRT17", "TP63",
    ],
    "Luminal_hormone": [
        "ESR1", "PGR", "FOXA1", "ERBB2", "AR", "AGR2", "AZGP1",
    ],
    "Stromal_fibroblast": [
        "DCN", "LUM", "COL1A1", "COL1A2", "COL3A1", "COL6A3", "PDGFRA",
    ],
    "Myoepithelial_mural": [
        "ACTA2", "TAGLN", "MYL9", "RGS5", "MCAM", "CSPG4",
    ],
    "Endothelial": [
        "PECAM1", "VWF", "KDR", "FLT1", "CLDN5",
    ],
    "Immune_T_NK": [
        "PTPRC", "CD3D", "CD3E", "NKG7", "GNLY", "IL7R", "CD4", "CD8A",
    ],
    "B_plasma": [
        "MS4A1", "CD79A", "MZB1", "JCHAIN",
    ],
    "Myeloid": [
        "LYZ", "C1QA", "C1QB", "FCGR3A", "S100A8", "S100A9",
    ],
    "Proliferation": [
        "MKI67", "TOP2A",
    ],
}


AUTO_REP_PRIORITY = [
    "X_scVI",
    "X_pca_harmony",
    "X_harmony",
    "X_pca",
]


def sanitize_filename(x):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(x)).strip("_")


def parse_resolutions(x):
    return [float(v.strip()) for v in str(x).split(",") if v.strip()]


def choose_representation(adata, requested):
    if requested != "auto":
        if requested not in adata.obsm:
            raise RuntimeError(f"Requested embedding representation not found in adata.obsm: {requested}")
        return requested

    for key in AUTO_REP_PRIORITY:
        if key in adata.obsm:
            return key

    raise RuntimeError(
        "Could not auto-detect representation. Expected one of: "
        + ", ".join(AUTO_REP_PRIORITY)
    )


def get_symbol_series(adata):
    if "gene_symbol" in adata.var.columns:
        symbols = adata.var["gene_symbol"].astype(str)
        symbols.index = adata.var_names
        return symbols
    if "gene_symbols" in adata.var.columns:
        symbols = adata.var["gene_symbols"].astype(str)
        symbols.index = adata.var_names
        return symbols
    return pd.Series(adata.var_names.astype(str), index=adata.var_names)


def marker_to_gene_id(symbols, marker):
    hits = symbols.index[symbols.values == marker].astype(str).tolist()
    if hits:
        return hits[0]
    if marker in symbols.index.astype(str):
        return marker
    return None


def run_leiden(adata, resolutions):
    backend_rows = []
    for res in resolutions:
        key = f"leiden_{str(res).replace('.', '_')}"
        print(f"Running Leiden resolution={res} -> {key}", flush=True)
        try:
            sc.tl.leiden(
                adata,
                resolution=res,
                key_added=key,
                flavor="igraph",
                n_iterations=2,
                directed=False,
            )
            backend = "igraph"
        except Exception as e:
            print(f"igraph Leiden failed for {key}: {repr(e)}", flush=True)
            print("Trying Scanpy default Leiden backend...", flush=True)
            sc.tl.leiden(adata, resolution=res, key_added=key)
            backend = "scanpy_default"
        backend_rows.append({"leiden_key": key, "resolution": res, "backend": backend})
    return pd.DataFrame(backend_rows)


def export_cluster_sizes(adata, cluster_keys, outdir):
    rows = []
    for key in cluster_keys:
        if key not in adata.obs.columns:
            continue
        counts = adata.obs[key].astype(str).value_counts().sort_index()
        for cluster, n_cells in counts.items():
            rows.append({"cluster_key": key, "cluster": cluster, "n_cells": int(n_cells)})
    out = outdir / "cluster_sizes.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved: {out}", flush=True)


def export_cluster_composition(adata, cluster_key, outdir):
    cols = [
        "Dataset", "Paper", "Sample", "Donor", "Batch", "Chemistry",
        "Sample_type", "Menopause", "Parity_Y_N",
    ]
    for col in cols:
        if col not in adata.obs.columns:
            continue
        tab = pd.crosstab(adata.obs[cluster_key].astype(str), adata.obs[col].astype(str))
        tab.index.name = "cluster"
        out_counts = outdir / f"composition_{cluster_key}_by_{sanitize_filename(col)}_counts.csv"
        tab.to_csv(out_counts)

        frac = tab.div(tab.sum(axis=1), axis=0)
        out_frac = outdir / f"composition_{cluster_key}_by_{sanitize_filename(col)}_fraction.csv"
        frac.to_csv(out_frac)

        print(f"Saved: {out_counts}", flush=True)
        print(f"Saved: {out_frac}", flush=True)


def export_cluster_qc_summary(adata, cluster_key, outdir):
    numeric_cols = [
        "total_counts", "n_genes_by_counts", "pct_counts_mt",
    ]
    numeric_cols = [c for c in numeric_cols if c in adata.obs.columns]
    if not numeric_cols:
        return

    rows = []
    grouped = adata.obs.groupby(adata.obs[cluster_key].astype(str), observed=True)
    for cluster, df in grouped:
        row = {"cluster": cluster, "n_cells": int(df.shape[0])}
        for col in numeric_cols:
            vals = pd.to_numeric(df[col], errors="coerce")
            row[f"{col}_median"] = float(vals.median(skipna=True))
            row[f"{col}_mean"] = float(vals.mean(skipna=True))
        rows.append(row)

    out = outdir / f"qc_summary_by_{cluster_key}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved: {out}", flush=True)


def dense_mean(x):
    if sparse.issparse(x):
        return float(np.asarray(x.mean()).ravel()[0])
    return float(np.asarray(x).mean())


def export_marker_presence_and_scores(adata, cluster_key, outdir):
    symbols = get_symbol_series(adata)
    presence_rows = []
    score_rows = []

    cluster_values = sorted(adata.obs[cluster_key].astype(str).unique())

    for panel, markers in MARKER_SETS.items():
        gene_ids = []
        present_markers = []
        for marker in markers:
            gid = marker_to_gene_id(symbols, marker)
            presence_rows.append({
                "marker_set": panel,
                "marker": marker,
                "present": gid is not None,
                "gene_id": gid if gid is not None else "",
            })
            if gid is not None and gid in adata.var_names.astype(str).tolist():
                gene_ids.append(gid)
                present_markers.append(marker)

        for cluster in cluster_values:
            mask = adata.obs[cluster_key].astype(str).values == cluster
            score = np.nan
            if gene_ids:
                score = dense_mean(adata[mask, gene_ids].X)
            score_rows.append({
                "cluster_key": cluster_key,
                "cluster": cluster,
                "marker_set": panel,
                "n_present_markers": len(gene_ids),
                "present_markers": ";".join(present_markers),
                "mean_expression_score": score,
            })

    presence = pd.DataFrame(presence_rows)
    presence_out = outdir / "marker_presence.csv"
    presence.to_csv(presence_out, index=False)
    print(f"Saved: {presence_out}", flush=True)

    scores = pd.DataFrame(score_rows)
    scores_out = outdir / f"cluster_marker_set_scores_{cluster_key}.csv"
    scores.to_csv(scores_out, index=False)
    print(f"Saved: {scores_out}", flush=True)

    score_wide = scores.pivot_table(
        index="cluster",
        columns="marker_set",
        values="mean_expression_score",
        aggfunc="first",
    ).reset_index()
    wide_out = outdir / f"cluster_marker_set_scores_{cluster_key}_wide.csv"
    score_wide.to_csv(wide_out, index=False)
    print(f"Saved: {wide_out}", flush=True)

    return presence, scores


def export_rank_genes_and_template(adata, cluster_key, outdir, method, n_genes):
    print(f"Ranking genes for {cluster_key} using {method}", flush=True)
    sc.tl.rank_genes_groups(
        adata,
        groupby=cluster_key,
        method=method,
        n_genes=n_genes,
        use_raw=False,
    )

    rank_df = sc.get.rank_genes_groups_df(adata, group=None)
    symbols = get_symbol_series(adata)
    symbol_map = symbols.astype(str).to_dict()
    rank_df["gene_symbol"] = rank_df["names"].astype(str).map(symbol_map).fillna(rank_df["names"].astype(str))

    out = outdir / f"rank_genes_{cluster_key}.csv"
    rank_df.to_csv(out, index=False)
    print(f"Saved: {out}", flush=True)

    cluster_sizes = adata.obs[cluster_key].astype(str).value_counts().sort_index()
    template_rows = []
    for cluster, n_cells in cluster_sizes.items():
        top = rank_df.loc[rank_df["group"].astype(str) == str(cluster), "gene_symbol"].head(12).tolist()
        template_rows.append({
            "cluster": str(cluster),
            "n_cells": int(n_cells),
            "top_marker_genes": ";".join(top),
            "broad_annotation": "",
            "sub_annotation": "",
            "notes": "",
        })

    template = pd.DataFrame(template_rows)

    marker_scores_path = outdir / f"cluster_marker_set_scores_{cluster_key}_wide.csv"
    if marker_scores_path.exists():
        marker_scores = pd.read_csv(marker_scores_path, dtype={"cluster": str})
        template = template.merge(marker_scores, on="cluster", how="left")

    template_out = outdir / f"manual_annotation_template_{cluster_key}.csv"
    template.to_csv(template_out, index=False)
    print(f"Saved: {template_out}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Cluster an integrated object, export marker genes, marker panels, and annotation templates."
    )
    parser.add_argument("--input", required=True, help="Integrated h5ad object.")
    parser.add_argument("--outdir", required=True, help="Output directory.")
    parser.add_argument("--label", default=None, help="Short label used in output filenames.")
    parser.add_argument("--embedding-rep", default="auto", help="Representation for neighbors: auto, X_scVI, X_pca_harmony, X_harmony, or X_pca.")
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--n-pcs", type=int, default=50)
    parser.add_argument("--min-dist", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resolutions", default="0.2,0.5,0.8,1.0,1.5")
    parser.add_argument("--marker-cluster-key", default="leiden_0_5")
    parser.add_argument("--rank-method", default="t-test_overestim_var")
    parser.add_argument("--n-marker-genes", type=int, default=100)
    parser.add_argument("--skip-umap", action="store_true", help="Keep existing X_umap instead of recomputing.")
    args = parser.parse_args()

    in_h5ad = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    label = sanitize_filename(args.label if args.label else in_h5ad.stem)
    resolutions = parse_resolutions(args.resolutions)

    print("Scanpy version:", sc.__version__, flush=True)
    print("Input:", in_h5ad, flush=True)
    print("Output:", outdir, flush=True)
    print("Label:", label, flush=True)

    adata = sc.read_h5ad(in_h5ad)
    print("Object:", adata, flush=True)

    rep = choose_representation(adata, args.embedding_rep)
    print("Using representation for neighbors:", rep, flush=True)

    print("Computing neighbors...", flush=True)
    neighbor_kwargs = {
        "use_rep": rep,
        "n_neighbors": args.n_neighbors,
        "random_state": args.seed,
    }
    if rep == "X_pca":
        neighbor_kwargs["n_pcs"] = args.n_pcs
    sc.pp.neighbors(adata, **neighbor_kwargs)

    if args.skip_umap and "X_umap" in adata.obsm:
        print("Keeping existing X_umap.", flush=True)
    else:
        print("Computing UMAP...", flush=True)
        sc.tl.umap(adata, random_state=args.seed, min_dist=args.min_dist)

    print("Running Leiden...", flush=True)
    backend_df = run_leiden(adata, resolutions)
    backend_out = outdir / "leiden_backend_used.csv"
    backend_df.to_csv(backend_out, index=False)
    print(f"Saved: {backend_out}", flush=True)

    cluster_keys = [f"leiden_{str(r).replace('.', '_')}" for r in resolutions]
    export_cluster_sizes(adata, cluster_keys, outdir)

    cluster_key = args.marker_cluster_key
    if cluster_key not in adata.obs.columns:
        cluster_key = cluster_keys[0]
        print(f"Requested marker cluster key not found; using {cluster_key}", flush=True)

    export_cluster_composition(adata, cluster_key, outdir)
    export_cluster_qc_summary(adata, cluster_key, outdir)
    export_marker_presence_and_scores(adata, cluster_key, outdir)
    export_rank_genes_and_template(
        adata,
        cluster_key=cluster_key,
        outdir=outdir,
        method=args.rank_method,
        n_genes=args.n_marker_genes,
    )

    out_h5ad = outdir / f"{label}_clustered_markers.h5ad"
    print("Writing:", out_h5ad, flush=True)
    adata.write_h5ad(out_h5ad, compression="gzip")

    print("DONE", flush=True)
    print("Clustered object:", out_h5ad, flush=True)
    print("Manual annotation template:", outdir / f"manual_annotation_template_{cluster_key}.csv", flush=True)


if __name__ == "__main__":
    main()
