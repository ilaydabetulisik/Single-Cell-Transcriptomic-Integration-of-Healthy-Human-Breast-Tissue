#!/usr/bin/env python3

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc


def clean_barcode(x: str) -> str:
    s = str(x)
    m = re.search(r"([ACGT]{16})(?:-\d+)?", s)
    if m:
        return m.group(1)
    return s.replace("-1", "").strip()


def strip_sample_prefix(cell_id: str, sample_id: str) -> str:
    s = str(cell_id)
    prefix = sample_id + "_"
    if s.startswith(prefix):
        s = s[len(prefix):]
    return clean_barcode(s)


def make_first_index_map(values, label):
    seen = {}
    n_dup = 0
    for i, v in enumerate(values):
        if v not in seen:
            seen[v] = i
        else:
            n_dup += 1
    if n_dup:
        print(f"WARNING: {label} has {n_dup:,} duplicate keys. Keeping first occurrence.")
    return seen


def row_pearson_sparse(X, Y):
    X = X.tocsr().astype(np.float64)
    Y = Y.tocsr().astype(np.float64)

    n_genes = X.shape[1]

    sx = np.asarray(X.sum(axis=1)).ravel()
    sy = np.asarray(Y.sum(axis=1)).ravel()

    sx2 = np.asarray(X.multiply(X).sum(axis=1)).ravel()
    sy2 = np.asarray(Y.multiply(Y).sum(axis=1)).ravel()

    sxy = np.asarray(X.multiply(Y).sum(axis=1)).ravel()

    numerator = n_genes * sxy - sx * sy
    denominator = np.sqrt((n_genes * sx2 - sx ** 2) * (n_genes * sy2 - sy ** 2))

    out = np.full(X.shape[0], np.nan, dtype=float)
    ok = denominator > 0
    out[ok] = numerator[ok] / denominator[ok]
    return out


def lognorm_csr(X, target_sum=1e4):
    X = X.tocsr().astype(np.float64)
    counts = np.asarray(X.sum(axis=1)).ravel()

    scale = np.zeros_like(counts, dtype=np.float64)
    ok = counts > 0
    scale[ok] = target_sum / counts[ok]

    Xn = X.multiply(scale[:, None]).tocsr()
    Xn.data = np.log1p(Xn.data)
    return Xn


def choose_gene_ids(adata, paper_genes):
    paper_set = set(map(str, paper_genes))
    candidates = {"var_names": np.array(adata.var_names.astype(str))}

    for col in adata.var.columns:
        low = col.lower()
        if low in [
            "gene", "genes", "gene_id", "gene_ids",
            "gene_name", "gene_names",
            "gene_symbol", "gene_symbols",
            "feature_name", "feature_names",
        ]:
            candidates[col] = adata.var[col].astype(str).values

    best_name = None
    best_values = None
    best_overlap = -1

    print("Gene ID overlap candidates:")
    for name, values in candidates.items():
        overlap = len(set(values).intersection(paper_set))
        print(f"  {name}: {overlap:,}")
        if overlap > best_overlap:
            best_name = name
            best_values = values
            best_overlap = overlap

    print(f"Using own gene IDs from: {best_name} with {best_overlap:,} common genes")

    if best_overlap < 1000:
        raise RuntimeError("Too few common genes. Inspect paper h5 genes vs own h5ad var.")

    return np.array(best_values.astype(str))


def read_paper_h5(path):
    path = Path(path)
    print(f"Reading paper 10x H5: {path}")
    adata = sc.read_10x_h5(path)
    adata.var_names_make_unique()
    return adata


def compute_one(sample_id, own_h5ad, paper_h5, outdir):
    own_h5ad = Path(own_h5ad)
    paper_h5 = Path(paper_h5)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print(f"Sample: {sample_id}")
    print(f"Own h5ad: {own_h5ad}")
    print(f"Paper h5: {paper_h5}")

    own = sc.read_h5ad(own_h5ad)
    own.var_names_make_unique()

    paper = read_paper_h5(paper_h5)

    print("Own shape:", own.shape)
    print("Paper shape:", paper.shape)

    own_X = own.X
    if not sp.issparse(own_X):
        own_X = sp.csr_matrix(own_X)
    else:
        own_X = own_X.tocsr()

    paper_X = paper.X
    if not sp.issparse(paper_X):
        paper_X = sp.csr_matrix(paper_X)
    else:
        paper_X = paper_X.tocsr()

    own_barcodes = np.array([strip_sample_prefix(x, sample_id) for x in own.obs_names.astype(str)])
    paper_barcodes = np.array([clean_barcode(x) for x in paper.obs_names.astype(str)])

    own_map = make_first_index_map(own_barcodes, "own barcodes")
    paper_map = make_first_index_map(paper_barcodes, "paper barcodes")

    matched_barcodes = sorted(set(own_map).intersection(set(paper_map)))
    print(f"Matched barcodes: {len(matched_barcodes):,}")

    if len(matched_barcodes) == 0:
        raise RuntimeError(f"No matched barcodes for {sample_id}")

    own_rows = np.array([own_map[x] for x in matched_barcodes], dtype=int)
    paper_rows = np.array([paper_map[x] for x in matched_barcodes], dtype=int)

    paper_genes = np.array(paper.var_names.astype(str))
    own_genes = choose_gene_ids(own, paper_genes)

    paper_gene_map = make_first_index_map(paper_genes, "paper genes")
    own_gene_map = make_first_index_map(own_genes, "own genes")

    common_genes = sorted(set(paper_gene_map).intersection(set(own_gene_map)))
    print(f"Common genes: {len(common_genes):,}")

    if len(common_genes) < 1000:
        raise RuntimeError(f"Too few common genes for {sample_id}: {len(common_genes)}")

    paper_gene_idx = np.array([paper_gene_map[g] for g in common_genes], dtype=int)
    own_gene_idx = np.array([own_gene_map[g] for g in common_genes], dtype=int)

    P_raw = paper_X[paper_rows, :][:, paper_gene_idx].tocsr()
    O_raw = own_X[own_rows, :][:, own_gene_idx].tocsr()

    base_df = pd.DataFrame({
        "sample_id": sample_id,
        "clean_barcode": matched_barcodes,
        "paper_cell_id": np.asarray(paper.obs_names)[paper_rows],
        "own_cell_id": np.asarray(own.obs_names)[own_rows],
        "n_common_genes": len(common_genes),
    })

    for col in [
        "Donor", "Sample_type", "Batch", "Age", "Age_group",
        "Menopause", "Parity", "Parity_Y_N", "Ethnicity",
        "Chemistry", "Sequencer", "Digestion_time",
        "Technical_replicate_group", "Input_type"
    ]:
        if col in own.obs.columns:
            base_df[col] = np.asarray(own.obs.iloc[own_rows][col].astype(str))

    print("Computing raw Pearson...")
    raw_pearson = row_pearson_sparse(P_raw, O_raw)

    raw_df = base_df.copy()
    raw_df["pearson"] = raw_pearson
    raw_out = outdir / f"{sample_id}_vs_paper_raw_all_genes_correlations.csv"
    raw_df.to_csv(raw_out, index=False)
    print("Saved:", raw_out)

    print("Computing log-normalized Pearson...")
    P_log = lognorm_csr(P_raw)
    O_log = lognorm_csr(O_raw)
    log_pearson = row_pearson_sparse(P_log, O_log)

    log_df = base_df.copy()
    log_df["pearson"] = log_pearson
    log_out = outdir / f"{sample_id}_vs_paper_lognorm_all_genes_correlations.csv"
    log_df.to_csv(log_out, index=False)
    print("Saved:", log_out)

    summary = pd.DataFrame([{
        "sample_id": sample_id,
        "own_cells": int(own.n_obs),
        "paper_cells": int(paper.n_obs),
        "matched_cells": int(len(matched_barcodes)),
        "common_genes": int(len(common_genes)),

        "raw_pearson_median": float(np.nanmedian(raw_pearson)),
        "raw_pearson_mean": float(np.nanmean(raw_pearson)),
        "raw_pearson_below_0.9": int(np.sum(raw_pearson < 0.9)),
        "raw_pearson_pct_below_0.9": float(np.mean(raw_pearson < 0.9) * 100),

        "lognorm_pearson_median": float(np.nanmedian(log_pearson)),
        "lognorm_pearson_mean": float(np.nanmean(log_pearson)),
        "lognorm_pearson_below_0.9": int(np.sum(log_pearson < 0.9)),
        "lognorm_pearson_pct_below_0.9": float(np.mean(log_pearson < 0.9) * 100),
    }])

    summary_out = outdir / f"{sample_id}_matched_correlation_summary.csv"
    summary.to_csv(summary_out, index=False)
    print("Saved:", summary_out)
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--only-sample", required=True)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest, sep="\t", dtype=str)

    row = manifest.loc[manifest["sample_id"] == args.only_sample]
    if row.empty:
        raise RuntimeError(f"Sample not found in manifest: {args.only_sample}")

    row = row.iloc[0]

    compute_one(
        sample_id=row["sample_id"],
        own_h5ad=row["own_h5ad"],
        paper_h5=row["paper_h5"],
        outdir=args.outdir,
    )


if __name__ == "__main__":
    main()
