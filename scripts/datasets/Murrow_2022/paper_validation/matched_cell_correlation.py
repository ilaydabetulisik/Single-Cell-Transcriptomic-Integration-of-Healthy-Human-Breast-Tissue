#!/usr/bin/env python3

import os
import re
import argparse
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.io import mmread
from scipy.stats import rankdata


MURROW = os.path.join(os.environ["SCRNA_PROJECT_ROOT"], "Murrow_2022")
INPUTS = f"{MURROW}/analysis/inputs/04_paper_validation"
PAPER_DIR = f"{INPUTS}/paper_matrix_export"
MANIFEST = f"{INPUTS}/murrow_final_h5ad_manifest.tsv"
RESULTS = f"{MURROW}/analysis/outputs/04_paper_validation/detailed_correlations"


def clean_barcode(x):
    s = str(x)
    m = re.search(r"([ACGT]{16})(?:-\d+)?", s)
    if m:
        return m.group(1)
    return s.replace("-1", "")


def normalize_batch(x):
    s = str(x)
    s = s.replace(" ", "_")
    return s


def make_own_sample_batch(adata, label):
    obs = adata.obs.copy()

    if "inferred_sample_batch" in obs.columns:
        return obs["inferred_sample_batch"].astype(str).values

    if "Donor" in obs.columns and "Batch" in obs.columns:
        donor = obs["Donor"].astype(str).values
        batch = obs["Batch"].astype(str).map(normalize_batch).values
        return np.array([f"{d}.{b}" for d, b in zip(donor, batch)])

    if label.startswith("RM") and "Batch" in obs.columns:
        batch = obs["Batch"].astype(str).map(normalize_batch).values
        return np.array([f"{label}.{b}" for b in batch])

    raise ValueError(f"Cannot create own sample-batch key for {label}")


def get_own_barcodes(adata):
    if "barcode_clean" in adata.obs.columns:
        return adata.obs["barcode_clean"].astype(str).values
    if "cellranger_barcode" in adata.obs.columns:
        return np.array([clean_barcode(x) for x in adata.obs["cellranger_barcode"].astype(str).values])
    return np.array([clean_barcode(x) for x in adata.obs_names.astype(str)])


def read_list(path):
    with open(path) as f:
        return [line.rstrip("\n") for line in f]


def make_first_index_map(values, label):
    seen = {}
    n_dup = 0
    for i, v in enumerate(values):
        if v not in seen:
            seen[v] = i
        else:
            n_dup += 1
    if n_dup > 0:
        print(f"WARNING: {label} has {n_dup:,} duplicate keys. Keeping first occurrence.")
    return seen


def choose_own_gene_ids(adata, paper_genes):
    paper_set = set(map(str, paper_genes))

    candidates = {"var_names": np.array(adata.var_names.astype(str))}

    for col in adata.var.columns:
        low = col.lower()
        if low in ["gene", "genes", "gene_id", "gene_ids", "gene_name", "gene_names",
                   "gene_symbol", "gene_symbols", "feature_name", "feature_names"]:
            candidates[col] = adata.var[col].astype(str).values

    best_name = None
    best_values = None
    best_overlap = -1

    print("Gene ID overlap candidates:")
    for name, values in candidates.items():
        overlap = len(set(values).intersection(paper_set))
        print(f"  {name}: {overlap:,}")
        if overlap > best_overlap:
            best_overlap = overlap
            best_name = name
            best_values = values

    print(f"Using own gene IDs from: {best_name} with {best_overlap:,} common genes")

    if best_overlap < 1000:
        raise RuntimeError("Too few common genes. Need to inspect paper gene IDs vs h5ad var.")

    return np.array(best_values.astype(str))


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


def rank_sparse_row(row, n_genes):
    row = row.tocsr()
    idx = row.indices
    data = row.data.astype(np.float64)

    keep = data != 0
    idx = idx[keep]
    data = data[keep]

    n_nonzero = len(data)
    n_zero = n_genes - n_nonzero

    zero_rank = (n_zero + 1) / 2.0

    if n_nonzero == 0:
        nz_ranks = np.array([], dtype=np.float64)
    else:
        nz_ranks = n_zero + rankdata(data, method="average")

    delta = nz_ranks - zero_rank
    sum_delta = float(delta.sum())
    sum_rank_sq = float(n_zero * zero_rank * zero_rank + np.sum(nz_ranks * nz_ranks))

    return idx, delta, zero_rank, sum_delta, sum_rank_sq


def intersection_delta_dot(idx_x, delta_x, idx_y, delta_y):
    i = 0
    j = 0
    out = 0.0

    while i < len(idx_x) and j < len(idx_y):
        if idx_x[i] == idx_y[j]:
            out += delta_x[i] * delta_y[j]
            i += 1
            j += 1
        elif idx_x[i] < idx_y[j]:
            i += 1
        else:
            j += 1

    return out


def row_spearman_sparse(X, Y):
    X = X.tocsr().astype(np.float64)
    Y = Y.tocsr().astype(np.float64)

    n_cells, n_genes = X.shape
    out = np.full(n_cells, np.nan, dtype=float)

    sum_rank = n_genes * (n_genes + 1) / 2.0

    for i in range(n_cells):
        if i % 250 == 0:
            print(f"Spearman row {i:,}/{n_cells:,}", flush=True)

        ix, dx, zx, sdx, sx2 = rank_sparse_row(X[i], n_genes)
        iy, dy, zy, sdy, sy2 = rank_sparse_row(Y[i], n_genes)

        dot = (
            n_genes * zx * zy
            + zy * sdx
            + zx * sdy
            + intersection_delta_dot(ix, dx, iy, dy)
        )

        cov = dot - (sum_rank * sum_rank / n_genes)
        var_x = sx2 - (sum_rank * sum_rank / n_genes)
        var_y = sy2 - (sum_rank * sum_rank / n_genes)

        denom = np.sqrt(var_x * var_y)

        if denom > 0:
            out[i] = cov / denom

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


def load_paper_inputs():
    mtx_path = f"{PAPER_DIR}/GSE198732_RM.raw.counts.matrix.mtx.gz"
    genes_path = f"{PAPER_DIR}/GSE198732_RM.genes.tsv"
    cells_path = f"{PAPER_DIR}/GSE198732_RM.cells.tsv"
    meta_path = f"{PAPER_DIR}/GSE198732_RM.metadata.csv"

    print("Loading paper matrix...")
    M = mmread(mtx_path).tocsr()
    print(f"Paper matrix as exported: {M.shape[0]:,} genes x {M.shape[1]:,} cells")

    paper_genes = np.array(read_list(genes_path)).astype(str)
    paper_cells = np.array(read_list(cells_path)).astype(str)
    meta = pd.read_csv(meta_path)

    if len(paper_cells) != meta.shape[0]:
        raise RuntimeError("Paper cells and metadata row counts do not match.")

    if "paper_metadata_rowname" in meta.columns:
        n_same = np.sum(meta["paper_metadata_rowname"].astype(str).values == paper_cells)
        print(f"Paper cell ID alignment with metadata rowname: {n_same:,}/{len(paper_cells):,}")

    paper_X = M.T.tocsr()
    del M

    paper_df = pd.DataFrame({
        "paper_index": np.arange(len(paper_cells)),
        "paper_cell_id": paper_cells,
        "clean_barcode": [clean_barcode(x) for x in paper_cells],
        "paper_sample": meta["Sample"].astype(str).values,
        "paper_batch": meta["Batch"].astype(str).values,
        "paper_sample_batch": meta["Sample.Batch"].astype(str).values,
    })

    paper_df["match_key"] = paper_df["paper_sample_batch"] + "::" + paper_df["clean_barcode"]

    return paper_X, paper_genes, paper_df


def compute_for_one(label, h5ad_path, paper_X, paper_genes, paper_df, outdir):
    print("\n" + "=" * 100)
    print(f"Processing {label}")
    print("=" * 100)

    adata = sc.read_h5ad(h5ad_path)

    own_X = adata.X
    if not sparse.issparse(own_X):
        own_X = sparse.csr_matrix(own_X)
    else:
        own_X = own_X.tocsr()

    own_genes = choose_own_gene_ids(adata, paper_genes)

    own_clean_barcodes = get_own_barcodes(adata)
    own_sample_batch = make_own_sample_batch(adata, label)

    own_df = pd.DataFrame({
        "own_index": np.arange(adata.n_obs),
        "own_cell_id": adata.obs_names.astype(str).values,
        "clean_barcode": own_clean_barcodes,
        "own_sample_batch": own_sample_batch,
    })

    if "Donor" in adata.obs.columns:
        own_df["own_donor"] = adata.obs["Donor"].astype(str).values
    if "Batch" in adata.obs.columns:
        own_df["own_batch"] = adata.obs["Batch"].astype(str).values
    if "inferred_sample" in adata.obs.columns:
        own_df["own_inferred_sample"] = adata.obs["inferred_sample"].astype(str).values

    own_df["match_key"] = own_df["own_sample_batch"] + "::" + own_df["clean_barcode"]

    paper_key_map = make_first_index_map(paper_df["match_key"].values, "paper match_key")
    own_key_map = make_first_index_map(own_df["match_key"].values, "own match_key")

    matched_keys = sorted(set(paper_key_map).intersection(set(own_key_map)))

    print(f"Own cells: {adata.n_obs:,}")
    print(f"Matched cells with Sample.Batch + barcode: {len(matched_keys):,}")

    if len(matched_keys) == 0:
        raise RuntimeError(f"No matched cells found for {label}")

    paper_rows = np.array([paper_key_map[k] for k in matched_keys], dtype=int)
    own_rows = np.array([own_key_map[k] for k in matched_keys], dtype=int)

    paper_idx = paper_df.iloc[paper_rows]["paper_index"].values.astype(int)
    own_idx = own_df.iloc[own_rows]["own_index"].values.astype(int)

    paper_gene_map = make_first_index_map(paper_genes, "paper genes")
    own_gene_map = make_first_index_map(own_genes, "own genes")

    common_genes = sorted(set(paper_gene_map).intersection(set(own_gene_map)))
    print(f"Common genes: {len(common_genes):,}")

    paper_gene_idx = np.array([paper_gene_map[g] for g in common_genes], dtype=int)
    own_gene_idx = np.array([own_gene_map[g] for g in common_genes], dtype=int)

    P_raw = paper_X[paper_idx, :][:, paper_gene_idx].tocsr()
    O_raw = own_X[own_idx, :][:, own_gene_idx].tocsr()

    matched_paper = paper_df.iloc[paper_rows].reset_index(drop=True)
    matched_own = own_df.iloc[own_rows].reset_index(drop=True)

    base_df = pd.DataFrame({
        "label": label,
        "match_key": matched_keys,
        "clean_barcode": matched_own["clean_barcode"].values,
        "paper_cell_id": matched_paper["paper_cell_id"].values,
        "paper_sample": matched_paper["paper_sample"].values,
        "paper_batch": matched_paper["paper_batch"].values,
        "paper_sample_batch": matched_paper["paper_sample_batch"].values,
        "own_cell_id": matched_own["own_cell_id"].values,
        "own_sample_batch": matched_own["own_sample_batch"].values,
        "n_common_genes": len(common_genes),
    })

    for col in ["own_donor", "own_batch", "own_inferred_sample"]:
        if col in matched_own.columns:
            base_df[col] = matched_own[col].values

    print("Computing raw Pearson...")
    raw_pearson = row_pearson_sparse(P_raw, O_raw)

    print("Computing raw Spearman...")
    raw_spearman = row_spearman_sparse(P_raw, O_raw)

    raw_df = base_df.copy()
    raw_df["pearson"] = raw_pearson
    raw_df["spearman"] = raw_spearman

    raw_out = f"{outdir}/{label}_vs_paper_RM_raw_all_genes_correlations.csv"
    raw_df.to_csv(raw_out, index=False)
    print(f"Saved: {raw_out}")

    print("Computing log-normalized Pearson...")
    P_log = lognorm_csr(P_raw)
    O_log = lognorm_csr(O_raw)
    log_pearson = row_pearson_sparse(P_log, O_log)

    log_df = base_df.copy()
    log_df["pearson"] = log_pearson
    log_df["spearman"] = raw_spearman

    log_out = f"{outdir}/{label}_vs_paper_RM_lognorm_all_genes_correlations.csv"
    log_df.to_csv(log_out, index=False)
    print(f"Saved: {log_out}")

    summary = pd.DataFrame([{
        "label": label,
        "own_cells": adata.n_obs,
        "matched_cells": len(matched_keys),
        "common_genes": len(common_genes),
        "raw_pearson_median": float(np.nanmedian(raw_pearson)),
        "raw_spearman_median": float(np.nanmedian(raw_spearman)),
        "lognorm_pearson_median": float(np.nanmedian(log_pearson)),
        "lognorm_spearman_median": float(np.nanmedian(raw_spearman)),
        "raw_pearson_below_0.9": int(np.sum(raw_pearson < 0.9)),
        "raw_spearman_below_0.9": int(np.sum(raw_spearman < 0.9)),
        "lognorm_pearson_below_0.9": int(np.sum(log_pearson < 0.9)),
        "lognorm_spearman_below_0.9": int(np.sum(raw_spearman < 0.9)),
    }])

    summary_out = f"{outdir}/{label}_matched_correlation_summary.csv"
    summary.to_csv(summary_out, index=False)
    print(f"Saved: {summary_out}")

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-label", default=None)
    parser.add_argument("--outdir", default=RESULTS)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    manifest = pd.read_csv(MANIFEST, sep="\t")

    if args.only_label is not None:
        manifest = manifest[manifest["label"].astype(str) == args.only_label].copy()
        if manifest.empty:
            raise RuntimeError(f"Label not found in manifest: {args.only_label}")

    paper_X, paper_genes, paper_df = load_paper_inputs()

    summaries = []

    for _, row in manifest.iterrows():
        label = str(row["label"])
        h5ad_path = str(row["h5ad"])

        summary = compute_for_one(
            label=label,
            h5ad_path=h5ad_path,
            paper_X=paper_X,
            paper_genes=paper_genes,
            paper_df=paper_df,
            outdir=args.outdir,
        )

        summaries.append(summary)

    if summaries:
        all_summary = pd.concat(summaries, axis=0, ignore_index=True)
        if args.only_label is None:
            out = f"{args.outdir}/Murrow_all_matched_correlation_summary.csv"
        else:
            out = f"{args.outdir}/{args.only_label}_matched_correlation_summary.csv"
        all_summary.to_csv(out, index=False)
        print(f"Saved combined summary: {out}")

    print("Done.")


if __name__ == "__main__":
    main()
