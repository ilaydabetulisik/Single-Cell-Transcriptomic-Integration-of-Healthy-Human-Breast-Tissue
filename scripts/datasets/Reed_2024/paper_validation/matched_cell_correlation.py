#!/usr/bin/env python3

import argparse
import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp


def clean_barcode(x):
    s = str(x).strip()
    m = re.search(r"([ACGT]{16}-\d+)", s)
    if m:
        return m.group(1)
    m = re.search(r"([ACGT]{16})", s)
    if m:
        return m.group(1)
    return s


def read_barcodes(path):
    with gzip.open(path, "rt") as f:
        return [clean_barcode(x.strip()) for x in f if x.strip()]


def read_features(path):
    rows = []
    with gzip.open(path, "rt") as f:
        for i, line in enumerate(f, start=1):
            parts = line.rstrip("\n").split("\t")
            gene_id = parts[0] if len(parts) > 0 else ""
            gene_name = parts[1] if len(parts) > 1 else gene_id
            rows.append({
                "row_index_1based": i,
                "gene_id": gene_id,
                "gene_name": gene_name,
            })
    return pd.DataFrame(rows)


def first_map(values):
    out = {}
    for i, v in enumerate(values):
        if v not in out:
            out[v] = i
    return out


def choose_gene_key(paper_features, own_features):
    options = []

    for key in ["gene_id", "gene_name"]:
        paper_set = set(paper_features[key].astype(str))
        own_set = set(own_features[key].astype(str))
        options.append((key, len(paper_set & own_set)))

    options = sorted(options, key=lambda x: x[1], reverse=True)
    best_key, n_common = options[0]

    print("Gene overlap options:", options)
    print("Using gene key:", best_key)

    if n_common < 1000:
        raise RuntimeError(f"Too few common genes: {n_common}")

    return best_key


def stream_subset_matrix(matrix_path, row_map, col_map, n_cells, n_genes):
    data = []
    rows = []
    cols = []

    with gzip.open(matrix_path, "rt") as f:
        seen_dims = False

        for line in f:
            if line.startswith("%"):
                continue

            if not seen_dims:
                seen_dims = True
                continue

            r, c, v = line.split()[:3]
            r = int(r)
            c = int(c)

            if r in row_map and c in col_map:
                rows.append(col_map[c])
                cols.append(row_map[r])
                data.append(float(v))

    return sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_genes), dtype=np.float64)


def row_pearson_sparse(X, Y):
    X = X.tocsr().astype(np.float64)
    Y = Y.tocsr().astype(np.float64)

    n = X.shape[1]

    sx = np.asarray(X.sum(axis=1)).ravel()
    sy = np.asarray(Y.sum(axis=1)).ravel()

    sx2 = np.asarray(X.multiply(X).sum(axis=1)).ravel()
    sy2 = np.asarray(Y.multiply(Y).sum(axis=1)).ravel()

    sxy = np.asarray(X.multiply(Y).sum(axis=1)).ravel()

    numerator = n * sxy - sx * sy
    denominator = np.sqrt((n * sx2 - sx**2) * (n * sy2 - sy**2))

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


def compute_one(sample_id, paper_dir, own_raw_dir, own_filtered_dir, outdir):
    paper_dir = Path(paper_dir)
    own_raw_dir = Path(own_raw_dir)
    own_filtered_dir = Path(own_filtered_dir)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("Sample:", sample_id)
    print("Paper raw:", paper_dir)
    print("Own Cell Ranger raw:", own_raw_dir)
    print("Own filtered barcodes:", own_filtered_dir)

    paper_barcodes = read_barcodes(paper_dir / "barcodes.tsv.gz")
    own_raw_barcodes = read_barcodes(own_raw_dir / "barcodes.tsv.gz")
    own_filtered_barcodes = read_barcodes(own_filtered_dir / "barcodes.tsv.gz")

    paper_bc_map = first_map(paper_barcodes)
    own_raw_bc_map = first_map(own_raw_barcodes)

    selected_barcodes = sorted(
        set(own_filtered_barcodes)
        & set(paper_bc_map)
        & set(own_raw_bc_map)
    )

    print("paper raw barcodes:", len(paper_barcodes))
    print("own raw barcodes:", len(own_raw_barcodes))
    print("own filtered barcodes:", len(own_filtered_barcodes))
    print("matched filtered barcodes:", len(selected_barcodes))

    if len(selected_barcodes) == 0:
        raise RuntimeError("No matched barcodes")

    paper_features = read_features(paper_dir / "features.tsv.gz")
    own_features = read_features(own_raw_dir / "features.tsv.gz")

    gene_key = choose_gene_key(paper_features, own_features)

    paper_gene_map = first_map(paper_features[gene_key].astype(str).values)
    own_gene_map = first_map(own_features[gene_key].astype(str).values)

    common_genes = sorted(set(paper_gene_map) & set(own_gene_map))

    print("common genes:", len(common_genes))

    common_gene_to_new = {g: i for i, g in enumerate(common_genes)}

    paper_row_map = {
        int(paper_features.iloc[paper_gene_map[g]]["row_index_1based"]): common_gene_to_new[g]
        for g in common_genes
    }

    own_row_map = {
        int(own_features.iloc[own_gene_map[g]]["row_index_1based"]): common_gene_to_new[g]
        for g in common_genes
    }

    selected_bc_to_new = {bc: i for i, bc in enumerate(selected_barcodes)}

    paper_col_map = {
        paper_bc_map[bc] + 1: selected_bc_to_new[bc]
        for bc in selected_barcodes
    }

    own_col_map = {
        own_raw_bc_map[bc] + 1: selected_bc_to_new[bc]
        for bc in selected_barcodes
    }

    n_cells = len(selected_barcodes)
    n_genes = len(common_genes)

    print("Streaming paper matrix subset...")
    P_raw = stream_subset_matrix(
        paper_dir / "matrix.mtx.gz",
        paper_row_map,
        paper_col_map,
        n_cells,
        n_genes,
    )

    print("Streaming own raw matrix subset...")
    O_raw = stream_subset_matrix(
        own_raw_dir / "matrix.mtx.gz",
        own_row_map,
        own_col_map,
        n_cells,
        n_genes,
    )

    paper_totals = np.asarray(P_raw.sum(axis=1)).ravel()
    own_totals = np.asarray(O_raw.sum(axis=1)).ravel()

    base_df = pd.DataFrame({
        "sample_id": sample_id,
        "clean_barcode": selected_barcodes,
        "n_common_genes": n_genes,
        "paper_raw_total_counts": paper_totals,
        "own_raw_total_counts": own_totals,
    })

    print("Computing raw Pearson...")
    raw_pearson = row_pearson_sparse(P_raw, O_raw)

    raw_df = base_df.copy()
    raw_df["pearson"] = raw_pearson
    raw_out = outdir / f"{sample_id}_vs_paper_rawmatrix_rawcounts_all_genes_correlations.csv"
    raw_df.to_csv(raw_out, index=False)

    print("Computing lognorm Pearson...")
    P_log = lognorm_csr(P_raw)
    O_log = lognorm_csr(O_raw)
    log_pearson = row_pearson_sparse(P_log, O_log)

    log_df = base_df.copy()
    log_df["pearson"] = log_pearson
    log_out = outdir / f"{sample_id}_vs_paper_rawmatrix_lognorm_all_genes_correlations.csv"
    log_df.to_csv(log_out, index=False)

    summary = pd.DataFrame([{
        "sample_id": sample_id,
        "paper_raw_barcodes": len(paper_barcodes),
        "own_raw_barcodes": len(own_raw_barcodes),
        "own_filtered_barcodes": len(own_filtered_barcodes),
        "matched_filtered_barcodes": n_cells,
        "common_genes": n_genes,
        "median_paper_raw_total_counts": float(np.median(paper_totals)),
        "median_own_raw_total_counts": float(np.median(own_totals)),
        "raw_pearson_median": float(np.nanmedian(raw_pearson)),
        "raw_pearson_mean": float(np.nanmean(raw_pearson)),
        "raw_pearson_pct_below_0.9": float(np.mean(raw_pearson < 0.9) * 100),
        "lognorm_pearson_median": float(np.nanmedian(log_pearson)),
        "lognorm_pearson_mean": float(np.nanmean(log_pearson)),
        "lognorm_pearson_pct_below_0.9": float(np.mean(log_pearson < 0.9) * 100),
    }])

    summary_out = outdir / f"{sample_id}_raw_vs_raw_matched_correlation_summary.csv"
    summary.to_csv(summary_out, index=False)

    print("Saved:")
    print(raw_out)
    print(log_out)
    print(summary_out)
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
        paper_dir=row["paper_dir"],
        own_raw_dir=row["own_raw_dir"],
        own_filtered_dir=row["own_filtered_dir"],
        outdir=args.outdir,
    )


if __name__ == "__main__":
    main()
