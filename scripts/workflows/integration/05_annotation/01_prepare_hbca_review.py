#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def read_reference(path):
    # The exported supplement has a title line followed by the real header line.
    ref = pd.read_csv(path, sep="\t", skiprows=1, dtype=str).replace({np.nan: ""})
    # First column is the 1..100 rank column in Supplementary Table 3.
    if ref.columns[0].startswith("Unnamed") or ref.columns[0].strip() == "":
        ref = ref.iloc[:, 1:]
    ref.columns = [str(x).strip() for x in ref.columns]
    ref = ref.rename(columns={"Luminal adaptive secretory precurser": "Luminal adaptive secretory precursor"})
    return {
        cell_type: [g.strip().upper() for g in ref[cell_type] if str(g).strip()]
        for cell_type in ref.columns
    }


def score_reference(cluster_genes, reference, prefix):
    cluster_rank = {g: i + 1 for i, g in enumerate(cluster_genes)}
    scored = []
    for cell_type, ref_genes in reference.items():
        ref_rank = {g: i + 1 for i, g in enumerate(ref_genes)}
        shared = [g for g in cluster_genes if g in ref_rank]
        score = sum(
            1.0 / (np.log2(cluster_rank[g] + 1) * np.log2(ref_rank[g] + 1))
            for g in shared
        )
        scored.append((cell_type, score, shared))
    scored.sort(key=lambda x: x[1], reverse=True)
    best, second = scored[:2]
    return {
        f"{prefix}_suggested_annotation": best[0],
        f"{prefix}_best_score": round(best[1], 6),
        f"{prefix}_second_annotation": second[0],
        f"{prefix}_second_score": round(second[1], 6),
        f"{prefix}_score_margin": round(best[1] - second[1], 6),
        f"{prefix}_n_matched_markers": len(best[2]),
        f"{prefix}_matched_markers": ";".join(best[2]),
    }


def find_column(df, choices):
    for col in choices:
        if col in df.columns:
            return col
    raise RuntimeError(f"None of these columns were found: {choices}; present={list(df.columns)}")


def make_suggestions(rank_path, template_path, qc_path, level1_reference, level2_reference, out_path):
    ranks = pd.read_csv(rank_path, dtype=str)
    template = pd.read_csv(template_path, dtype={"cluster": str}).fillna("")
    qc = pd.read_csv(qc_path, dtype={"cluster": str}).fillna("")

    group_col = find_column(ranks, ["group", "cluster"])
    gene_col = find_column(ranks, ["gene_symbol", "names", "gene"])
    ranks[group_col] = ranks[group_col].astype(str)
    ranks[gene_col] = ranks[gene_col].astype(str).str.upper()

    rows = []
    for cluster in template["cluster"].astype(str):
        cluster_genes = ranks.loc[ranks[group_col] == cluster, gene_col].head(100).tolist()
        row = {"cluster": cluster}
        row.update(score_reference(cluster_genes, level1_reference, "hbca_level1"))
        row.update(score_reference(cluster_genes, level2_reference, "hbca_level2"))
        rows.append(row)

    suggestions = pd.DataFrame(rows)
    out = template.merge(suggestions, on="cluster", how="left")
    # Keep QC information beside the annotation decision when the QC file has a cluster column.
    if "cluster" in qc.columns:
        qc_extra = qc.rename(columns={c: f"qc_{c}" for c in qc.columns if c != "cluster"})
        out = out.merge(qc_extra, on="cluster", how="left")
    out.to_csv(out_path, index=False)
    print(f"Saved: {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Prepare reviewable HBCA-based Harmony/scVI annotation tables.")
    p.add_argument("--hbca-reference", required=True)
    p.add_argument("--hbca-level2-reference", required=True)
    p.add_argument("--scvi-rank", required=True)
    p.add_argument("--scvi-template", required=True)
    p.add_argument("--scvi-qc", required=True)
    p.add_argument("--harmony-rank", required=True)
    p.add_argument("--harmony-template", required=True)
    p.add_argument("--harmony-qc", required=True)
    p.add_argument("--outdir", required=True)
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    level1_reference = read_reference(args.hbca_reference)
    level2_reference = read_reference(args.hbca_level2_reference)
    print("HBCA level-1 cell types:", ", ".join(level1_reference), flush=True)
    print("HBCA level-2 subtypes:", ", ".join(level2_reference), flush=True)

    make_suggestions(args.scvi_rank, args.scvi_template, args.scvi_qc, level1_reference, level2_reference,
                     outdir / "scVI_manual_annotation_review_leiden_0_5.csv")
    make_suggestions(args.harmony_rank, args.harmony_template, args.harmony_qc, level1_reference, level2_reference,
                     outdir / "Harmony_manual_annotation_review_leiden_0_5.csv")


if __name__ == "__main__":
    main()
