#!/usr/bin/env python3

from pathlib import Path
import argparse
import os
import gc
import pandas as pd
import scanpy as sc
import anndata as ad
from scipy import sparse

parser = argparse.ArgumentParser(
    description="Merge four studies using shared Ensembl gene IDs."
)
parser.add_argument(
    "--project-root",
    default=os.environ.get("SCRNA_PROJECT_ROOT"),
    required=os.environ.get("SCRNA_PROJECT_ROOT") is None,
    help="project root (or set SCRNA_PROJECT_ROOT).",
)
parser.add_argument(
    "--workspace",
    default=None,
    help="Merged workspace; default: <project-root>/integration/merged.",
)
args = parser.parse_args()

BASE = Path(args.project_root).resolve()
OUT = Path(args.workspace).resolve() if args.workspace else BASE / "integration/merged"
OUTDIR = OUT / "outputs/merged_h5ad"
DATASET_OUTDIR = OUTDIR / "dataset_level_objects"
COMMON_OUTDIR = OUTDIR / "dataset_level_common_gene_objects"
COMMON_OUTDIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["Gray_2022", "Murrow_2022", "Kumar_2023", "Reed_2024"]

OUT_H5AD = OUTDIR / "merged_raw_counts.h5ad"
OUT_GENE_PRESENCE = OUTDIR / "All4_final_qc_ENSG_twostep_gene_presence_by_dataset.csv"
OUT_MARKER_CHECK = OUTDIR / "All4_final_qc_ENSG_twostep_marker_gene_presence_check.csv"
OUT_METADATA_LEVELS = OUTDIR / "All4_final_qc_ENSG_twostep_metadata_levels.csv"

MARKERS = [
    "EPCAM", "KRT8", "KRT18", "KRT19",
    "KRT14", "KRT5", "ACTA2", "TAGLN",
    "COL1A1", "COL1A2", "PECAM1", "VWF",
    "PTPRC", "LYZ", "MS4A1", "CD3D",
    "ESR1", "PGR", "ERBB2", "MKI67"
]

META_COLS = [
    "Dataset", "Paper", "Sample", "Run", "Donor", "Sample_type", "Batch",
    "Age", "Menopause", "Parity", "Parity_Y_N", "Ethnicity", "Chemistry",
    "Sequencer", "CellRanger_version", "Reference", "Digestion_time",
    "Technical_replicate_group", "Input_type"
]


def clean_na(x):
    if pd.isna(x):
        return "NA"
    s = str(x).strip()
    if s.lower() in ["nan", "none", "", "na", "n/a"]:
        return "NA"
    return s


def dataset_path(dataset):
    return DATASET_OUTDIR / f"{dataset}_datasetOuter_ENSG_raw_counts.h5ad"


def common_path(dataset):
    return COMMON_OUTDIR / f"{dataset}_commonGenes_ENSG_raw_counts_Xonly.h5ad"


def ensure_sparse_x(a):
    if not sparse.issparse(a.X):
        a.X = sparse.csr_matrix(a.X)
    else:
        a.X = a.X.tocsr()
    return a


def drop_extra_slots(a):
    a.layers.clear()
    a.raw = None
    a.uns.clear()
    a.obsm.clear()
    a.varm.clear()
    a.obsp.clear()
    return a


def sanitize_dataframe_for_h5ad(df):
    df = df.copy()
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            df[col] = s.fillna(False).astype(bool)
        elif pd.api.types.is_numeric_dtype(s):
            df[col] = s
        else:
            df[col] = s.map(clean_na).astype(str)
    return df


def sanitize_adata_for_h5ad(a):
    a.obs = sanitize_dataframe_for_h5ad(a.obs)
    a.var = sanitize_dataframe_for_h5ad(a.var)
    return a


print("Reading gene sets one dataset at a time...")
gene_sets = {}
gene_symbol_maps = {}

for ds in DATASETS:
    path = dataset_path(ds)
    print(f"Reading: {path}")
    a = sc.read_h5ad(path)

    gene_sets[ds] = set(a.var_names.astype(str))

    if "gene_symbol" in a.var.columns:
        gene_symbol_maps[ds] = dict(zip(a.var_names.astype(str), a.var["gene_symbol"].astype(str)))
    else:
        gene_symbol_maps[ds] = {g: g for g in a.var_names.astype(str)}

    del a
    gc.collect()

all_genes = sorted(set().union(*gene_sets.values()))
rows = []

for g in all_genes:
    present = [ds for ds in DATASETS if g in gene_sets[ds]]
    symbol = g

    for ds in DATASETS:
        if g in gene_symbol_maps[ds] and gene_symbol_maps[ds][g] != g:
            symbol = gene_symbol_maps[ds][g]
            break

    rows.append({
        "gene_id": g,
        "gene_symbol": symbol,
        "n_datasets_present": len(present),
        "datasets_present": ";".join(present),
    })

gene_presence = pd.DataFrame(rows)
gene_presence.to_csv(OUT_GENE_PRESENCE, index=False)

print("\nGene presence by dataset:")
print(gene_presence["n_datasets_present"].value_counts().sort_index())

common_genes = sorted(set.intersection(*[gene_sets[ds] for ds in DATASETS]))
print(f"\nCommon genes across all datasets: {len(common_genes)}")

if len(common_genes) == 0:
    raise RuntimeError("No common genes found across all datasets.")

del gene_sets
gc.collect()

print("\nWriting common-gene X-only dataset objects one at a time...")
for ds in DATASETS:
    in_path = dataset_path(ds)
    out_path = common_path(ds)

    print(f"\nSubsetting {ds}")
    print(f"Input:  {in_path}")
    print(f"Output: {out_path}")

    a = sc.read_h5ad(in_path)
    a = drop_extra_slots(a)
    a = ensure_sparse_x(a)
    gc.collect()

    a = a[:, common_genes].copy()
    a = drop_extra_slots(a)
    a = ensure_sparse_x(a)
    a = sanitize_adata_for_h5ad(a)

    print(a)
    a.write_h5ad(out_path, compression="gzip")

    del a
    gc.collect()

print("\nReloading common-gene X-only objects for final concat...")
common_objects = []

for ds in DATASETS:
    path = common_path(ds)
    print(f"Reading: {path}")
    a = sc.read_h5ad(path)
    a = drop_extra_slots(a)
    a = ensure_sparse_x(a)
    common_objects.append(a)

print("\nConcatenating final merged object...")
merged = ad.concat(
    common_objects,
    join="inner",
    merge="first",
    uns_merge=None,
    label=None,
    index_unique=None,
)

merged = drop_extra_slots(merged)
merged = ensure_sparse_x(merged)
merged = sanitize_adata_for_h5ad(merged)

if not merged.obs_names.is_unique:
    raise RuntimeError("Merged obs_names are not unique.")

print("\nFINAL MERGED OBJECT:")
print(merged)

print("\nDataset counts:")
print(merged.obs["Dataset"].value_counts(dropna=False))

print("\nPaper counts:")
print(merged.obs["Paper"].value_counts(dropna=False))

print("\nChemistry values:")
print(merged.obs["Chemistry"].value_counts(dropna=False))

print("\nParity values:")
print(merged.obs["Parity"].value_counts(dropna=False))

print("\nMenopause values:")
print(merged.obs["Menopause"].value_counts(dropna=False))

marker_rows = []
final_symbols = set(merged.var["gene_symbol"].astype(str)) if "gene_symbol" in merged.var.columns else set()

for marker in MARKERS:
    row = {"marker_symbol": marker}

    for ds, a in zip(DATASETS, common_objects):
        symbols = set(a.var["gene_symbol"].astype(str)) if "gene_symbol" in a.var.columns else set()
        row[f"{ds}_present"] = marker in symbols

    row["final_merged_present"] = marker in final_symbols
    marker_rows.append(row)

pd.DataFrame(marker_rows).to_csv(OUT_MARKER_CHECK, index=False)

print("\nMarker check:")
print(pd.DataFrame(marker_rows).to_string(index=False))

metadata_levels = []
for col in META_COLS:
    if col in merged.obs.columns:
        vc = merged.obs[col].astype(str).value_counts(dropna=False)
        for val, n in vc.items():
            metadata_levels.append({
                "metadata_column": col,
                "value": val,
                "n_cells": int(n),
            })

pd.DataFrame(metadata_levels).to_csv(OUT_METADATA_LEVELS, index=False)

print("\nWriting final merged object:")
print(OUT_H5AD)
merged.write_h5ad(OUT_H5AD, compression="gzip")

print("\nDONE")
print(f"Final merged h5ad: {OUT_H5AD}")
print("The merged object stores raw counts in adata.X only.")
print(f"Gene presence:     {OUT_GENE_PRESENCE}")
print(f"Marker check:      {OUT_MARKER_CHECK}")
print(f"Metadata levels:   {OUT_METADATA_LEVELS}")
