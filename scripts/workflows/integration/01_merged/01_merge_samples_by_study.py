#!/usr/bin/env python3

from pathlib import Path
import argparse
import os
import re
import gc
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from scipy import sparse

parser = argparse.ArgumentParser(
    description="Merge final QC samples by Ensembl gene ID within each study."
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
MANIFEST_DIR = OUT / "outputs/manifests"
DATASET_OUTDIR = OUTDIR / "dataset_level_objects"

OUTDIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
DATASET_OUTDIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["Gray_2022", "Murrow_2022", "Kumar_2023", "Reed_2024"]

PAPER_MAP = {
    "Gray_2022": "Gray et al. 2022",
    "Murrow_2022": "Murrow et al. 2022",
    "Kumar_2023": "Kumar et al. 2023",
    "Reed_2024": "Reed et al. 2024",
}

OUT_MANIFEST = MANIFEST_DIR / "All4_final_qc_h5ads_used_for_ENSG_twostep_merge.tsv"
OUT_SAMPLE_SUMMARY = OUTDIR / "All4_final_qc_ENSG_twostep_sample_summary.csv"
OUT_DATASET_SUMMARY = OUTDIR / "All4_final_qc_ENSG_twostep_dataset_summary.csv"
META_COLS = [
    "Dataset", "Paper", "Sample", "Run", "Donor", "Sample_type", "Batch",
    "Age", "Menopause", "Parity", "Parity_Y_N", "Ethnicity", "Chemistry",
    "Sequencer", "CellRanger_version", "Reference", "Digestion_time",
    "Technical_replicate_group", "Input_type"
]

GENE_ID_COLS = ["gene_ids", "gene_id", "ensembl_id", "ensembl", "feature_id"]
GENE_SYMBOL_COLS = [
    "gene_symbols", "gene_symbol", "symbol", "gene_name",
    "gene_names", "feature_name", "features", "name"
]

GENE_SYMBOL_MAP = {}


def infer_sample(path):
    name = Path(path).name
    name = re.sub(r"\.h5ad$", "", name)
    if name.startswith("Gray_2022_") and name.endswith("_final_QC_genefiltered"):
        return name[len("Gray_2022_"):-len("_final_QC_genefiltered")]
    for suf in [
        ".final_qc_genefiltered",
        ".final_qc_filtered_mincells1",
        ".final_qc_filtered",
        ".filtered_mincells1",
        ".filtered",
    ]:
        if name.endswith(suf):
            name = name[:-len(suf)]
    return name


def clean_na(x):
    if pd.isna(x):
        return "NA"
    s = str(x).strip()
    if s.lower() in ["nan", "none", "", "na", "n/a"]:
        return "NA"
    return s


def looks_like_ensg(x):
    return str(x).startswith("ENSG")


def standardize_parity(x):
    s = clean_na(x)
    return {
        "0.0": "0", "1.0": "1", "2.0": "2", "3.0": "3",
        "0": "0", "1": "1", "2": "2", "3": "3",
        "NA": "NA",
    }.get(s, s)


def standardize_parity_yn(x):
    s = clean_na(x).lower()
    return {
        "0": "no", "0.0": "no",
        "1": "yes", "1.0": "yes",
        "2": "yes", "2.0": "yes",
        "3": "yes", "3.0": "yes",
        "no": "no", "yes": "yes",
        "na": "NA",
    }.get(s, s)


def standardize_chemistry(x):
    s = clean_na(x)
    return {
        "3' v2": "10x 3' v2",
        "10x Chromium 3' v2": "10x 3' v2",
        "3' v3": "10x 3' v3",
        "10x Genomics 3' V3": "10x 3' v3",
        "10x Genomics 3' v3": "10x 3' v3",
        "10x 3' v3": "10x 3' v3",
        "10x Genomics Next GEM 3'v3.1": "10x 3' v3.1",
        "10x Genomics Next GEM 3' v3.1": "10x 3' v3.1",
        "10x 3' v3.1": "10x 3' v3.1",
        "NA": "NA",
    }.get(s, s)


def standardize_menopause(x):
    s = clean_na(x)
    low = s.lower()
    return {
        "pre": "pre",
        "premenopausal": "pre",
        "pre-menopausal": "pre",
        "premeno": "pre",
        "post": "post",
        "postmenopausal": "post",
        "post-menopausal": "post",
        "postmeno": "post",
        "na": "NA",
    }.get(low, s)


def apply_reed_menopause_rule(obs):
    if "Age" not in obs.columns or "Menopause" not in obs.columns:
        return obs

    age = pd.to_numeric(obs["Age"].map(clean_na), errors="coerce")
    meno = obs["Menopause"].map(standardize_menopause)
    missing = meno.astype(str).str.upper().eq("NA")

    meno.loc[missing & (age < 40)] = "pre"
    meno.loc[missing & (age > 50)] = "post"
    meno.loc[missing & (age >= 40) & (age <= 50)] = "NA"

    obs["Menopause"] = meno
    return obs


def find_final_files():
    rows = []

    for ds in DATASETS:
        root = BASE / ds
        candidates = sorted(f for f in root.rglob("*.h5ad") if f.name.endswith((
            ".final_qc_filtered.h5ad", ".final_qc_filtered_mincells1.h5ad",
            ".final_qc_genefiltered.h5ad", "_final_QC_genefiltered.h5ad",
        )))
        candidates = [
            f for f in candidates
            if not {"old", "tmp", "backup", "archive"}.intersection(part.lower() for part in f.relative_to(root).parts)
            and "paper_matrix" not in str(f.relative_to(root)).lower()
            and "qc_metrics" not in str(f.relative_to(root)).lower()
            and "rough_filtered" not in str(f.relative_to(root)).lower()
            and "scrublet" not in str(f.relative_to(root)).lower()
            and "failed_harmonization" not in str(f.relative_to(root)).lower()
        ]

        selected = {}
        for f in candidates:
            sample = infer_sample(f)
            rank = 3 if "genefiltered" in f.name else (2 if "mincells1" in f.name else 1)
            if sample in selected and rank == selected[sample][0]:
                raise ValueError(f"Duplicate QC files for {ds}/{sample}: {selected[sample][1]} and {f}")
            if sample not in selected or rank > selected[sample][0]:
                selected[sample] = (rank, f)

        for sample, (_, f) in selected.items():
            rows.append({
                "Dataset": ds,
                "Paper": PAPER_MAP.get(ds, ds),
                "Sample_from_path": sample,
                "h5ad_path": str(f),
            })

    manifest = pd.DataFrame(rows)

    if manifest.empty:
        raise RuntimeError("No final_qc_filtered h5ad files found.")

    return manifest


def first_existing_col(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    return None


def normalize_gene_ids(gene_ids, path):
    gene_ids = pd.Series(gene_ids, dtype="string").str.strip()
    gene_ids = gene_ids.str.replace(r"\.\d+$", "", regex=True)

    bad = (
        gene_ids.isna()
        | gene_ids.str.lower().isin(["", "nan", "none", "na", "n/a"])
    )

    if bad.any():
        examples = gene_ids[bad].head(10).tolist()
        raise ValueError(
            f"Invalid/missing gene IDs in {path}: {bad.sum()} entries. "
            f"Examples: {examples}"
        )

    non_ensg = ~gene_ids.astype(str).str.startswith("ENSG")
    if non_ensg.any():
        examples = gene_ids[non_ensg].head(10).tolist()
        raise ValueError(
            f"Non-ENSG gene IDs detected in {path}: {non_ensg.sum()} entries. "
            f"Examples: {examples}"
        )

    return gene_ids.astype(str)


def choose_gene_symbols(adata, gene_ids, path):
    symbol_col = first_existing_col(adata.var, GENE_SYMBOL_COLS)

    if symbol_col is not None:
        raw_symbols = adata.var[symbol_col].astype(str)
        print(f"Using var['{symbol_col}'] as gene symbols for {path}")
    else:
        raw_symbols = pd.Series(adata.var_names.astype(str), index=adata.var.index)
        print(f"No gene symbol column found for {path}; using original var_names as symbols")

    old_var_names = pd.Series(adata.var_names.astype(str), index=adata.var.index)

    symbols = []
    for gid, sym, old in zip(gene_ids, raw_symbols, old_var_names):
        sym = clean_na(sym)
        old = clean_na(old)

        if sym != "NA" and not looks_like_ensg(sym):
            chosen = sym
        elif old != "NA" and not looks_like_ensg(old):
            chosen = old
        else:
            chosen = gid

        symbols.append(chosen)

        if chosen != gid and not looks_like_ensg(chosen):
            if gid not in GENE_SYMBOL_MAP:
                GENE_SYMBOL_MAP[gid] = chosen

    return pd.Series(symbols, index=adata.var.index, dtype="string")


def harmonize_genes_to_ensg(adata, path):
    old_var_names = pd.Index(adata.var_names.astype(str))
    gene_id_col = first_existing_col(adata.var, GENE_ID_COLS)

    if gene_id_col is not None:
        print(f"Using var['{gene_id_col}'] as gene IDs for {path}")
        gene_ids = normalize_gene_ids(adata.var[gene_id_col], path)
    elif all(looks_like_ensg(x) for x in old_var_names):
        print(f"No gene ID column found for {path}; using ENSG var_names")
        gene_ids = normalize_gene_ids(old_var_names, path)
    else:
        raise ValueError(
            f"No usable gene ID column found in var for {path}. "
            f"Available var columns: {list(adata.var.columns)}"
        )

    symbols = choose_gene_symbols(adata, gene_ids, path)

    adata.var["gene_id"] = gene_ids.values
    adata.var["gene_symbol"] = symbols.values
    adata.var["gene_symbol_original"] = old_var_names.values
    adata.var_names = gene_ids.values

    return adata


def collapse_duplicate_genes(adata):
    genes = pd.Index(adata.var_names.astype(str))

    if genes.is_unique:
        return adata

    print(f"Duplicate gene IDs detected: {genes.duplicated().sum()} duplicated columns. Collapsing by sum.")

    categories = pd.Index(pd.unique(genes))
    code_map = {g: i for i, g in enumerate(categories)}
    codes = np.array([code_map[g] for g in genes], dtype=int)

    n_old = adata.n_vars
    n_new = len(categories)

    G = sparse.csr_matrix(
        (np.ones(n_old, dtype=np.float32), (np.arange(n_old), codes)),
        shape=(n_old, n_new),
    )

    X = adata.X.tocsr() if sparse.issparse(adata.X) else sparse.csr_matrix(adata.X)
    X_new = X @ G

    layers_new = {}
    for lname, layer in adata.layers.items():
        L = layer.tocsr() if sparse.issparse(layer) else sparse.csr_matrix(layer)
        layers_new[lname] = L @ G

    var_old = adata.var.copy()
    var_old["_gene_id_tmp"] = genes.values

    var_new = var_old.groupby("_gene_id_tmp", sort=False).first()
    var_new.index = var_new.index.astype(str)
    var_new.index.name = None

    out = ad.AnnData(
        X=X_new.tocsr(),
        obs=adata.obs.copy(),
        var=var_new,
    )

    for lname, layer in layers_new.items():
        out.layers[lname] = layer.tocsr()

    return out


def standardize_obs(adata, dataset, path):
    obs = adata.obs.copy()

    # Avoid pandas Categorical assignment errors when filling new metadata values.
    for col in obs.columns:
        if isinstance(obs[col].dtype, pd.CategoricalDtype):
            obs[col] = obs[col].astype(str)

    sample_from_path = infer_sample(path)

    for col in META_COLS:
        if col not in obs.columns:
            obs[col] = "NA"

    obs["Dataset"] = dataset
    obs["Paper"] = PAPER_MAP.get(dataset, dataset)

    obs["Sample"] = obs["Sample"].map(clean_na)
    obs.loc[obs["Sample"].eq("NA"), "Sample"] = sample_from_path

    for col in [
        "Run", "Donor", "Sample_type", "Batch", "Age", "Ethnicity",
        "Sequencer", "CellRanger_version", "Reference",
        "Digestion_time", "Technical_replicate_group", "Input_type",
    ]:
        obs[col] = obs[col].map(clean_na)

    obs["Parity"] = obs["Parity"].map(standardize_parity)

    obs["Parity_Y_N"] = obs["Parity_Y_N"].map(standardize_parity_yn)
    missing_pyn = obs["Parity_Y_N"].astype(str).str.upper().eq("NA")
    parity_numeric = pd.to_numeric(obs["Parity"], errors="coerce")
    obs.loc[missing_pyn & parity_numeric.eq(0), "Parity_Y_N"] = "no"
    obs.loc[missing_pyn & parity_numeric.gt(0), "Parity_Y_N"] = "yes"

    obs["Chemistry"] = obs["Chemistry"].map(standardize_chemistry)
    obs["Menopause"] = obs["Menopause"].map(standardize_menopause)

    if dataset == "Reed_2024":
        obs = apply_reed_menopause_rule(obs)

    adata.obs = obs
    return adata


def preserve_raw_counts_only(adata):
    if "counts" in adata.layers:
        counts = adata.layers["counts"]
    else:
        counts = adata.X

    counts = counts.tocsr() if sparse.issparse(counts) else sparse.csr_matrix(counts)

    adata.layers.clear()
    adata.layers["counts"] = counts.copy()
    adata.X = counts.copy()

    adata.raw = None
    adata.uns.clear()
    adata.obsm.clear()
    adata.varm.clear()
    adata.obsp.clear()

    return adata


def make_unique_cell_ids(adata, dataset, path):
    original_ids = adata.obs_names.astype(str).to_numpy()
    samples = adata.obs["Sample"].astype(str).to_numpy()

    adata.obs["original_cell_id"] = original_ids
    adata.obs["source_h5ad"] = str(path)

    adata.obs_names = [
        f"{dataset}__{samples[i]}__{original_ids[i]}"
        for i in range(adata.n_obs)
    ]

    if not adata.obs_names.is_unique:
        adata.obs_names_make_unique()

    return adata


def patch_gene_symbols(adata):
    if "gene_symbol" not in adata.var.columns:
        adata.var["gene_symbol"] = adata.var_names.astype(str)

    symbols = []
    for gid, current in zip(adata.var_names.astype(str), adata.var["gene_symbol"].astype(str)):
        if gid in GENE_SYMBOL_MAP:
            symbols.append(GENE_SYMBOL_MAP[gid])
        elif current and current.lower() not in ["nan", "none", "na", ""]:
            symbols.append(current)
        else:
            symbols.append(gid)

    adata.var["gene_symbol"] = symbols
    adata.var["gene_id"] = adata.var_names.astype(str)
    return adata


def ensure_sparse_counts(a):
    if "counts" in a.layers and not sparse.issparse(a.layers["counts"]):
        a.layers["counts"] = sparse.csr_matrix(a.layers["counts"])
    if not sparse.issparse(a.X):
        a.X = sparse.csr_matrix(a.X)
    return a


def sanitize_dataframe_for_h5ad(df):
    df = df.copy()

    for col in df.columns:
        s = df[col]

        if pd.api.types.is_categorical_dtype(s):
            df[col] = s.astype(str)
        elif pd.api.types.is_bool_dtype(s):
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


def load_one_sample(row):
    dataset = row["Dataset"]
    path = Path(row["h5ad_path"])

    print(f"Reading: {dataset} | {path}")
    a = sc.read_h5ad(path)

    a = harmonize_genes_to_ensg(a, path)
    a = standardize_obs(a, dataset, path)
    a = preserve_raw_counts_only(a)
    a = collapse_duplicate_genes(a)
    a = make_unique_cell_ids(a, dataset, path)
    a = ensure_sparse_counts(a)

    return a


def summarize_adata(a, dataset, path):
    row = {
        "Dataset": dataset,
        "Paper": PAPER_MAP.get(dataset, dataset),
        "h5ad_path": str(path),
        "n_cells": a.n_obs,
        "n_genes": a.n_vars,
    }

    for col in [
        "Sample", "Donor", "Batch", "Technical_replicate_group",
        "Chemistry", "Menopause", "Parity", "Parity_Y_N", "Sample_type",
    ]:
        vals = a.obs[col].dropna().astype(str).unique() if col in a.obs.columns else []
        row[f"{col}_n_unique"] = len(vals)
        row[f"{col}_values"] = ";".join(vals[:40])

    return row


def summarize_dataset_object(a, dataset, path):
    row = {
        "Dataset": dataset,
        "Paper": PAPER_MAP.get(dataset, dataset),
        "n_cells": a.n_obs,
        "n_genes": a.n_vars,
        "n_samples": a.obs["Sample"].nunique() if "Sample" in a.obs.columns else np.nan,
        "n_donors": a.obs["Donor"].nunique() if "Donor" in a.obs.columns else np.nan,
        "h5ad_path": str(path),
    }

    for col in ["Chemistry", "Parity", "Parity_Y_N", "Menopause"]:
        vals = a.obs[col].dropna().astype(str).unique() if col in a.obs.columns else []
        row[f"{col}_values"] = ";".join(vals[:40])

    return row


print("Finding final QC h5ads...")
manifest = find_final_files()
manifest.to_csv(OUT_MANIFEST, sep="\t", index=False)

print("\nFiles selected:")
print(manifest.groupby("Dataset").size())
print(manifest.to_string(index=False))

sample_summary_rows = []
dataset_summary_rows = []

for dataset in DATASETS:
    print("\n" + "=" * 120)
    print(f"BUILDING DATASET-LEVEL OBJECT: {dataset}")
    print("=" * 120)

    sub = manifest[manifest["Dataset"] == dataset].copy()
    if sub.empty:
        raise RuntimeError(f"No selected files for dataset: {dataset}")

    sample_adatas = []

    for _, row in sub.iterrows():
        a = load_one_sample(row)
        sample_summary_rows.append(summarize_adata(a, dataset, row["h5ad_path"]))
        sample_adatas.append(a)

    print(f"\nConcatenating samples within {dataset} using OUTER join...")
    ds_adata = ad.concat(
        sample_adatas,
        join="outer",
        merge="first",
        uns_merge=None,
        label=None,
        index_unique=None,
        fill_value=0,
    )

    ds_adata = patch_gene_symbols(ds_adata)
    ds_adata = ensure_sparse_counts(ds_adata)
    ds_adata = sanitize_adata_for_h5ad(ds_adata)

    if not ds_adata.obs_names.is_unique:
        raise RuntimeError(f"Dataset-level obs_names are not unique for {dataset}")

    print(ds_adata)
    print("Chemistry:")
    print(ds_adata.obs["Chemistry"].value_counts(dropna=False))
    print("Parity:")
    print(ds_adata.obs["Parity"].value_counts(dropna=False))

    dataset_path = DATASET_OUTDIR / f"{dataset}_datasetOuter_ENSG_raw_counts.h5ad"
    print(f"Writing dataset-level object: {dataset_path}")
    ds_adata.write_h5ad(dataset_path, compression="gzip")

    dataset_summary_rows.append(summarize_dataset_object(ds_adata, dataset, dataset_path))

    del sample_adatas
    del ds_adata
    gc.collect()

pd.DataFrame(sample_summary_rows).to_csv(OUT_SAMPLE_SUMMARY, index=False)
pd.DataFrame(dataset_summary_rows).to_csv(OUT_DATASET_SUMMARY, index=False)
