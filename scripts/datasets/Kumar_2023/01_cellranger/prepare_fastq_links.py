#!/usr/bin/env python3

from pathlib import Path
import pandas as pd
import re
import os

PROJECT = Path(os.environ["SCRNA_PROJECT_ROOT"]) / "Kumar_2023"
CELLRANGER = PROJECT / "cellranger"

FASTQ_DIR = PROJECT / "fastq"
LINK_BASE = CELLRANGER / "fastq_links_by_sample_id"
LOG_DIR = CELLRANGER / "logs"
SAMPLESHEET_DIR = CELLRANGER / "samplesheet"

META_CANDIDATES = [
    PROJECT / "metadata/merged/Kumar_2023_merge_metadata.csv",
    PROJECT / "metadata/merged/Kumar_2023_merged_metadata.csv",
]

GROUP_LIST = SAMPLESHEET_DIR / "kumar_sample_id_samplesheet.csv"
GROUP_SUMMARY = LOG_DIR / "kumar_cellranger_sample_id_group_summary.tsv"
PROBLEM_FILE = LOG_DIR / "kumar_fastq_linking_problems.tsv"

LINK_BASE.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
SAMPLESHEET_DIR.mkdir(parents=True, exist_ok=True)

def find_metadata_file():
    for p in META_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Could not find merged metadata. Checked:\n" +
        "\n".join(str(p) for p in META_CANDIDATES)
    )

def sanitize_filename(x):
    x = str(x).strip()
    x = re.sub(r"[^A-Za-z0-9_-]+", "_", x)
    x = re.sub(r"_+", "_", x)
    return x.strip("_")

def find_fastq(run, suffix):
    matches = sorted(FASTQ_DIR.glob(f"{run}_{suffix}.fastq.gz"))
    return matches

META = find_metadata_file()
print(f"Using metadata: {META}")

meta = pd.read_csv(META, sep=";", dtype=str, keep_default_na=False)
meta.columns = meta.columns.str.strip()

for c in meta.columns:
    meta[c] = meta[c].astype(str).str.strip()

required = ["Run", "Sample ID", "Library Name", "Donor"]
missing = [c for c in required if c not in meta.columns]
if missing:
    raise ValueError(f"Missing required columns in metadata: {missing}")

problems = []
summary_records = []
group_records = []

for sample_id, g in meta.groupby("Sample ID", sort=True):
    sample_id = str(sample_id).strip()
    cr_id = sanitize_filename(sample_id)

    runs = sorted(set(g["Run"].astype(str)))
    donors = sorted(set(g["Donor"].astype(str)))
    libraries = sorted(set(g["Library Name"].astype(str)))

    if len(donors) != 1:
        problems.append({
            "cellranger_id": cr_id,
            "Sample ID": sample_id,
            "problem": "Multiple donors for one Sample ID",
            "details": ";".join(donors),
        })

    if len(libraries) != 1:
        problems.append({
            "cellranger_id": cr_id,
            "Sample ID": sample_id,
            "problem": "Multiple Library Names for one Sample ID",
            "details": ";".join(libraries),
        })

    sample_link_dir = LINK_BASE / cr_id
    sample_link_dir.mkdir(parents=True, exist_ok=True)

    # Remove old symlinks in this sample folder
    for old in sample_link_dir.glob("*.fastq.gz"):
        if old.is_symlink():
            old.unlink()

    lane_number = 1
    n_i1 = 0
    n_r1 = 0
    n_r2 = 0

    for run in runs:
        # Kumar mapping confirmed by read length:
        # _1 = I1, 8 bp
        # _2 = R1, 28 bp
        # _3 = R2, 89-91 bp
        i1_files = find_fastq(run, "1")
        r1_files = find_fastq(run, "2")
        r2_files = find_fastq(run, "3")

        if len(i1_files) != 1 or len(r1_files) != 1 or len(r2_files) != 1:
            problems.append({
                "cellranger_id": cr_id,
                "Sample ID": sample_id,
                "problem": "Missing or duplicated FASTQ file for run",
                "details": (
                    f"{run}: "
                    f"I1(_1)={len(i1_files)}, "
                    f"R1(_2)={len(r1_files)}, "
                    f"R2(_3)={len(r2_files)}"
                ),
            })
            continue

        lane = f"L{lane_number:03d}"

        src_i1 = i1_files[0].resolve()
        src_r1 = r1_files[0].resolve()
        src_r2 = r2_files[0].resolve()

        dst_i1 = sample_link_dir / f"{cr_id}_S1_{lane}_I1_001.fastq.gz"
        dst_r1 = sample_link_dir / f"{cr_id}_S1_{lane}_R1_001.fastq.gz"
        dst_r2 = sample_link_dir / f"{cr_id}_S1_{lane}_R2_001.fastq.gz"

        os.symlink(src_i1, dst_i1)
        os.symlink(src_r1, dst_r1)
        os.symlink(src_r2, dst_r2)

        n_i1 += 1
        n_r1 += 1
        n_r2 += 1
        lane_number += 1

    summary_records.append({
        "cellranger_id": cr_id,
        "Sample ID": sample_id,
        "Donor": ";".join(donors),
        "Library Name": ";".join(libraries),
        "n_runs": len(runs),
        "runs": ";".join(runs),
        "n_I1_links": n_i1,
        "n_R1_links": n_r1,
        "n_R2_links": n_r2,
        "fastq_dir": str(sample_link_dir),
    })

    group_records.append({
        "cellranger_id": cr_id,
        "Sample ID": sample_id,
        "fastq_dir": str(sample_link_dir),
        "n_runs": len(runs),
    })

summary = pd.DataFrame(summary_records)
groups = pd.DataFrame(group_records)
problem_df = pd.DataFrame(problems)

summary.to_csv(GROUP_SUMMARY, sep="\t", index=False)
groups[["cellranger_id", "fastq_dir"]].to_csv(GROUP_LIST, index=False)
problem_df.to_csv(PROBLEM_FILE, sep="\t", index=False)

print()
print("Group list written:")
print(GROUP_LIST)

print()
print("Group summary written:")
print(GROUP_SUMMARY)

print()
print("Problem file written:")
print(PROBLEM_FILE)

print()
print("Number of Sample ID groups:", len(groups))

print()
print("Runs per Sample ID:")
print(summary["n_runs"].value_counts().sort_index().to_string())

print()
print("FASTQ links per group:")
print(summary[["n_I1_links", "n_R1_links", "n_R2_links"]].describe().round(2).to_string())

print()
print("Number of problems:", len(problem_df))
