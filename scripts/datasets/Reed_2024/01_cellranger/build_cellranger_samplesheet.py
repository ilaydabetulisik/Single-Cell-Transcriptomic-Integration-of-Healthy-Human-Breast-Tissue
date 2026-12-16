#!/usr/bin/env python3

import csv
import re
import os
from pathlib import Path
from collections import defaultdict

BASE = Path(os.environ["SCRNA_PROJECT_ROOT"]) / "Reed_2024"

META = BASE / "metadata" / "merged" / "Reed_2024_merged_metadata.csv"
RAW = BASE / "raw_fastq"
OUTDIR = BASE / "metadata" / "cellranger"
OUTDIR.mkdir(parents=True, exist_ok=True)

OUT = OUTDIR / "Reed_2024_cellranger_samplesheet.csv"

# Read metadata
with open(META, newline="") as f:
    first = f.readline()
    delim = ";" if first.count(";") > first.count(",") else ","

with open(META, newline="") as f:
    reader = csv.DictReader(f, delimiter=delim)
    rows = list(reader)

# Collapse metadata by sample
meta_by_sample = {}
for r in rows:
    sample = r["Sample name"].strip()
    if sample and sample not in meta_by_sample:
        meta_by_sample[sample] = r

# Collect FASTQs by sample
fastqs_by_sample = defaultdict(list)

for fq in RAW.glob("*.fastq.gz"):
    name = fq.name
    sample = name.split("--")[0] if "--" in name else name.split("_S")[0]
    fastqs_by_sample[sample].append(name)

samples = sorted(meta_by_sample)

out_rows = []

for sample in samples:
    meta = meta_by_sample[sample]
    fqs = sorted(fastqs_by_sample.get(sample, []))

    r1 = [x for x in fqs if "_R1_" in x]
    r2 = [x for x in fqs if "_R2_" in x]
    i1 = [x for x in fqs if "_I1_" in x]

    s_indexes = sorted(set(re.findall(r"_S\d+_", " ".join(fqs))))
    s_indexes = [x.strip("_") for x in s_indexes]

    lanes = sorted(set(re.findall(r"_L\d{3}_", " ".join(fqs))))
    lanes = [x.strip("_") for x in lanes]

    out_rows.append({
        "cellranger_id": sample.replace("-", "_"),
        "sample_name": sample,
        "fastq_dir": str(RAW),
        "donor": meta.get("Donor", ""),
        "fraction": meta.get("Fraction", ""),
        "age": meta.get("Age", ""),
        "parity": meta.get("Parity", ""),
        "menopause": meta.get("Menopause", ""),
        "ethnicity": meta.get("Ethnicity", ""),
        "chemistry": meta.get("Chemistry", ""),
        "technical_replicate_group": meta.get("Technical replicate group", ""),
        "batch": meta.get("Batch", ""),
        "n_fastq": len(fqs),
        "n_R1": len(r1),
        "n_R2": len(r2),
        "n_I1": len(i1),
        "S_indexes": ",".join(s_indexes),
        "lanes": ",".join(lanes),
        "status": "OK" if len(r1) == len(r2) and len(r1) > 0 else "CHECK"
    })

# Write sample sheet
fieldnames = list(out_rows[0].keys())

with open(OUT, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(out_rows)

print(f"Saved: {OUT}")
print(f"Samples: {len(out_rows)}")

print("\nStatus counts:")
status_counts = defaultdict(int)
for r in out_rows:
    status_counts[r["status"]] += 1

for k, v in status_counts.items():
    print(k, v)

print("\nCHECK samples:")
for r in out_rows:
    if r["status"] != "OK":
        print(r["sample_name"], r["n_fastq"], r["n_R1"], r["n_R2"], r["n_I1"])
