"""Run Cell Ranger on a study sheet or a single SLURM array row."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess


def reed_prefixes(folder, name):
    pattern = re.compile(rf"({re.escape(name)}(?:--.*)?)_S\d+_L\d{{3}}_R1_001\.fastq\.gz")
    hits = {m[1] for f in folder.iterdir() if f.is_file() and (m := pattern.fullmatch(f.name))}
    if not hits:
        raise ValueError(f"No R1 files for {name} in {folder}")
    return ",".join(sorted(hits))


def count(args, row):
    if args.study == "Reed_2024":
        sample, name, folder = row[:3]
        if row[-1] != "OK" or not name:
            raise ValueError(f"Check Reed sample {sample} (status {row[-1]})")
    else:
        sample, folder = row[:2]
        name = (",".join(row[2:]) if args.study == "shared" else "") or sample
    if not sample or sample in (".", "..") or "/" in sample or not folder:
        raise ValueError("Invalid sample ID or FASTQ directory")
    folder = Path(folder).resolve(strict=True)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    target = args.output / sample
    if (target / "outs/filtered_feature_bc_matrix").is_dir():
        print(f"Skipping completed sample {sample}")
        return
    if (target / "_lock").exists():
        raise RuntimeError(f"Cell Ranger lock present for {sample}")
    if args.study == "Reed_2024":
        name = reed_prefixes(folder, name)
    memory = "60" if args.study == "Gray_2022" else "90"
    subprocess.run([
        os.environ.get("CELLRANGER_BIN", "cellranger"), "count", f"--id={sample}",
        "--create-bam=false", f"--transcriptome={args.reference}", f"--fastqs={folder}",
        f"--sample={name}", "--localcores=" + os.environ.get("SLURM_CPUS_PER_TASK", "8"),
        "--localmem=" + os.environ.get("CELLRANGER_LOCALMEM_GB", memory),
    ], cwd=args.output, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["Gray_2022", "Kumar_2023", "Reed_2024", "shared"])
    parser.add_argument("sheet", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.reference = args.reference.resolve(strict=True)
    if not args.reference.is_dir():
        parser.error("Reference must be a directory")
    with args.sheet.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        next(reader, None)
        rows = [row for row in reader if row]
    if not rows:
        parser.error("Empty sample sheet")
    if args.study != "Gray_2022":
        task = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
        if not 1 <= task <= len(rows):
            parser.error("Array index outside sample sheet")
        rows = [rows[task - 1]]
    args.output.mkdir(parents=True, exist_ok=True)
    for row in rows:
        count(args, row)


if __name__ == "__main__":
    main()
