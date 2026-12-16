#!/usr/bin/env python3

"""Remove genes not detected in any retained Gray_2022 cell."""

import argparse
import os
from pathlib import Path

import pandas as pd
import scanpy as sc


DEFAULT_GRAY_ROOT = Path(os.environ["SCRNA_PROJECT_ROOT"]) / "Gray_2022"
DEFAULT_RUNS = ("SRR15254360", "SRR15254362")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Filter genes detected in fewer than --min-cells retained cells."
    )
    parser.add_argument("--gray-root", type=Path, default=DEFAULT_GRAY_ROOT)
    parser.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
    parser.add_argument("--min-cells", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.min_cells < 1:
        raise ValueError("--min-cells must be at least 1")

    gray_root = args.gray_root.resolve()
    input_dir = (
        gray_root / "analysis" / "outputs" / "01_preprocessing_qc" / "final_qc_h5ad"
    )
    output_dir = gray_root / "FINAL" / "h5ad"
    table_dir = gray_root / "analysis" / "outputs" / "02_gene_filtering" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for run in args.runs:
        input_file = input_dir / f"{run}.final_qc_filtered.h5ad"
        output_file = output_dir / f"Gray_2022_{run}_final_QC_genefiltered.h5ad"

        if not input_file.is_file():
            raise FileNotFoundError(f"Input h5ad not found: {input_file}")
        if output_file.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing output: {output_file}"
            )

        print(f"\nProcessing {run}")
        print(f"Input:  {input_file}")
        adata = sc.read_h5ad(input_file)
        cells_before, genes_before = adata.shape

        sc.pp.filter_genes(adata, min_cells=args.min_cells)
        cells_after, genes_after = adata.shape

        adata.uns["gene_filtering"] = {
            "applied": True,
            "min_cells": int(args.min_cells),
            "input_file": str(input_file),
            "output_file": str(output_file),
            "cells_before": int(cells_before),
            "genes_before": int(genes_before),
            "cells_after": int(cells_after),
            "genes_after": int(genes_after),
            "genes_removed": int(genes_before - genes_after),
        }
        adata.write(output_file)

        print(f"Output: {output_file}")
        print(f"Shape: ({cells_before}, {genes_before}) -> ({cells_after}, {genes_after})")
        summary_rows.append(
            {
                "run": run,
                "input_file": str(input_file),
                "output_file": str(output_file),
                "cells_before": cells_before,
                "genes_before": genes_before,
                "cells_after": cells_after,
                "genes_after": genes_after,
                "genes_removed": genes_before - genes_after,
                "min_cells": args.min_cells,
            }
        )

    summary_file = table_dir / "Gray_2022_gene_filtering_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_file, index=False)
    print(f"\nSummary: {summary_file}")


if __name__ == "__main__":
    main()
