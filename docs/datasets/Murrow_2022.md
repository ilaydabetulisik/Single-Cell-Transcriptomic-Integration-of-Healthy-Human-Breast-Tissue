# Murrow_2022

## Core inputs

- FASTQ files
- Cell Ranger sample sheet
- Cell Ranger-compatible human transcriptome reference
- harmonized sample and donor metadata

## Additional Batch 3 inputs

Provide these paths relative to `$SCRNA_PROJECT_ROOT/Murrow_2022/`.

- `cellranger/out/Murrow_batch3_GSM/outs/filtered_feature_bc_matrix/` for the Cell Ranger matrix
- `analysis/demultiplexing/GSE198732_RM.barcode.counts_Batch3_Live.rds` for barcode counts
- `analysis/demultiplexing/metadata_deep_inspect/RM_metadata_full.tsv` for published cell metadata
- `analysis/demultiplexing/rds_rematch/batch3_donors.txt` for the local donor list

The [Batch 3 job](../../scripts/datasets/Murrow_2022/01_demultiplexing/run_batch3_demultiplexing.sbatch) runs steps 01 through 06 in order. The final step writes `cellranger/out/Murrow_batch3_rematched_final/Murrow_batch3_matrix.h5ad`, which the QC script reads.

## Batch 3 demultiplexing

Batch 3 contains multiplexed cells and therefore requires donor assignment before
standard QC. Published barcode counts are matched to Cell Ranger cell barcodes.
For each matched cell, the workflow records the highest and second-highest barcode
counts, total barcode count and `top_barcode_fraction`.

BAR labels are mapped to RM donor identifiers using cell barcodes shared with the
published metadata. The local donor list selects Batch 3 donors. Cells without a calculable
`top_barcode_fraction` are excluded before QC. Finite low-confidence values are
retained; no additional 0.5 or 0.7 cutoff is applied.

Batch 3 is processed as one QC unit, with donor labels retained in `obs`.

## Quality control

Individually processed samples and the donor-assigned Batch 3 object undergo the
common QC workflow: metadata attachment, QC metric calculation, initial
filtering, Scrublet doublet detection, MAD-based filtering and removal of
unexpressed genes.

## Outputs

- donor-assigned Batch 3 H5AD and demultiplexing summary
- stage-specific QC H5AD files for individual samples and Batch 3
- final QC, gene-filtered Murrow H5AD files under `Murrow_2022/FINAL/h5ad`

These final QC, gene-filtered objects are used as the Murrow inputs to the
multi-study merge.

## Validation

Under `Murrow_2022/analysis/inputs/04_paper_validation/`, provide
`murrow_final_h5ad_manifest.tsv` (first column `label`, second column `h5ad` with absolute paths) and a `paper_matrix_export/` directory with

- `GSE198732_RM.raw.counts.matrix.mtx.gz` (genes by cells)
- `GSE198732_RM.genes.tsv` and `GSE198732_RM.cells.tsv` (one ID per line in matrix order)
- `GSE198732_RM.metadata.csv` (columns `Sample`, `Batch` and `Sample.Batch`, one row per cell in matrix order)

Run `matched_cell_correlation.py` through the validation launcher. Once the
Batch 3 correlations are available, run `batch3_donor_correlations.py` to
summarize them by donor.

Reprocessed cells are compared with the published Murrow expression matrix using
matched-cell correlations. Batch 3 validation is evaluated at inferred donor level
so that multiplexed donors are represented separately. The published expression
matrix is a validation input and is not used to construct the integration objects.

## Code

- `scripts/datasets/Murrow_2022/01_demultiplexing`
- `scripts/datasets/Murrow_2022/02_preprocessing_qc`
- `scripts/datasets/Murrow_2022/paper_validation`
