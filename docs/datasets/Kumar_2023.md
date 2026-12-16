# Kumar_2023

## Core inputs

- FASTQ files
- Cell Ranger sample sheet
- Cell Ranger-compatible human transcriptome reference
- harmonized sample and donor metadata

## Processing

Samples are quantified with Cell Ranger and processed independently with the common
QC workflow. Metadata are attached to each AnnData object before QC metric
calculation, initial filtering, Scrublet doublet detection and MAD-based filtering.
Genes absent from all retained cells are removed from the final objects.

## Outputs

- Cell Ranger output for each sample
- stage-specific `raw_with_metadata`, `qc_metrics`, `rough_filtered` and `scrublet`
  H5AD files
- per-sample final QC H5AD files
- curated final H5AD objects used in the multi-study merge

## Validation

Supply one local filtered 10x HDF5 matrix per sample. In
`analysis/paper_matrix/metadata/Kumar_2023_correlation_manifest.tsv`, put
`sample_id` first, followed by `own_h5ad` and `paper_h5`. Use absolute paths for both files. Pearson correlations compare raw counts for matched cells. The selected
`GSE235326` matrices are validation inputs and are separate from the final objects
supplied to integration.

## Code

- [Cell Ranger preparation](../../scripts/datasets/Kumar_2023/01_cellranger/)
- [Shared preprocessing and QC](../../scripts/workflows/preprocessing/) with automatic doublet-rate estimation
- [Comparison with published matrices](../../scripts/datasets/Kumar_2023/paper_validation/)
