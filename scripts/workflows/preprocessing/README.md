# Dataset-independent preprocessing workflow

This workflow reproduces the shared processing performed across the four studies from FASTQ input through final QC and removal of unexpressed genes.

Dataset-specific input preparation remains outside the shared workflow. Its outputs are represented in the shared sample sheets.

## Inputs

Cell Ranger sample sheet:

- `sample_id`: Cell Ranger output identifier.
- `fastq_dir`: directory containing the sample FASTQs.
- `fastq_sample`: value passed to Cell Ranger `--sample`. Multiple prefixes may be comma-separated.

QC sample sheet:

- one row per `sample_id`;
- `sample_id` must equal the Cell Ranger output directory;
- every other column is copied to `adata.obs`.

## Processing

1. Cell Ranger `count` is run against the specified transcriptome with BAM generation disabled.
2. The Cell Ranger filtered feature-barcode matrix is loaded and sample metadata are attached.
3. Mitochondrial genes, total UMI counts, detected genes, top-20-gene fraction, and mitochondrial percentage are calculated.
4. Cells with fewer than 500 total counts or more than 15% mitochondrial counts are removed.
5. Scrublet scores are calculated. Leiden over-clustering is used to assign cluster-median Scrublet scores, followed by BH correction at 0.10.
6. Lower three-MAD filters are applied to log1p total counts and detected genes. An upper three-MAD filter is applied to mitochondrial percentage. Predicted doublets are removed.
7. Genes expressed in zero retained cells are removed with `min_cells=1`.
8. A dataset-level table records the cell and gene counts at each saved stage.

## Running QC

Use a comma-separated QC sheet with `sample_id` first. For Reed, use the Cell Ranger output identifier (`cellranger_id`) as `sample_id`. Start at the repository root. The example submits two samples. The launcher reads the array size from the sheet.

```bash
export SCRNA_PROJECT_ROOT=/path/to/project
export SCRNA_PYTHON=/path/to/environment/bin/python3
bash scripts/submit.sh qc Kumar_2023 qc.csv /path/to/cellranger /path/to/project/Kumar_2023/analysis/qc
```

The launcher sets `--doublet-rate auto` for `Kumar_2023` and `Reed_2024` (0.8% per 1,000 cells after initial filtering, capped at 10%). Gray and Murrow use 6%. Set `SCRNA_DOUBLET_RATE` to override the launcher. Direct Python calls default to 6%. Use the [Murrow workflow](../../datasets/Murrow_2022/) for multiplexed Batch 3.

## Outputs

- `intermediate_h5ad/*.raw_with_metadata.h5ad`
- `intermediate_h5ad/*.qc_metrics.h5ad`
- `intermediate_h5ad/*.rough_filtered.h5ad`
- `intermediate_h5ad/*.scrublet.h5ad`
- `final_qc_h5ad/*.final_qc_filtered.h5ad`
- `final_genefiltered_h5ad/*.final_qc_genefiltered.h5ad`
