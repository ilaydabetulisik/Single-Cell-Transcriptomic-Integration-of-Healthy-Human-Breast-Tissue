# Single-Cell Transcriptomic Integration of Healthy Human Breast Tissue

**Master’s minor project · [Ilayda Betul Isik](https://github.com/ilaydabetulisik)**

I brought together four human breast tissue studies to examine how cell composition varies with parity and menopausal status. I compared Harmony and scVI to see how consistently the two methods grouped cells across studies. I then reviewed cluster markers alongside Human Breast Cell Atlas reference tables to assign broad cell types.

The [study notes](docs/datasets/README.md) describe how I prepared each dataset. The [shared QC workflow](scripts/workflows/preprocessing/) and [integration guide](scripts/workflows/integration/) cover the steps that follow.

## Workflow

1. Gene-count quantification with Cell Ranger
2. Sample metadata integration
3. Cell- and gene-level quality control
4. Scrublet doublet detection and MAD-based filtering
5. Construction of final quality-controlled AnnData objects
6. Gene-identifier harmonization and multi-study merging
7. CP10K/log1p normalization, HVG selection and PCA
8. Batch integration with Harmony and scVI
9. Method-specific UMAP and Leiden clustering
10. Marker-gene ranking and cluster quality summaries
11. HBCA-assisted broad cell-type annotation
12. Integration comparison and biological covariate reporting

## Repository structure

```text
scripts/
├── workflows/
│   ├── preprocessing/
│   └── integration/
│       ├── 01_merged/
│       ├── 02_normalization/
│       ├── 03_batch_integration/
│       ├── 04_clustering/
│       ├── 05_annotation/
│       └── 06_reporting/
└── datasets/
    ├── Gray_2022/
    ├── Murrow_2022/
    ├── Kumar_2023/
    └── Reed_2024/
```

Shared workflow code is stored under `scripts/workflows`. Input preparation and
study-specific processing are stored under `scripts/datasets`.

For Kumar and Reed, I estimated the expected doublet rate from the number of cells retained after initial filtering. Gray and Murrow used 6%. Murrow Batch 3 also required donor assignment before QC.

## Execution

Use [scripts/submit.sh](scripts/submit.sh) for Cell Ranger, QC, integration, annotation and validation. Run `bash scripts/submit.sh --help` for the stage list. Add `--dry-run` before a stage name to preview the job. Start with local FASTQ files. Murrow Batch 3 requires a separate demultiplexing job before QC. Optional validation uses locally prepared reference matrices.

[COMMANDS.txt](COMMANDS.txt) lists the SLURM jobs, inputs and outputs in analysis order. Provide the HBCA reference tables locally and review the marker evidence for your own clusters at Leiden resolution 0.5. The workflow reads reviewed labels from a local CSV for each method.

The main Python environment used on the HPC is:

```text
/path/to/workspace/scrna_env/bin/python3
```

scVI may use a separate environment containing `scvi-tools` and its dependencies.

## Main outputs

- final quality-controlled per-sample H5AD objects
- merged raw-count and normalized H5AD objects
- Harmony- and scVI-integrated representations
- UMAP embeddings and Leiden cluster assignments
- ranked marker-gene, QC and composition tables
- reviewed broad cell-type annotations
- annotated Harmony and scVI H5AD objects
- cluster agreement and donor-level cell-type fractions by parity and menopausal status

Large data products are stored on the HPC and are not tracked in Git.

## Reproducibility

Source H5AD files are not overwritten during annotation. Final objects are written
as new files and can be verified using SHA-256 checksums. Random seeds and analysis
parameters are specified by the workflow scripts and recorded with generated
outputs where applicable.
