# Dataset processing

This project combines four human breast single-cell RNA-seq studies. Each study is
processed independently through quality control before final objects are harmonized
and merged.

| Dataset | Processing unit | Core input | Additional dataset-specific step | Integration input |
|---|---|---|---|---|
| [Gray_2022](Gray_2022.md) | sample | FASTQs, sample sheet, reference and metadata | none | final QC, gene-filtered H5AD files |
| [Murrow_2022](Murrow_2022.md) | sample | FASTQs, sample sheet, reference and metadata | paper-barcode demultiplexing for multiplexed Batch 3 | final QC, gene-filtered H5AD files |
| [Kumar_2023](Kumar_2023.md) | sample | FASTQs, sample sheet, reference and metadata | none | final QC, gene-filtered H5AD files |
| [Reed_2024](Reed_2024.md) | sample | FASTQs, sample sheet, reference and metadata | none | final QC, gene-filtered H5AD files |

## Common processing

After input preparation, all datasets follow the same core procedure:

1. Read the Cell Ranger filtered feature-barcode matrix.
2. Add study, sample, donor and technical metadata.
3. Calculate library size, detected-gene and mitochondrial metrics.
4. Apply initial count and mitochondrial filters.
5. Detect doublets with Scrublet and Leiden over-clustering.
6. Apply the recorded MAD-based QC filters.
7. Remove genes absent from all retained cells.
8. Write final per-sample H5AD objects with QC metrics.

Only the final quality-controlled objects enter the multi-study merge. Published
matrices used for concordance analyses are validation inputs and do not replace the
reprocessed count matrices.
