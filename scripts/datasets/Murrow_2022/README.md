# Murrow_2022 scripts

This directory contains the cleaned active workflow.

Canonical dataset root:

`/path/to/workspace/breast-scrna-seq/Murrow_2022`

External Python runtime:

`/path/to/workspace/scrna_env/bin/python3`

Stages:

1. `01_demultiplexing`: attach published Batch 3 barcode counts, infer BAR-to-donor
   labels, retain the eight target donors, and reconstruct the historical QC input.
2. `02_preprocessing_qc`: per-unit QC, Scrublet, MAD filtering, and removal of
   unexpressed genes.
3. `paper_validation`: compare matched cells with the published matrix and summarize Batch 3 correlations by donor.

The active workflow preserves the historical demultiplexing rule. It does not filter
finite low `top_barcode_fraction` values. It removes non-target donors and cells whose
fraction cannot be calculated, then records the removal counts.

The historical `cellranger/paper_barcode` workspace is relocated intact to
`analysis/demultiplexing`. Paper-validation inputs live under
`analysis/inputs/04_paper_validation`. The `cellranger` directory is reserved for
Cell Ranger outputs and samplesheets.
