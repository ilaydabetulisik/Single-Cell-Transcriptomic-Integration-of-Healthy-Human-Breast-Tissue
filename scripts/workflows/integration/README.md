# Integration workflow

This module contains the post-QC workflow from multi-study merging through
broad cell-type annotation and reporting.

## Stages

### 01. Merge

Final quality-controlled H5AD objects are harmonized by gene identifier and merged
into study-level and combined raw-count objects. Keep each study under its own directory (for example, `Kumar_2023/`) in the project root. When both QC stages are present for a sample, the merger selects the gene-filtered file first, followed by the legacy `mincells1` output and then the cell-filtered file. Check the input manifest before normalization.

### 02. Normalization

The combined object is normalized with CP10K/log1p, highly variable genes are
selected, and PCA is calculated. The [normalization comparison](02_normalization/02_compare_normalization_methods.py) uses CP10K, CPM and Pearson residuals to assess sensitivity to this choice.

### 03. Batch integration

Harmony and scVI are run on the same cell collection. Each method produces an
integrated representation and H5AD output for downstream analysis.

### 04. Clustering

Neighbors, UMAP and Leiden clusters are calculated independently from the Harmony
and scVI representations. Marker genes, cluster sizes, QC summaries and sample
composition tables are generated for each method.

Leiden resolution 0.5 is used for broad annotation. Additional resolutions are
retained for assessment of cluster stability and biological interpretability.

### 05. Annotation

Cluster markers are compared with user-supplied HBCA marker references. Review tables
combine marker evidence, cluster QC and sample composition. Reviewed broad labels
are applied to new H5AD objects without modifying the clustered source objects.

### 06. Reporting

Compare Harmony and scVI clusters using shared cell barcodes. The [donor summary](06_reporting/donor_cell_fractions.py) calculates cell-type fractions within each donor, grouped by study and labeled by parity or menopausal status.

## Execution

The ordered commands, inputs and outputs are documented in the repository-level
[`COMMANDS.txt`](../../../COMMANDS.txt). The [shared launcher](../../submit.sh) submits each stage independently. Run `merge-studies` before `merge-all`, then `normalize`. Harmony and scVI use separate resource settings. Only scVI requests a GPU. Cluster each representation, review the labels, then apply the annotations to each object.
