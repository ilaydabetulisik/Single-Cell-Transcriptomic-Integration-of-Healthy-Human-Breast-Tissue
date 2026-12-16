import scanpy as sc
import os
from pathlib import Path

base = Path(os.environ["SCRNA_PROJECT_ROOT"]) / "Murrow_2022/analysis/demultiplexing/rds_rematch"

infile = base / "output/Murrow_batch3_GSM_MATCHED_ONLY_BAR_RM_ASSIGNED.h5ad"
outfile = base / "output/Murrow_batch3_GSM_SELECTED_RM_DONORS.h5ad"
obs_out = base / "output/Murrow_batch3_GSM_SELECTED_RM_DONORS_obs.csv"

donor_file = base / "batch3_donors.txt"
keep_donors = [line.strip() for line in donor_file.read_text().splitlines() if line.strip()]
if not keep_donors:
    raise ValueError(f"No donor IDs in {donor_file}")

adata = sc.read_h5ad(infile)

if outfile.exists():
    raise FileExistsError(f"Refusing to overwrite existing output: {outfile}")

print("Input shape:", adata.shape)

print("\nDonor counts before filtering:")
print(adata.obs["inferred_sample"].value_counts().sort_index())

adata_filtered = adata[adata.obs["inferred_sample"].isin(keep_donors)].copy()

print("\nKept donors:")
print(keep_donors)

print("\nOutput shape:", adata_filtered.shape)

print("\nDonor counts after filtering:")
print(adata_filtered.obs["inferred_sample"].value_counts().sort_index())

dropped_donors = sorted(set(adata.obs["inferred_sample"].dropna()) - set(keep_donors))
print("\nDropped donors:")
print(dropped_donors)

adata_filtered.write_h5ad(outfile)
adata_filtered.obs.to_csv(obs_out)

print("\nSaved files:")
print(outfile)
print(obs_out)
