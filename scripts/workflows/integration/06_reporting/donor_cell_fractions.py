#!/usr/bin/env python3
import argparse
from pathlib import Path

import anndata as ad
import pandas as pd
def clean_category(series):
    x = series.astype(str).str.strip()
    return x.replace({"nan": "NA", "NaN": "NA", "None": "NA", "": "NA"})


def normalize_parity(series):
    def one(value):
        raw = str(value).strip()
        key = raw.lower().replace("-", "_").replace(" ", "_")
        if key in {"y", "yes", "true", "1", "parous", "parity_y", "p"}:
            return "Parous"
        if key in {"n", "no", "false", "0", "nulliparous", "nullipara", "parity_n", "np"}:
            return "Nulliparous"
        if key in {"", "na", "nan", "none", "unknown"}:
            return "NA"
        return raw
    return clean_category(series).map(one)


def normalize_menopause(series):
    def one(value):
        raw = str(value).strip()
        key = raw.lower().replace("-", "_").replace(" ", "_")
        if key in {"pre", "premenopausal", "pre_menopausal"}:
            return "pre"
        if key in {"post", "postmenopausal", "post_menopausal"}:
            return "post"
        if key in {"", "na", "nan", "none", "unknown"}:
            return "NA"
        return raw
    return clean_category(series).map(one)


def load_data(path, method):
    obj = ad.read_h5ad(path, backed="r")
    required = {"broad_cell_type", "Dataset", "Donor", "Parity_Y_N", "Menopause"}
    missing = required - set(obj.obs.columns)
    if missing:
        raise RuntimeError(f"{method}: missing {sorted(missing)}")
    return pd.DataFrame({
        "broad_cell_type": clean_category(obj.obs["broad_cell_type"]).to_numpy(),
        "Dataset": clean_category(obj.obs["Dataset"]).to_numpy(),
        "Donor": clean_category(obj.obs["Donor"]).to_numpy(),
        "Parity_Y_N": normalize_parity(obj.obs["Parity_Y_N"]).to_numpy(),
        "Menopause": normalize_menopause(obj.obs["Menopause"]).to_numpy(),
        "method": method,
    })


def donor_level_table(df, covariate, method):
    # Calculate cell-type fractions within each donor.
    known = df.loc[(df.Donor != "NA") & (~df[covariate].isin(["NA", "Unknown"]))].copy()
    # Donor identifiers can repeat across studies.
    known["bio_donor"] = known["Dataset"].astype(str) + "::" + known["Donor"].astype(str)
    donor_meta = (
        known.groupby("bio_donor")[covariate]
        .agg(lambda x: x.mode().iat[0] if not x.mode().empty else "NA")
    )
    donor_counts = pd.crosstab(known["bio_donor"], known["broad_cell_type"])
    donor_frac = donor_counts.div(donor_counts.sum(axis=1), axis=0)
    long = donor_frac.reset_index().melt(id_vars="bio_donor", var_name="broad_cell_type",
                                         value_name="cell_fraction")
    long[covariate] = long.bio_donor.map(donor_meta)
    long["method"] = method
    return long


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--harmony", required=True)
    p.add_argument("--scvi", required=True)
    p.add_argument("--outdir", required=True)
    args = p.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    harmony = load_data(args.harmony, "Harmony")
    scvi = load_data(args.scvi, "scVI")
    for method, df in [("Harmony", harmony), ("scVI", scvi)]:
        for covariate in ["Parity_Y_N", "Menopause"]:
            table = donor_level_table(df, covariate, method)
            table.to_csv(outdir / f"{method}_{covariate}_donor_cell_fractions.csv", index=False)


if __name__ == "__main__":
    main()
