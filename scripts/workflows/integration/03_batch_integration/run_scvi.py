#!/usr/bin/env python3
import argparse
import os

import pandas as pd
import scanpy as sc
import scvi
import torch
from scvi.train import SaveCheckpoint

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def prepare_anndata(adata, hvg_path, batchID="Dataset"):
    """Subset adata to HVGs from *hvg_path* and call setup_anndata."""
    hvg_df = pd.read_csv(hvg_path)
    gene_column = next(
        (
            column
            for column in ("gene_ids", "gene_id", "gene_id_index", "gene_id_from_index", "index")
            if column in hvg_df.columns
        ),
        hvg_df.columns[0],
    )
    print(f"Reading HVGs from column: {gene_column}")
    hvg_list = hvg_df[gene_column].dropna().astype(str).unique().tolist()
    hvg_list = [g for g in hvg_list if g in adata.var_names]
    print(f"Number of HVGs found in adata: {len(hvg_list)}")
    train_adata = adata[:, hvg_list].copy()
    scvi.model.SCVI.setup_anndata(train_adata, layer=None, batch_key=batchID)
    return train_adata


def find_latest_checkpoint(ckpt_dir):
    """Return the most recent resumable scVI model save under ckpt_dir, or None.

    SaveCheckpoint persists scVI model directories (each containing a model.pt),
    not Lightning .ckpt files, so resume is a weight warm-start rather than an
    exact optimizer/epoch restore. Picking the most recently modified save lets a
    re-queued job (e.g. after the 12h GPU wall-time kill) continue from the last
    saved weights instead of training from scratch.
    """
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return None
    candidates = [
        root for root, _dirs, files in os.walk(ckpt_dir) if "model.pt" in files
    ]
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def run_scVI(
    adata,
    hvg_path,
    batchID="Dataset",
    n_dims=20,
    max_epochs=400,
    early_stopping_patience=45,
    limit_train_batches=20,
    ckpt_dir=None,
):
    train_adata = prepare_anndata(adata, hvg_path, batchID)

    arches_params = {
        "use_layer_norm": "both",
        "use_batch_norm": "none",
        "encode_covariates": True,
        "dropout_rate": 0.2,
        "n_layers": 2,
    }

    resume_from = find_latest_checkpoint(ckpt_dir)
    if resume_from is not None:
        print(f"Resuming from checkpoint: {resume_from}")
        vae = scvi.model.SCVI.load(resume_from, adata=train_adata)
    else:
        print("No checkpoint found; training from scratch.")
        vae = scvi.model.SCVI(
            train_adata, n_latent=n_dims, gene_likelihood="nb", **arches_params
        )

    vae.train(
        early_stopping=True,
        train_size=0.9,
        early_stopping_patience=early_stopping_patience,
        max_epochs=max_epochs,
        batch_size=1024,
        limit_train_batches=limit_train_batches,
        callbacks=[
            SaveCheckpoint(
                dirpath=ckpt_dir,
                monitor="elbo_validation",
                load_best_on_end=True,
                check_nan_gradients=True,
            )
        ],
    )

    adata.obsm["X_scVI"] = vae.get_latent_representation(train_adata)

    return {"adata": adata, "vae": vae}


def int_or_float(value):
    """Parse --limit-train-batches as an int (batch count) or float (fraction).

    Lightning treats the two differently: an int caps the number of batches per
    epoch, a float in [0.0, 1.0] uses that fraction of the train dataloader.
    """
    try:
        return int(value)
    except ValueError:
        return float(value)


def env_default(name, fallback, cast=str):
    """argparse default from env var `name` (cast to its type), else `fallback`.

    argparse only applies a parser's `type=` to values given on the command line,
    not to defaults, so env-var defaults must be cast here.
    """
    raw = os.environ.get(name)
    return cast(raw) if raw is not None else fallback


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run scVI batch integration on an AnnData object."
    )
    parser.add_argument(
        "-i",
        "--input",
        default=os.environ.get("SCVI_INPUT"),
        help=(
            "Path to the raw-count input .h5ad. Required via this flag or $SCVI_INPUT."
        ),
    )
    parser.add_argument(
        "--hvg",
        default=os.environ.get("SCVI_HVG"),
        help=(
            "Path to the HVG csv (column 'gene_ids'). Required via this flag or"
            " $SCVI_HVG."
        ),
    )
    parser.add_argument(
        "-o",
        "--outdir",
        default=os.environ.get("SCVI_OUTDIR"),
        help=(
            "Output directory, created if missing. Defaults to $SCVI_OUTDIR or"
            " <script dir>/out."
        ),
    )
    parser.add_argument(
        "-p",
        "--prefix",
        default=os.environ.get("SCVI_PREFIX"),
        help="Stem for output filenames. Required via this flag or $SCVI_PREFIX.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=env_default("SCVI_MAX_EPOCHS", 400, int),
        help=(
            "Maximum training epochs (lower for quick test runs). Env:"
            " $SCVI_MAX_EPOCHS."
        ),
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=env_default("SCVI_EARLY_STOPPING_PATIENCE", 45, int),
        help=(
            "Epochs without elbo_validation improvement before early stopping. "
            "Env: $SCVI_EARLY_STOPPING_PATIENCE."
        ),
    )
    parser.add_argument(
        "--limit-train-batches",
        type=int_or_float,
        default=env_default("SCVI_LIMIT_TRAIN_BATCHES", 20, int_or_float),
        help=(
            "Batches per epoch: int = batch count, float in [0,1] = fraction of the "
            "train set. Default 20 (cheap epochs). Pass 1.0 for full passes (see "
            "docs/training_knobs.md), lowering --max-epochs accordingly. "
            "Env: $SCVI_LIMIT_TRAIN_BATCHES."
        ),
    )
    parser.add_argument(
        "--ckpt-dir",
        default=env_default("SCVI_CKPT_DIR", None),
        help=(
            "Directory for training checkpoints, used to resume a re-queued job. "
            "Defaults to <outdir>/checkpoints_<prefix>. Env: $SCVI_CKPT_DIR."
        ),
    )
    args = parser.parse_args()

    # Required inputs: error if provided by neither a CLI flag nor an env var.
    if not args.input:
        parser.error("input .h5ad is required (pass -i/--input or set $SCVI_INPUT)")
    if not args.hvg:
        parser.error("HVG csv is required (pass --hvg or set $SCVI_HVG)")
    if not args.prefix:
        parser.error("output prefix is required (pass -p/--prefix or set $SCVI_PREFIX)")

    return args


def main():
    # H100 Tensor Cores: trade a little float32 precision for throughput.
    torch.set_float32_matmul_precision("high")

    args = parse_args()

    # outdir falls back to <script dir>/out when set by neither flag nor env var.
    outdir = args.outdir or os.path.join(SCRIPT_DIR, "out")

    # Parallelize data loading; leave one core for the main process. Falls back to
    # scvi's default (0) outside SLURM.
    scvi.settings.dl_num_workers = max(
        0, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")) - 1
    )

    os.makedirs(outdir, exist_ok=True)

    ckpt_dir = args.ckpt_dir or os.path.join(outdir, f"checkpoints_{args.prefix}")
    os.makedirs(ckpt_dir, exist_ok=True)

    adata = sc.read_h5ad(args.input)

    model_dir = os.path.join(outdir, f"vae_{args.prefix}")
    output_h5ad = os.path.join(outdir, f"{args.prefix}_scVI.h5ad")

    if os.path.isfile(output_h5ad):
        print(f"Output {output_h5ad} already exists. Nothing to do.")
        return

    if os.path.isdir(model_dir):
        print(f"Training already completed. Recovering outputs from {model_dir}")
        train_adata = prepare_anndata(adata, args.hvg)
        vae = scvi.model.SCVI.load(model_dir, adata=train_adata)
        adata.obsm["X_scVI"] = vae.get_latent_representation(train_adata)
        adata.copy().write_h5ad(output_h5ad)
        return

    # No saved model — run training from scratch or resume from checkpoint.
    out_scVI = run_scVI(
        adata,
        hvg_path=args.hvg,
        batchID="Dataset",
        max_epochs=args.max_epochs,
        early_stopping_patience=args.early_stopping_patience,
        limit_train_batches=args.limit_train_batches,
        ckpt_dir=ckpt_dir,
    )
    # export model
    pd.DataFrame.from_dict(
        {k: v[k] for k, v in out_scVI["vae"].history.items()}
    ).to_csv(f"{outdir}/vae_history_{args.prefix}.csv")
    out_scVI["vae"].save(f"{outdir}/vae_{args.prefix}", overwrite=True)

    adata.copy().write_h5ad(f"{outdir}/{args.prefix}_scVI.h5ad")


if __name__ == "__main__":
    main()
