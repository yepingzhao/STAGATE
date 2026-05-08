"""Command-line runner for STAGATE mixed-data training and optional MAE evaluation."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import scanpy as sc
import scipy.sparse as sp


def parse_bool_value(value: str, name: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"{name} must be true or false, got {value!r}")


def parse_hidden_dims(value: str) -> list[int]:
    dims = [item.strip() for item in str(value).split(",") if item.strip()]
    if not dims:
        raise ValueError("hidden_dims must contain at least one integer")
    return [int(item) for item in dims]


def env_default(name: str, default: str) -> str:
    return os.environ.get(name, default)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train STAGATE on a mixed h5ad file, write the STAGATE output h5ad, "
            "and optionally compute supervised _mae diagnostics against a clean h5ad."
        )
    )
    parser.add_argument(
        "--input-h5ad",
        default=env_default("INPUT_H5AD", "data/mixed/mixed_maped.h5ad"),
        help="Input mixed h5ad. Default: env INPUT_H5AD or data/mixed/mixed_maped.h5ad.",
    )
    parser.add_argument(
        "--output-h5ad",
        default=env_default("OUTPUT_H5AD", "data/mixed/mixed_maped_stagate.h5ad"),
        help="Output h5ad path. Default: env OUTPUT_H5AD or data/mixed/mixed_maped_stagate.h5ad.",
    )
    parser.add_argument(
        "--clean-h5ad",
        default=env_default("CLEAN_H5AD", ""),
        help=(
            "Optional clean h5ad for supervised STAGATE _mae diagnostics. "
            "When omitted, clean targets are read from input h5ad layers[source]."
        ),
    )
    parser.add_argument(
        "--clean-layer",
        default=env_default("CLEAN_LAYER", "source"),
        help="AnnData layer containing clean target expression. Default: source.",
    )
    parser.add_argument(
        "--mae-output-dir",
        default=env_default("MAE_OUTPUT_DIR", ""),
        help="Optional output directory for MAE CSV/PNG artifacts.",
    )
    parser.add_argument(
        "--graph-model",
        default=env_default("GRAPH_MODEL", "KNN"),
        choices=("Radius", "KNN"),
        help="Spatial graph construction model.",
    )
    parser.add_argument(
        "--rad-cutoff",
        type=float,
        default=float(env_default("RAD_CUTOFF", "50")),
        help="Radius cutoff when --graph-model Radius.",
    )
    parser.add_argument(
        "--k-cutoff",
        type=int,
        default=int(env_default("K_CUTOFF", "6")),
        help="KNN neighbor count when --graph-model KNN.",
    )
    parser.add_argument(
        "--n-top-genes",
        type=int,
        default=int(env_default("N_TOP_GENES", "3000")),
        help="Number of HVGs to select when no highly_variable mask exists. Use <=0 for all genes.",
    )
    parser.add_argument(
        "--hvg-flavor",
        default=env_default("HVG_FLAVOR", "cell_ranger"),
        help="scanpy highly_variable_genes flavor.",
    )
    parser.add_argument(
        "--n-epochs",
        type=int,
        default=int(env_default("N_EPOCHS", "500")),
        help="STAGATE training epochs.",
    )
    parser.add_argument(
        "--hidden-dims",
        default=env_default("HIDDEN_DIMS", "512,30"),
        help="Comma-separated STAGATE hidden dimensions, e.g. 512,30.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=float(env_default("ALPHA", "0")),
        help="Cell type-aware spatial neighbor network weight.",
    )
    parser.add_argument(
        "--pre-labels",
        default=env_default("PRE_LABELS", ""),
        help="Optional obs column for pre-clustering labels when alpha > 0.",
    )
    parser.add_argument(
        "--pre-resolution",
        type=float,
        default=float(env_default("PRE_RESOLUTION", "0.2")),
        help="Louvain pre-clustering resolution when alpha > 0 and pre-labels are absent.",
    )
    parser.add_argument(
        "--key-added",
        default=env_default("KEY_ADDED", "STAGATE"),
        help="adata.obsm key for STAGATE embedding.",
    )
    parser.add_argument(
        "--save-attention",
        default=env_default("SAVE_ATTENTION", "false"),
        help="Whether to save STAGATE attention weights.",
    )
    parser.add_argument(
        "--save-loss",
        default=env_default("SAVE_LOSS", "true"),
        help="Whether to save STAGATE loss history.",
    )
    parser.add_argument(
        "--save-reconstruction",
        default=env_default("SAVE_RECONSTRUCTION", "false"),
        help="Whether to save reconstructed expression. Forced on when --clean-h5ad is set.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=int(env_default("RANDOM_SEED", "2020")),
        help="Random seed for MAE UMAP evaluation.",
    )
    return parser


def run(args: argparse.Namespace) -> None:
    import STAGATE

    input_h5ad = Path(args.input_h5ad)
    output_h5ad = Path(args.output_h5ad)
    clean_h5ad = str(args.clean_h5ad).strip()
    mae_output_dir = str(args.mae_output_dir).strip() or None
    hidden_dims = parse_hidden_dims(args.hidden_dims)
    pre_labels = str(args.pre_labels).strip() or None
    save_attention = parse_bool_value(args.save_attention, "save_attention")
    save_loss = parse_bool_value(args.save_loss, "save_loss")
    save_reconstruction = (
        parse_bool_value(args.save_reconstruction, "save_reconstruction")
        or bool(clean_h5ad)
        or bool(str(args.clean_layer).strip())
    )

    if not input_h5ad.exists():
        raise FileNotFoundError(f"Input h5ad not found: {input_h5ad}")
    if clean_h5ad and not Path(clean_h5ad).exists():
        raise FileNotFoundError(f"Clean h5ad not found: {clean_h5ad}")

    print(f"Reading {input_h5ad}")
    adata = sc.read_h5ad(input_h5ad)
    print(f"Loaded AnnData with shape {adata.shape}")

    if "spatial" not in adata.obsm:
        raise KeyError("Input AnnData must contain adata.obsm['spatial']")
    if adata.obsm["spatial"].shape[0] != adata.n_obs:
        raise ValueError("adata.obsm['spatial'] row count must match adata.n_obs")

    if not sp.issparse(adata.X):
        print("Converting adata.X to csr_matrix for STAGATE TensorFlow implementation")
        adata.X = sp.csr_matrix(adata.X)

    if args.n_top_genes > 0 and "highly_variable" not in adata.var.columns:
        print(
            f"Selecting {args.n_top_genes} highly variable genes "
            f"with flavor={args.hvg_flavor}"
        )
        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=int(args.n_top_genes),
            flavor=args.hvg_flavor,
        )
    elif "highly_variable" in adata.var.columns:
        print(
            "Using existing highly_variable mask with "
            f"{int(np.sum(adata.var['highly_variable']))} genes"
        )
    else:
        print("N_TOP_GENES<=0; STAGATE will use all genes")

    print(f"Building spatial graph with model={args.graph_model}")
    if args.graph_model == "Radius":
        STAGATE.Cal_Spatial_Net(
            adata,
            rad_cutoff=float(args.rad_cutoff),
            model="Radius",
        )
    else:
        STAGATE.Cal_Spatial_Net(
            adata,
            k_cutoff=int(args.k_cutoff),
            model="KNN",
        )

    if args.alpha > 0 and pre_labels is not None and pre_labels not in adata.obs.columns:
        raise KeyError(f"PRE_LABELS={pre_labels!r} is not a column in adata.obs")

    print(f"Training STAGATE for {args.n_epochs} epochs with hidden_dims={hidden_dims}")
    adata = STAGATE.train_STAGATE(
        adata,
        hidden_dims=hidden_dims,
        alpha=float(args.alpha),
        n_epochs=int(args.n_epochs),
        key_added=args.key_added,
        pre_labels=pre_labels,
        pre_resolution=float(args.pre_resolution),
        save_attention=save_attention,
        save_loss=save_loss,
        save_reconstrction=save_reconstruction,
    )

    output_h5ad.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_h5ad)
    print(f"Wrote {output_h5ad}")
    print(
        f"Embedding stored in adata.obsm[{args.key_added!r}] "
        f"with shape {adata.obsm[args.key_added].shape}"
    )

    clean_layer = str(args.clean_layer).strip() or None
    should_run_mae = bool(clean_h5ad) or (
        clean_layer is not None and clean_layer in adata.layers
    )
    if clean_layer is not None and not should_run_mae:
        print(
            f"Skipping STAGATE MAE diagnostics because layer {clean_layer!r} "
            "was not found and CLEAN_H5AD is empty."
        )

    if should_run_mae:
        clean_source = clean_h5ad or f"{input_h5ad} layers[{clean_layer!r}]"
        print(f"Computing STAGATE MAE diagnostics against {clean_source}")
        diagnostics, summary = STAGATE.evaluate_stagate_mae(
            input_h5ad=str(input_h5ad),
            output_h5ad=str(output_h5ad),
            clean_h5ad=clean_h5ad or None,
            output_dir=mae_output_dir,
            embedding_key=args.key_added,
            clean_layer=clean_layer,
            random_seed=int(args.random_seed),
        )
        print(f"MAE diagnostics rows: {diagnostics.shape[0]}")
        print(summary.to_string(index=False))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
