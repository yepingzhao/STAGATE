"""MAE diagnostics for STAGATE denoise-style evaluations."""

from __future__ import annotations

import argparse
import matplotlib

matplotlib.use("Agg")

from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from anndata import AnnData


RECONSTRUCTION_KEY = "STAGATE_ReX"
RECONSTRUCTION_VAR_NAMES_KEY = "STAGATE_ReX_var_names"
DEFAULT_CLEAN_LAYER = "source"
SUMMARY_KEY = "STAGATE_mae_summary"
PARAMS_KEY = "STAGATE_mae_params"
MAPPED_SOURCE_DATASET_KEY = "mapped_source_dataset"
METRIC_COLUMNS = (
    "input_crosstalk_mae",
    "remaining_crosstalk_mae",
    "removed_crosstalk_mae",
    "denoise_improvement_rate",
    "denoise_is_improved",
)


def _as_dense_float32(matrix) -> np.ndarray:
    if sp.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def _index_equal(left: Sequence[str], right: Sequence[str]) -> bool:
    return np.array_equal(np.asarray(left, dtype=str), np.asarray(right, dtype=str))


def _require_same_index(name: str, left: Sequence[str], right: Sequence[str]) -> None:
    if not _index_equal(left, right):
        raise ValueError(f"{name} must match exactly.")


def get_stagate_reconstruction(
    adata: AnnData,
    key: str = RECONSTRUCTION_KEY,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return STAGATE reconstructed expression and its gene names."""

    if key in adata.layers:
        matrix = _as_dense_float32(adata.layers[key])
        var_names = np.asarray(adata.var_names, dtype=str)
        if matrix.shape != (adata.n_obs, adata.n_vars):
            raise ValueError(
                f"adata.layers[{key!r}] must have shape {(adata.n_obs, adata.n_vars)}, "
                f"got {matrix.shape}."
            )
        return matrix, var_names

    if key in adata.obsm:
        matrix = _as_dense_float32(adata.obsm[key])
        if RECONSTRUCTION_VAR_NAMES_KEY not in adata.uns:
            raise KeyError(
                f"adata.obsm[{key!r}] requires adata.uns[{RECONSTRUCTION_VAR_NAMES_KEY!r}]."
            )
        var_names = np.asarray(adata.uns[RECONSTRUCTION_VAR_NAMES_KEY], dtype=str)
        if matrix.ndim != 2 or matrix.shape[0] != adata.n_obs:
            raise ValueError(
                f"adata.obsm[{key!r}] must have shape (n_obs, n_genes), got {matrix.shape}."
            )
        if matrix.shape[1] != var_names.shape[0]:
            raise ValueError(
                f"adata.obsm[{key!r}] gene dimension does not match "
                f"adata.uns[{RECONSTRUCTION_VAR_NAMES_KEY!r}]."
            )
        return matrix, var_names

    raise KeyError(
        f"Could not find STAGATE reconstruction in adata.layers[{key!r}] "
        f"or adata.obsm[{key!r}]. Run with SAVE_RECONSTRUCTION=true or CLEAN_H5AD set."
    )


def compute_supervised_mae_metrics(
    mixed_expr: np.ndarray,
    pred_expr: np.ndarray,
    clean_expr: np.ndarray,
    eps: float = 1e-8,
) -> Dict[str, np.ndarray]:
    """Compute per-cell STAGATE denoise MAE diagnostics."""

    mixed_expr = np.asarray(mixed_expr, dtype=np.float32)
    pred_expr = np.asarray(pred_expr, dtype=np.float32)
    clean_expr = np.asarray(clean_expr, dtype=np.float32)
    if mixed_expr.shape != pred_expr.shape or mixed_expr.shape != clean_expr.shape:
        raise ValueError(
            "mixed_expr, pred_expr, and clean_expr must have the same shape; "
            f"got mixed={mixed_expr.shape}, pred={pred_expr.shape}, clean={clean_expr.shape}."
        )
    if mixed_expr.ndim != 2:
        raise ValueError("mixed_expr, pred_expr, and clean_expr must be 2D.")

    input_crosstalk_mae = np.mean(
        np.abs(mixed_expr - clean_expr),
        axis=1,
        dtype=np.float32,
    ).astype(np.float32)
    remaining_crosstalk_mae = np.mean(
        np.abs(pred_expr - clean_expr),
        axis=1,
        dtype=np.float32,
    ).astype(np.float32)
    removed_crosstalk_mae = (
        input_crosstalk_mae - remaining_crosstalk_mae
    ).astype(np.float32)
    denoise_improvement_rate = np.divide(
        removed_crosstalk_mae,
        input_crosstalk_mae,
        out=np.zeros_like(removed_crosstalk_mae, dtype=np.float32),
        where=input_crosstalk_mae > float(eps),
    ).astype(np.float32)
    return {
        "input_crosstalk_mae": input_crosstalk_mae,
        "remaining_crosstalk_mae": remaining_crosstalk_mae,
        "removed_crosstalk_mae": removed_crosstalk_mae,
        "denoise_improvement_rate": denoise_improvement_rate,
        "denoise_is_improved": denoise_improvement_rate > 0.0,
    }


def _resolve_model_gene_indices(
    var_names: Sequence[str],
    model_var_names: Sequence[str],
) -> np.ndarray:
    var_index = pd.Index(np.asarray(var_names, dtype=str))
    model_var_names = np.asarray(model_var_names, dtype=str)
    if model_var_names.size == 0:
        raise ValueError("STAGATE reconstruction gene names cannot be empty.")
    if pd.Index(model_var_names).has_duplicates:
        raise ValueError("STAGATE reconstruction gene names must be unique.")
    missing = [name for name in model_var_names.tolist() if name not in var_index]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            "STAGATE reconstruction genes must exist in mixed/clean var_names; "
            f"missing {len(missing)} gene(s): {preview}."
        )
    return var_index.get_indexer(model_var_names)


def get_clean_expression(
    adata: AnnData,
    clean_layer: Optional[str] = DEFAULT_CLEAN_LAYER,
) -> np.ndarray:
    """Return clean target expression from a layer or X."""

    if clean_layer:
        if clean_layer not in adata.layers:
            raise KeyError(
                f"Clean target layer {clean_layer!r} was not found in AnnData.layers."
            )
        return _as_dense_float32(adata.layers[clean_layer])
    return _as_dense_float32(adata.X)


def build_mae_diagnostics(
    mixed_adata: AnnData,
    stagate_adata: AnnData,
    clean_adata: AnnData,
    reconstruction_key: str = RECONSTRUCTION_KEY,
    clean_layer: Optional[str] = DEFAULT_CLEAN_LAYER,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Build per-cell diagnostics and summary tables."""

    _require_same_index("mixed and STAGATE obs_names", mixed_adata.obs_names, stagate_adata.obs_names)
    _require_same_index("mixed and clean obs_names", mixed_adata.obs_names, clean_adata.obs_names)
    _require_same_index("mixed and clean var_names", mixed_adata.var_names, clean_adata.var_names)

    pred_expr, model_var_names = get_stagate_reconstruction(
        stagate_adata,
        key=reconstruction_key,
    )
    gene_indices = _resolve_model_gene_indices(mixed_adata.var_names, model_var_names)
    mixed_expr = _as_dense_float32(mixed_adata.X[:, gene_indices])
    clean_matrix = get_clean_expression(clean_adata, clean_layer=clean_layer)
    clean_expr = _as_dense_float32(clean_matrix[:, gene_indices])
    if pred_expr.shape != mixed_expr.shape:
        raise ValueError(
            "STAGATE reconstruction shape must match mixed/clean model-gene matrix; "
            f"got pred={pred_expr.shape}, mixed={mixed_expr.shape}."
        )

    metrics = compute_supervised_mae_metrics(mixed_expr, pred_expr, clean_expr)
    diagnostics = pd.DataFrame(
        {
            "cell_id": np.asarray(mixed_adata.obs_names, dtype=str),
            "cell_index": np.arange(mixed_adata.n_obs, dtype=np.int64),
        }
    )
    for key, value in metrics.items():
        diagnostics[key] = value
    summary = summarize_mae_diagnostics(diagnostics)
    return diagnostics, summary, pred_expr, model_var_names


def summarize_mae_diagnostics(diagnostics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in METRIC_COLUMNS:
        values = diagnostics[metric]
        if pd.api.types.is_bool_dtype(values):
            numeric = values.astype(np.int64).to_numpy(dtype=np.float64)
        else:
            numeric = values.to_numpy(dtype=np.float64)
        rows.append(
            {
                "metric": metric,
                "mean": float(np.mean(numeric)),
                "std": float(np.std(numeric)),
                "median": float(np.median(numeric)),
            }
        )
    return pd.DataFrame(rows, columns=["metric", "mean", "std", "median"])


def _validate_spatial_coordinates(adata: AnnData) -> np.ndarray:
    if "spatial" not in adata.obsm:
        raise KeyError("adata.obsm['spatial'] is required for MAE visualization.")
    spatial = np.asarray(adata.obsm["spatial"], dtype=np.float32)
    if spatial.ndim != 2 or spatial.shape[0] != adata.n_obs or spatial.shape[1] < 2:
        raise ValueError("adata.obsm['spatial'] must have shape (n_obs, >=2).")
    return spatial[:, :2]


def _normalize_2d_embedding(rep: np.ndarray) -> np.ndarray:
    rep = np.asarray(rep, dtype=np.float32)
    if rep.ndim != 2:
        raise ValueError(f"Expected 2D representation, got shape={rep.shape}.")
    if rep.shape[1] == 1:
        return np.concatenate(
            [rep, np.zeros((rep.shape[0], 1), dtype=rep.dtype)],
            axis=1,
        ).astype(np.float32)
    return rep[:, :2].astype(np.float32)


def _compute_umap_from_rep(
    adata: AnnData,
    rep: np.ndarray,
    rep_key: str,
    umap_key: str,
    random_seed: int,
) -> np.ndarray:
    if umap_key in adata.obsm:
        cached = np.asarray(adata.obsm[umap_key], dtype=np.float32)
        if cached.shape == (adata.n_obs, 2):
            return cached
    rep = np.asarray(rep, dtype=np.float32)
    if rep.ndim != 2 or rep.shape[0] != adata.n_obs:
        raise ValueError(
            f"Representation for {umap_key} must be 2D with n_obs rows; got {rep.shape}."
        )
    if adata.n_obs <= 2 or rep.shape[1] <= 2:
        embedding = _normalize_2d_embedding(rep)
        adata.obsm[umap_key] = embedding
        return embedding

    adata.obsm[rep_key] = rep
    n_neighbors = min(15, adata.n_obs - 1)
    neighbors_key = f"{umap_key}_nn"
    sc.pp.neighbors(
        adata,
        n_neighbors=n_neighbors,
        use_rep=rep_key,
        key_added=neighbors_key,
    )
    sc.tl.umap(
        adata,
        neighbors_key=neighbors_key,
        random_state=int(random_seed),
    )
    embedding = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
    adata.obsm[umap_key] = embedding
    return embedding


def _compute_leiden_from_rep(
    adata: AnnData,
    rep: np.ndarray,
    rep_key: str,
    leiden_key: str,
    random_seed: int,
    resolution: float = 1.0,
) -> np.ndarray:
    rep = np.asarray(rep, dtype=np.float32)
    if rep.ndim != 2 or rep.shape[0] != adata.n_obs:
        raise ValueError(
            f"Representation for {leiden_key} must be 2D with n_obs rows; got {rep.shape}."
        )
    if adata.n_obs <= 2:
        return np.repeat("0", adata.n_obs).astype(str)

    adata.obsm[rep_key] = rep
    n_neighbors = min(15, adata.n_obs - 1)
    if n_neighbors < 2:
        return np.repeat("0", adata.n_obs).astype(str)

    neighbors_key = f"{leiden_key}_nn"
    sc.pp.neighbors(
        adata,
        n_neighbors=n_neighbors,
        use_rep=rep_key,
        key_added=neighbors_key,
    )
    try:
        sc.tl.leiden(
            adata,
            neighbors_key=neighbors_key,
            key_added=leiden_key,
            resolution=float(resolution),
            random_state=int(random_seed),
        )
    except Exception:
        return np.repeat("0", adata.n_obs).astype(str)
    return adata.obs[leiden_key].astype(str).to_numpy()


def _categorical_color_map(categories: Iterable[str]) -> Dict[str, tuple]:
    unique = list(dict.fromkeys([str(v) for v in categories]))
    colors = plt.cm.tab20(np.linspace(0, 1, max(len(unique), 1)))
    return {
        value: tuple(colors[idx % len(colors)])
        for idx, value in enumerate(unique)
    }


def _plot_overview(
    embeddings: Sequence[Tuple[str, np.ndarray]],
    row_specs: Sequence[Tuple[str, np.ndarray]],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(
        len(row_specs),
        len(embeddings),
        figsize=(4.8 * len(embeddings), 4.2 * len(row_specs)),
        dpi=120,
        squeeze=False,
    )
    for row_idx, (row_label, row_values) in enumerate(row_specs):
        row_values = np.asarray(row_values).astype(str)
        color_map = _categorical_color_map(row_values.tolist())
        unique_values = list(dict.fromkeys(row_values.tolist()))
        for col_idx, (col_label, coords) in enumerate(embeddings):
            ax = axes[row_idx, col_idx]
            for category in unique_values:
                mask = row_values == category
                ax.scatter(
                    coords[mask, 0],
                    coords[mask, 1],
                    s=2.0,
                    alpha=0.85,
                    color=color_map[category],
                    label=category,
                    linewidths=0,
                )
            ax.set_title(f"{col_label} | {row_label}", fontsize=10)
            ax.axis("off")
            if col_idx == 0:
                ax.legend(
                    loc="best",
                    fontsize=6,
                    frameon=False,
                    markerscale=2.5,
                    handletextpad=0.3,
                )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_mae_outputs(
    mixed_adata: AnnData,
    stagate_adata: AnnData,
    clean_adata: AnnData,
    output_dir: Path,
    embedding_key: str = "STAGATE",
    reconstruction_key: str = RECONSTRUCTION_KEY,
    clean_layer: Optional[str] = DEFAULT_CLEAN_LAYER,
    random_seed: int = 2020,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    diagnostics, _summary, pred_expr, model_var_names = build_mae_diagnostics(
        mixed_adata,
        stagate_adata,
        clean_adata,
        reconstruction_key=reconstruction_key,
        clean_layer=clean_layer,
    )

    spatial = _validate_spatial_coordinates(stagate_adata)
    gene_indices = _resolve_model_gene_indices(mixed_adata.var_names, model_var_names)
    raw_rep = _as_dense_float32(mixed_adata.X[:, gene_indices])
    denoise_rep = np.asarray(pred_expr, dtype=np.float32)

    if "X_umap" in mixed_adata.obsm:
        raw_umap_candidate = np.asarray(mixed_adata.obsm["X_umap"], dtype=np.float32)
        if raw_umap_candidate.shape == (mixed_adata.n_obs, 2):
            raw_umap = raw_umap_candidate
        else:
            raw_umap = _compute_umap_from_rep(
                mixed_adata,
                raw_rep,
                rep_key="X_raw_model_genes",
                umap_key="X_umap_raw",
                random_seed=random_seed,
            )
    else:
        raw_umap = _compute_umap_from_rep(
            mixed_adata,
            raw_rep,
            rep_key="X_raw_model_genes",
            umap_key="X_umap_raw",
            random_seed=random_seed,
        )
    denoise_umap = _compute_umap_from_rep(
        stagate_adata,
        denoise_rep,
        rep_key="X_stagate_reconstruction",
        umap_key="X_umap_denoise",
        random_seed=random_seed,
    )
    has_latent = embedding_key in stagate_adata.obsm
    latent_umap = None
    if has_latent:
        latent_rep = np.asarray(stagate_adata.obsm[embedding_key], dtype=np.float32)
        if latent_rep.ndim == 2 and latent_rep.shape[0] == stagate_adata.n_obs:
            latent_umap = _compute_umap_from_rep(
                stagate_adata,
                latent_rep,
                rep_key=embedding_key,
                umap_key=f"X_umap_{embedding_key}",
                random_seed=random_seed,
            )
        else:
            has_latent = False

    input_leiden = _compute_leiden_from_rep(
        mixed_adata,
        raw_rep,
        rep_key="X_raw_model_genes",
        leiden_key="input_leiden",
        random_seed=random_seed,
    )
    denoise_leiden = _compute_leiden_from_rep(
        stagate_adata,
        denoise_rep,
        rep_key="X_stagate_reconstruction",
        leiden_key="denoise_leiden",
        random_seed=random_seed,
    )
    latent_leiden = None
    if has_latent:
        latent_rep = np.asarray(stagate_adata.obsm[embedding_key], dtype=np.float32)
        latent_leiden = _compute_leiden_from_rep(
            stagate_adata,
            latent_rep,
            rep_key=embedding_key,
            leiden_key="latent_leiden",
            random_seed=random_seed,
        )

    detail = diagnostics.copy()
    detail["x_spatial"] = spatial[:, 0]
    detail["y_spatial"] = spatial[:, 1]
    detail["x_raw_umap"] = raw_umap[:, 0]
    detail["y_raw_umap"] = raw_umap[:, 1]
    if has_latent and latent_umap is not None:
        detail["x_latent_umap"] = latent_umap[:, 0]
        detail["y_latent_umap"] = latent_umap[:, 1]
    detail["x_denoise_umap"] = denoise_umap[:, 0]
    detail["y_denoise_umap"] = denoise_umap[:, 1]
    detail["input_leiden"] = input_leiden
    if has_latent and latent_leiden is not None:
        detail["latent_leiden"] = latent_leiden
    detail["denoise_leiden"] = denoise_leiden
    if MAPPED_SOURCE_DATASET_KEY in mixed_adata.obs.columns:
        detail[MAPPED_SOURCE_DATASET_KEY] = (
            mixed_adata.obs[MAPPED_SOURCE_DATASET_KEY].astype(str).to_numpy()
        )
    summary = summarize_mae_diagnostics(detail)

    output_dir.mkdir(parents=True, exist_ok=True)
    detail.to_csv(output_dir / "stagate_mae_detail.csv", index=False)
    summary.to_csv(output_dir / "stagate_mae_summary.csv", index=False)

    embeddings = [("spatial", spatial), ("raw_umap", raw_umap)]
    if has_latent and latent_umap is not None:
        embeddings.append(("latent_umap", latent_umap))
    embeddings.append(("denoise_umap", denoise_umap))
    row_specs = [("structure.input_leiden", input_leiden)]
    if has_latent and latent_leiden is not None:
        row_specs.append(("structure.latent_leiden", latent_leiden))
    row_specs.append(("structure.denoise_leiden", denoise_leiden))
    if MAPPED_SOURCE_DATASET_KEY in detail.columns:
        row_specs.append(
            (
                "metadata.mapped_source_dataset",
                detail[MAPPED_SOURCE_DATASET_KEY].astype(str).to_numpy(),
            )
        )
    _plot_overview(
        embeddings=embeddings,
        row_specs=row_specs,
        output_path=output_dir / "overview.png",
    )

    for column in METRIC_COLUMNS:
        stagate_adata.obs[column] = detail[column].to_numpy()
    stagate_adata.obs["input_leiden"] = input_leiden
    stagate_adata.obs["denoise_leiden"] = denoise_leiden
    if has_latent and latent_leiden is not None:
        stagate_adata.obs["latent_leiden"] = latent_leiden
    stagate_adata.obsm["X_umap_raw"] = raw_umap
    if has_latent and latent_umap is not None:
        stagate_adata.obsm[f"X_umap_{embedding_key}"] = latent_umap
    stagate_adata.obsm["X_umap_denoise"] = denoise_umap
    stagate_adata.uns[SUMMARY_KEY] = {
        str(row["metric"]): {
            "mean": float(row["mean"]),
            "std": float(row["std"]),
            "median": float(row["median"]),
        }
        for _, row in summary.iterrows()
    }
    stagate_adata.uns[PARAMS_KEY] = {
        "embedding_key": str(embedding_key),
        "reconstruction_key": str(reconstruction_key),
        "clean_layer": clean_layer if clean_layer is not None else "X",
        "n_model_genes": int(len(model_var_names)),
        "model_var_names": [str(name) for name in model_var_names],
    }
    return detail, summary


def resolve_mae_output_dir(output_h5ad: str, output_dir: Optional[str] = None) -> Path:
    if output_dir is not None:
        return Path(output_dir)
    output_path = Path(output_h5ad)
    output_stem = output_path.with_suffix("")
    return output_stem.parent / f"{output_stem.name}_mae"


def evaluate_stagate_mae(
    input_h5ad: str,
    output_h5ad: str,
    clean_h5ad: Optional[str] = None,
    output_dir: Optional[str] = None,
    embedding_key: str = "STAGATE",
    reconstruction_key: str = RECONSTRUCTION_KEY,
    clean_layer: Optional[str] = DEFAULT_CLEAN_LAYER,
    random_seed: int = 2020,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    input_path = Path(input_h5ad)
    output_path = Path(output_h5ad)
    output_dir_path = resolve_mae_output_dir(str(output_path), output_dir)

    mixed_adata = sc.read_h5ad(input_path)
    stagate_adata = sc.read_h5ad(output_path)
    clean_adata = sc.read_h5ad(clean_h5ad) if clean_h5ad else mixed_adata
    diagnostics, summary = write_mae_outputs(
        mixed_adata=mixed_adata,
        stagate_adata=stagate_adata,
        clean_adata=clean_adata,
        output_dir=output_dir_path,
        embedding_key=embedding_key,
        reconstruction_key=reconstruction_key,
        clean_layer=clean_layer,
        random_seed=random_seed,
    )
    stagate_adata.write_h5ad(output_path)
    return diagnostics, summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute STAGATE supervised _mae diagnostics against an external clean h5ad "
            "and write CSV, summary, overview PNG, and h5ad annotations."
        )
    )
    parser.add_argument(
        "--input-h5ad",
        required=True,
        help="Mixed/input h5ad used to train STAGATE.",
    )
    parser.add_argument(
        "--stagate-h5ad",
        "--output-h5ad",
        dest="output_h5ad",
        required=True,
        help="STAGATE output h5ad containing embedding and STAGATE_ReX reconstruction.",
    )
    parser.add_argument(
        "--clean-h5ad",
        default=None,
        help=(
            "Optional clean target h5ad with matching obs_names and var_names. "
            "When omitted, clean targets are read from --input-h5ad."
        ),
    )
    parser.add_argument(
        "--clean-layer",
        default=DEFAULT_CLEAN_LAYER,
        help=(
            "AnnData layer containing clean target expression. Default: source. "
            "Use an empty string to read clean targets from X."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for CSV/PNG outputs. Defaults to '<stagate_h5ad stem>_mae'.",
    )
    parser.add_argument(
        "--embedding-key",
        default="STAGATE",
        help="adata.obsm key containing the STAGATE embedding. Default: STAGATE.",
    )
    parser.add_argument(
        "--reconstruction-key",
        default=RECONSTRUCTION_KEY,
        help="Reconstruction key in adata.layers or adata.obsm. Default: STAGATE_ReX.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=2020,
        help="Random seed for STAGATE UMAP when it needs to be computed.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    output_dir = resolve_mae_output_dir(args.output_h5ad, args.output_dir)
    diagnostics, summary = evaluate_stagate_mae(
        input_h5ad=args.input_h5ad,
        output_h5ad=args.output_h5ad,
        clean_h5ad=args.clean_h5ad,
        output_dir=str(output_dir),
        embedding_key=args.embedding_key,
        reconstruction_key=args.reconstruction_key,
        clean_layer=args.clean_layer or None,
        random_seed=args.random_seed,
    )
    print(f"Wrote MAE diagnostics to {output_dir}")
    print(f"MAE diagnostics rows: {diagnostics.shape[0]}")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
