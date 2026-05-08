import tempfile
import unittest
import importlib.util
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

METRICS_PATH = Path(__file__).resolve().parents[1] / "STAGATE" / "metrics.py"
SPEC = importlib.util.spec_from_file_location("stagate_metrics", METRICS_PATH)
stagate_metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stagate_metrics)

RECONSTRUCTION_VAR_NAMES_KEY = stagate_metrics.RECONSTRUCTION_VAR_NAMES_KEY
build_mae_diagnostics = stagate_metrics.build_mae_diagnostics
compute_supervised_mae_metrics = stagate_metrics.compute_supervised_mae_metrics
get_clean_expression = stagate_metrics.get_clean_expression
write_mae_outputs = stagate_metrics.write_mae_outputs
resolve_mae_output_dir = stagate_metrics.resolve_mae_output_dir


class StagateMaeMetricsTest(unittest.TestCase):
    def test_compute_supervised_mae_metrics_uses_l1_improvement_rate(self):
        mixed = np.asarray(
            [
                [3.0, 3.0],
                [3.0, 3.0],
                [3.0, 3.0],
                [1.0, 1.0],
            ],
            dtype=np.float32,
        )
        pred = np.asarray(
            [
                [1.0, 1.0],
                [3.0, 3.0],
                [5.0, 5.0],
                [1.5, 1.5],
            ],
            dtype=np.float32,
        )
        clean = np.asarray(
            [
                [1.0, 1.0],
                [1.0, 1.0],
                [1.0, 1.0],
                [1.0, 1.0],
            ],
            dtype=np.float32,
        )

        metrics = compute_supervised_mae_metrics(mixed, pred, clean)

        self.assertTrue(
            np.allclose(metrics["input_crosstalk_mae"], [2.0, 2.0, 2.0, 0.0])
        )
        self.assertTrue(
            np.allclose(metrics["remaining_crosstalk_mae"], [0.0, 2.0, 4.0, 0.5])
        )
        self.assertTrue(
            np.allclose(metrics["removed_crosstalk_mae"], [2.0, 0.0, -2.0, -0.5])
        )
        self.assertTrue(
            np.allclose(metrics["denoise_improvement_rate"], [1.0, 0.0, -1.0, 0.0])
        )
        self.assertEqual(
            metrics["denoise_is_improved"].tolist(),
            [True, False, False, False],
        )

    def test_build_mae_diagnostics_supports_sparse_input_and_obsm_reconstruction(self):
        mixed = ad.AnnData(
            sp.csr_matrix(
                np.asarray(
                    [
                        [2.0, 10.0, 4.0],
                        [4.0, 20.0, 6.0],
                    ],
                    dtype=np.float32,
                )
            ),
            obs=pd.DataFrame(index=["cell_a", "cell_b"]),
            var=pd.DataFrame(index=["gene_a", "gene_b", "gene_c"]),
        )
        clean = ad.AnnData(
            sp.csr_matrix(
                np.asarray(
                    [
                        [1.0, 10.0, 1.0],
                        [1.0, 20.0, 1.0],
                    ],
                    dtype=np.float32,
                )
            ),
            obs=pd.DataFrame(index=["cell_a", "cell_b"]),
            var=pd.DataFrame(index=["gene_a", "gene_b", "gene_c"]),
        )
        stagate = mixed.copy()
        stagate.obsm["STAGATE_ReX"] = np.asarray(
            [
                [1.0, 3.0],
                [2.0, 1.0],
            ],
            dtype=np.float32,
        )
        stagate.uns[RECONSTRUCTION_VAR_NAMES_KEY] = np.asarray(
            ["gene_a", "gene_c"],
            dtype=str,
        )

        diagnostics, summary, _pred, model_genes = build_mae_diagnostics(
            mixed,
            stagate,
            clean,
            clean_layer=None,
        )

        self.assertEqual(model_genes.tolist(), ["gene_a", "gene_c"])
        self.assertTrue(
            np.allclose(diagnostics["input_crosstalk_mae"], [2.0, 4.0])
        )
        self.assertTrue(
            np.allclose(diagnostics["remaining_crosstalk_mae"], [1.0, 0.5])
        )
        self.assertTrue(
            np.allclose(diagnostics["removed_crosstalk_mae"], [1.0, 3.5])
        )
        self.assertTrue(
            np.allclose(diagnostics["denoise_improvement_rate"], [0.5, 0.875])
        )
        self.assertEqual(
            summary.columns.tolist(),
            ["metric", "mean", "std", "median"],
        )
        self.assertIn("denoise_is_improved", summary["metric"].tolist())
        improved_row = summary.loc[
            summary["metric"] == "denoise_is_improved"
        ].iloc[0]
        self.assertAlmostEqual(float(improved_row["mean"]), 1.0)

    def test_build_mae_diagnostics_reads_clean_target_from_source_layer(self):
        mixed = ad.AnnData(
            np.asarray([[2.0, 4.0], [4.0, 6.0]], dtype=np.float32),
            obs=pd.DataFrame(index=["cell_a", "cell_b"]),
            var=pd.DataFrame(index=["gene_a", "gene_b"]),
        )
        mixed.layers["source"] = np.asarray(
            [[1.0, 1.0], [1.0, 1.0]],
            dtype=np.float32,
        )
        stagate = mixed.copy()
        stagate.layers["STAGATE_ReX"] = np.asarray(
            [[1.0, 3.0], [2.0, 1.0]],
            dtype=np.float32,
        )

        diagnostics, _summary, _pred, _model_genes = build_mae_diagnostics(
            mixed,
            stagate,
            mixed,
        )

        self.assertTrue(
            np.allclose(diagnostics["input_crosstalk_mae"], [2.0, 4.0])
        )
        self.assertTrue(
            np.allclose(diagnostics["remaining_crosstalk_mae"], [1.0, 0.5])
        )

    def test_get_clean_expression_can_read_x_when_layer_is_none(self):
        adata = ad.AnnData(np.asarray([[1.0, 2.0]], dtype=np.float32))

        clean = get_clean_expression(adata, clean_layer=None)

        self.assertTrue(np.allclose(clean, [[1.0, 2.0]]))

    def test_build_mae_diagnostics_requires_matching_obs_names(self):
        mixed = ad.AnnData(
            np.ones((2, 2), dtype=np.float32),
            obs=pd.DataFrame(index=["a", "b"]),
            var=pd.DataFrame(index=["g1", "g2"]),
        )
        clean = mixed.copy()
        stagate = mixed.copy()
        stagate.obs_names = ["b", "a"]
        stagate.layers["STAGATE_ReX"] = np.ones((2, 2), dtype=np.float32)

        with self.assertRaisesRegex(ValueError, "obs_names"):
            build_mae_diagnostics(mixed, stagate, clean)

    def test_build_mae_diagnostics_requires_matching_clean_var_names(self):
        mixed = ad.AnnData(
            np.ones((2, 2), dtype=np.float32),
            obs=pd.DataFrame(index=["a", "b"]),
            var=pd.DataFrame(index=["g1", "g2"]),
        )
        clean = mixed.copy()
        clean.var_names = ["g2", "g1"]
        stagate = mixed.copy()
        stagate.layers["STAGATE_ReX"] = np.ones((2, 2), dtype=np.float32)

        with self.assertRaisesRegex(ValueError, "var_names"):
            build_mae_diagnostics(mixed, stagate, clean)

    def test_write_mae_outputs_writes_csv_png_and_h5ad_annotations(self):
        mixed = ad.AnnData(
            np.asarray([[2.0, 4.0], [4.0, 6.0]], dtype=np.float32),
            obs=pd.DataFrame(
                {"mapped_source_dataset": ["MC", "P5"]},
                index=["cell_a", "cell_b"],
            ),
            var=pd.DataFrame(index=["gene_a", "gene_b"]),
        )
        mixed.obsm["spatial"] = np.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        clean = ad.AnnData(
            np.asarray([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32),
            obs=pd.DataFrame(index=["cell_a", "cell_b"]),
            var=pd.DataFrame(index=["gene_a", "gene_b"]),
        )
        stagate = mixed.copy()
        stagate.layers["STAGATE_ReX"] = np.asarray(
            [[1.0, 3.0], [2.0, 1.0]],
            dtype=np.float32,
        )
        stagate.obsm["STAGATE"] = np.asarray([[0.0], [1.0]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            diagnostics, summary = write_mae_outputs(
                mixed,
                stagate,
                clean,
                Path(tmpdir),
                embedding_key="STAGATE",
                clean_layer=None,
            )

            self.assertTrue(Path(tmpdir, "stagate_mae_detail.csv").exists())
            self.assertTrue(Path(tmpdir, "stagate_mae_summary.csv").exists())
            self.assertTrue(Path(tmpdir, "overview.png").exists())
            self.assertFalse(Path(tmpdir, "stagate_mae_diagnostics.csv").exists())
            self.assertIn("input_crosstalk_mae", stagate.obs.columns)
            self.assertIn("STAGATE_mae_summary", stagate.uns)
            self.assertIn("mapped_source_dataset", diagnostics.columns)
            self.assertIn("x_latent_umap", diagnostics.columns)
            self.assertIn("input_leiden", diagnostics.columns)
            self.assertIn("denoise_leiden", diagnostics.columns)
            self.assertEqual(
                summary.columns.tolist(),
                ["metric", "mean", "std", "median"],
            )
            self.assertGreaterEqual(summary.shape[0], 5)

    def test_write_mae_outputs_skips_latent_columns_without_embedding(self):
        mixed = ad.AnnData(
            np.asarray([[2.0, 4.0], [4.0, 6.0]], dtype=np.float32),
            obs=pd.DataFrame(index=["cell_a", "cell_b"]),
            var=pd.DataFrame(index=["gene_a", "gene_b"]),
        )
        mixed.obsm["spatial"] = np.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        clean = ad.AnnData(
            np.asarray([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32),
            obs=pd.DataFrame(index=["cell_a", "cell_b"]),
            var=pd.DataFrame(index=["gene_a", "gene_b"]),
        )
        stagate = mixed.copy()
        stagate.layers["STAGATE_ReX"] = np.asarray(
            [[1.0, 3.0], [2.0, 1.0]],
            dtype=np.float32,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            diagnostics, _summary = write_mae_outputs(
                mixed,
                stagate,
                clean,
                Path(tmpdir),
                embedding_key="STAGATE",
                clean_layer=None,
            )
            self.assertNotIn("x_latent_umap", diagnostics.columns)
            self.assertNotIn("y_latent_umap", diagnostics.columns)

    def test_resolve_mae_output_dir_defaults_next_to_stagate_h5ad(self):
        output_dir = resolve_mae_output_dir("data/mixed/mixed_maped_stagate.h5ad")

        self.assertEqual(
            output_dir,
            Path("data/mixed/mixed_maped_stagate_mae"),
        )

    def test_cli_parser_accepts_required_paths(self):
        parser = stagate_metrics.build_arg_parser()

        args = parser.parse_args(
            [
                "--input-h5ad",
                "input.h5ad",
                "--stagate-h5ad",
                "stagate.h5ad",
                "--clean-h5ad",
                "clean.h5ad",
            ]
        )

        self.assertEqual(args.input_h5ad, "input.h5ad")
        self.assertEqual(args.output_h5ad, "stagate.h5ad")
        self.assertEqual(args.clean_h5ad, "clean.h5ad")
        self.assertEqual(args.clean_layer, "source")
        self.assertEqual(args.embedding_key, "STAGATE")


if __name__ == "__main__":
    unittest.main()
