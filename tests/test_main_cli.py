import importlib.util
import sys
import types
import unittest
from pathlib import Path


MAIN_PATH = Path(__file__).resolve().parents[1] / "main.py"
SPEC = importlib.util.spec_from_file_location("stagate_main", MAIN_PATH)
stagate_main = importlib.util.module_from_spec(SPEC)
sys.modules.setdefault("STAGATE", types.ModuleType("STAGATE"))
SPEC.loader.exec_module(stagate_main)


class StagateMainCliTest(unittest.TestCase):
    def test_parse_hidden_dims(self):
        self.assertEqual(stagate_main.parse_hidden_dims("512,30"), [512, 30])
        self.assertEqual(stagate_main.parse_hidden_dims(" 256 , 64 , 16 "), [256, 64, 16])

    def test_parse_bool_value(self):
        self.assertTrue(stagate_main.parse_bool_value("true", "flag"))
        self.assertTrue(stagate_main.parse_bool_value("1", "flag"))
        self.assertFalse(stagate_main.parse_bool_value("false", "flag"))
        self.assertFalse(stagate_main.parse_bool_value("0", "flag"))

    def test_parser_uses_shell_script_defaults(self):
        parser = stagate_main.build_arg_parser()

        args = parser.parse_args([])

        self.assertEqual(args.input_h5ad, "data/mixed/mixed_maped.h5ad")
        self.assertEqual(args.output_h5ad, "data/mixed/mixed_maped_stagate.h5ad")
        self.assertEqual(args.clean_layer, "source")
        self.assertEqual(args.graph_model, "KNN")
        self.assertEqual(args.hidden_dims, "512,30")
        self.assertEqual(args.key_added, "STAGATE")

    def test_parser_allows_cli_overrides(self):
        parser = stagate_main.build_arg_parser()

        args = parser.parse_args(
            [
                "--input-h5ad",
                "input.h5ad",
                "--output-h5ad",
                "output.h5ad",
                "--clean-h5ad",
                "clean.h5ad",
                "--graph-model",
                "Radius",
                "--rad-cutoff",
                "75",
                "--hidden-dims",
                "128,16",
            ]
        )

        self.assertEqual(args.input_h5ad, "input.h5ad")
        self.assertEqual(args.output_h5ad, "output.h5ad")
        self.assertEqual(args.clean_h5ad, "clean.h5ad")
        self.assertEqual(args.graph_model, "Radius")
        self.assertEqual(args.rad_cutoff, 75.0)
        self.assertEqual(args.hidden_dims, "128,16")


if __name__ == "__main__":
    unittest.main()
