import json
import platform
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import sklearn
from tabular_experiment import load_data, run_experiment, runtime_versions


class RuntimeVersionTests(unittest.TestCase):
    def test_only_loaded_versions_are_recorded(self):
        expected = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
        }
        self.assertEqual(runtime_versions(), expected)
        self.assertEqual(json.loads(json.dumps(runtime_versions())), expected)


class TabularTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "sample.csv"
        rows = [(float(i), float(i % 4), "a" if i < 20 else "b") for i in range(40)]
        self.frame = pd.DataFrame(rows, columns=["x", "z", "label"])
        self.frame.loc[0, "z"] = None
        self.frame.to_csv(self.path, index=False)

    def test_rejects_duplicate_raw_headers(self):
        rows = "".join(f"{i},{i % 2},{i % 2}\n" for i in range(20))
        for header in (
            "x,target,target",
            'x,"target",target',
            '\ufeff\r\n \t\r\n"x","target","target"',
            '\ufeff"target",x,target',
            '"x,y","x,y",target',
        ):
            with self.subTest(header=header):
                self.path.write_bytes((header + "\n" + rows).encode("utf-8"))
                with self.assertRaisesRegex(ValueError, "Duplicate CSV headers"):
                    load_data(self.path, "target")

    def test_preserves_distinct_literal_headers(self):
        rows = "".join(f"{i},{i + 1},{i % 2}\n" for i in range(20))
        for header, features in (
            ("x,target.1,target", ["x", "target.1"]),
            ('\ufeff\r\n \t\r\n"x,y","a""b","target"', ["x,y", 'a"b']),
            ('"two\nlines",z,target', ["two\nlines", "z"]),
            ("NA,NULL,target", ["NA", "NULL"]),
            ("01,1,target", ["01", "1"]),
        ):
            with self.subTest(header=header):
                self.path.write_bytes((header + "\n" + rows).encode("utf-8"))
                features_frame, labels = load_data(self.path, "target")
                self.assertEqual(list(features_frame.columns), features)
                self.assertEqual(labels.tolist(), ["0", "1"] * 10)

    def test_rejects_extra_fields_before_index_inference(self):
        rows = "".join(f"{i},{i % 2},{i % 2}\n" for i in range(20))
        self.path.write_bytes(("x,target\n" + rows).encode())
        with self.assertRaisesRegex(ValueError, "row 1 has 3 fields.*expected 2"):
            load_data(self.path, "target")

    def test_rejects_inconsistent_record_widths(self):
        # A missing trailing feature would otherwise be padded with NaN.
        rows = "".join(f"{i % 2},{i}\n" for i in range(20))
        for record, count in [("0", 1), ('""', 1), ("0,1,", 3), ('"a,\nb",1,2', 3)]:
            with self.subTest(record=record):
                self.path.write_bytes(("target,x\n" + rows + record).encode())
                with self.assertRaisesRegex(ValueError, f"row 21 has {count} fields.*expected 2"):
                    load_data(self.path, "target")

    def test_valid_quoted_records_and_explicit_empty_cells(self):
        header = '\ufeff\r\n \t\r\n"x,y",target,z\r\n'
        rows = '\r\n \t\r\n'.join(
            [',"a,b",1', '2,"two\n\nlines",'] +
            [f'{i},"a,b",3\n{i},"two\n\nlines",4' for i in range(9)]
        )
        self.path.write_bytes((header + rows).encode())
        features, labels = load_data(self.path, "target")
        self.assertEqual(list(features.columns), ["x,y", "z"])
        self.assertEqual(labels.tolist(), ["a,b", "two\n\nlines"] * 10)
        self.assertTrue(pd.isna(features.loc[0, "x,y"]))
        self.assertTrue(pd.isna(features.loc[1, "z"]))

    def test_row_limit_counts_nonblank_records(self):
        data = b"x,target\n" + b'1,"a\na"\n\n2,b\n' * 1000
        self.path.write_bytes(data)
        self.assertEqual(len(load_data(self.path, "target")[0]), 2000)
        self.path.write_bytes(data + b"3,b\n")
        with self.assertRaisesRegex(ValueError, "row limit"):
            load_data(self.path, "target")

    def test_rejects_unclosed_quoted_record(self):
        self.path.write_bytes(b'x,target\n1,"a\n2,b\n')
        with self.assertRaisesRegex(ValueError, "Invalid CSV"):
            load_data(self.path, "target")

    def test_rejects_headers_that_pandas_would_truncate(self):
        self.path.write_bytes(b"x,target,target\x00suffix\n" + b"1,0,0\n2,1,1\n" * 10)
        with self.assertRaisesRegex(ValueError, "null characters"):
            load_data(self.path, "target")

    def test_rejects_nul_in_features_and_targets_before_pandas(self):
        prefix = b"x,target\n" + b"2,dog\n1,cat\n" * 9 + b"2,dog\n"
        for record in (b"1\x00BAD,cat", b"1,cat\x00DOG", b'1,"cat\n\x00DOG"'):
            with self.subTest(record=record), patch("tabular_experiment.pd.read_csv") as read_csv:
                self.path.write_bytes(prefix + record)
                with self.assertRaisesRegex(ValueError, "data row 20.*null characters"):
                    load_data(self.path, "target")
                read_csv.assert_not_called()

    def test_preserves_clean_numeric_features_and_text_targets(self):
        self.path.write_bytes(b"x,target\n" + b"2,dog\n1,cat\n" * 10)
        features, labels = load_data(self.path, "target")
        self.assertEqual(features["x"].tolist(), [2, 1] * 10)
        self.assertEqual(labels.tolist(), ["dog", "cat"] * 10)

    def test_rejects_oversize_file_before_parsing(self):
        with self.path.open("wb") as source:
            source.truncate(5_000_001)
        with self.assertRaisesRegex(ValueError, "5 MB"):
            load_data(self.path, "target")

    def test_run_is_reproducible(self):
        first = run_experiment(self.path, "label")
        second = run_experiment(self.path, "label")
        self.assertEqual(first, second)
        self.assertEqual(first["runtime_versions"], runtime_versions())
        self.assertIn(first["selected_model"], first["cv_accuracy_mean"])
        self.assertEqual((first["train_rows"], first["test_rows"]), (32, 8))
        self.assertTrue(0 <= first["test_accuracy"] <= 1)
        self.assertTrue(0 <= first["test_macro_f1"] <= 1)
    def test_rejects_invalid_data(self):
        with self.assertRaisesRegex(ValueError, "Target column"):
            load_data(self.path, "missing")
        bad = self.frame.copy()
        bad["x"] = "not numeric"
        bad.to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "numeric"):
            load_data(self.path, "label")
        bad = self.frame.copy()
        bad.loc[0, "label"] = None
        bad.to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "missing"):
            load_data(self.path, "label")
        bad = self.frame.iloc[:25]
        bad.to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "at least 10"):
            load_data(self.path, "label")
    def test_output_cannot_overwrite_csv(self):
        before = self.path.read_bytes()
        script = Path(__file__).with_name("tabular_experiment.py")
        command = [sys.executable, str(script), str(self.path), "--target", "label", "--output", str(self.path)]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=20)
        self.assertNotEqual(completed.returncode, 0)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertIn("Output must differ", completed.stderr)
    def test_cli_writes_output(self):
        output = Path(self.temp.name) / "result.json"
        script = Path(__file__).with_name("tabular_experiment.py")
        command = [sys.executable, str(script), str(self.path), "--target", "label", "--output", str(output)]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(result["runtime_versions"], runtime_versions())
        self.assertEqual(result["rows"], 40)
        self.assertIn(result["selected_model"], result["cv_accuracy_mean"])
        before = output.read_bytes()
        refused = subprocess.run(command, capture_output=True, text=True, timeout=20)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("Output exists", refused.stderr)
        self.assertEqual(output.read_bytes(), before)
        replaced = subprocess.run(command + ["--overwrite"], capture_output=True, text=True, timeout=30)
        self.assertEqual(replaced.returncode, 0, replaced.stderr)
        
