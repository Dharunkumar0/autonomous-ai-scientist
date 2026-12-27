"""Offline tests for the evaluation registry and saved model integrity."""
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scientist_core import Plan, export_run, read_table, run_experiment, table_bytes
from scientist_registry import (evaluation_fingerprint, reserve_external, list_runs,
                                load_trusted_run, verified_model_file)
from test_scientist import sample


class RegistryTests(unittest.TestCase):
    def test_reordering_or_relabelling_does_not_create_new_external_set(self):
        data = sample()
        frame = read_table(data).iloc[::-1].copy()
        frame["label"] = "changed"
        revised = table_bytes(frame[["z", "cat", "x", "label"]])
        self.assertEqual(evaluation_fingerprint(data, "label"), evaluation_fingerprint(revised, "label"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = reserve_external(root, data, "label")
            self.assertEqual(first["evaluation_status"], "external_first_use_local_registry")
            with self.assertRaisesRegex(ValueError, "already"):
                reserve_external(root, revised, "label")
            repeat = reserve_external(root, revised, "label", allow_reuse=True)
            self.assertEqual(repeat["evaluation_status"], "external_reuse_development")

    def test_atomic_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = sample()
            def attempt():
                try:
                    reserve_external(root, data, "label")
                    return "accepted"
                except ValueError:
                    return "blocked"
            with ThreadPoolExecutor(max_workers=2) as executor:
                outcomes = list(executor.map(lambda _: attempt(), range(2)))
            self.assertCountEqual(outcomes, ["accepted", "blocked"])

    def test_report_tampering_blocks_model_reload(self):
        model, report = run_experiment(sample(), "label", Plan("classification", "macro_f1"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory, _ = export_run(model, report, root)
            self.assertTrue((directory / "manifest.json").exists())
            with (directory / "report.md").open("a", encoding="utf-8") as handle:
                handle.write("tampered")
            with self.assertRaisesRegex(ValueError, "report integrity"):
                verified_model_file(root, directory.name)

    def test_integrity_and_explicit_trust(self):
        model, report = run_experiment(sample(), "label", Plan("classification", "macro_f1"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory, _ = export_run(model, report, root)
            self.assertEqual(list_runs(root)[0][0], directory.name)
            with self.assertRaises(ValueError):
                load_trusted_run(root, directory.name)
            loaded, saved = load_trusted_run(root, directory.name, trusted=True)
            x = read_table(b"x,cat,z\n1,north,1")
            self.assertEqual(loaded.predict(x).tolist(), model.predict(x).tolist())
            with self.assertRaises(ValueError):
                verified_model_file(root, "../anything")
            with (directory / "model.joblib").open("ab") as file:
                file.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verified_model_file(root, directory.name)


if __name__ == "__main__":
    unittest.main()
