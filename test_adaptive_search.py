import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sklearn.datasets import load_iris

from adaptive_search import make_candidate, run_search
from tabular_experiment import runtime_versions


class AdaptiveSearchTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "iris.csv"
        load_iris(as_frame=True).frame.to_csv(self.path, index=False)

    def test_refinement_uses_training_partition(self):
        for family in ("logistic", "forest"):
            with self.subTest(family=family):
                means = {"dummy": 0.2, "logistic": 0.7, "forest": 0.7}
                means[family] = 0.8
                names = ("logistic_low", "logistic_high") if family == "logistic" else ("forest_shallow", "forest_medium")
                means.update({names[0]: 0.85, names[1]: 0.75})
                def fake_score(name, x_train, y_train, cv):
                    self.assertEqual(len(x_train), 120)
                    self.assertEqual(len(y_train), 120)
                    self.assertEqual(cv.n_splits, 5)
                    return {"mean": means[name], "folds": [means[name]] * 5}
                with patch("adaptive_search.score_candidate", side_effect=fake_score) as scorer:
                    result = run_search(self.path, "target")
                self.assertEqual(result["refined_family"], family)
                self.assertEqual(result["runtime_versions"], runtime_versions())
                self.assertEqual(result["refinements"], list(names))
                self.assertEqual(result["selected_model"], names[0])
                self.assertEqual(scorer.call_count, 5)
                self.assertEqual(result["test_rows"], 30)
                self.assertTrue(0 <= result["test_accuracy"] <= 1)
                self.assertTrue(0 <= result["test_macro_f1"] <= 1)

    def test_unknown_candidate_rejected(self):
        with self.assertRaises(ValueError):
            make_candidate("unknown")

    def test_nonfinite_result_does_not_create_file(self):
        from adaptive_search import main
        output = Path(self.folder.name) / "result.json"
        argv = ["adaptive_search.py", str(self.path), "--target", "target", "--output", str(output)]
        with patch("sys.argv", argv), patch("adaptive_search.run_search", return_value={"score": float("nan")}):
            with self.assertRaises(SystemExit) as exc:
                main()
            self.assertEqual(exc.exception.code, 2)
        self.assertFalse(output.exists())
