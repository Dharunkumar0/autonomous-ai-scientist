import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import csv_dashboard


class DashboardRunnerTests(unittest.TestCase):
    def test_success_records_provenance_and_cleans_temporary_files(self):
        data = b"feature,target\n1,a\n"
        paths = []
        def fake_run(cmd, **kwargs):
            self.assertEqual(Path(cmd[1]), csv_dashboard.ROOT / "tabular_experiment.py")
            source = Path(cmd[2])
            output = Path(cmd[-1])
            paths.append(source.parent)
            self.assertEqual(source.read_bytes(), data)
            self.assertEqual(cmd[3:6], ["--target", "target", "--output"])
            self.assertEqual(kwargs["timeout"], 120)
            output.write_text(json.dumps({"dataset": "input.csv"}), encoding="utf-8")
            return SimpleNamespace(returncode=0, stderr="")
        with patch("csv_dashboard.subprocess.run", side_effect=fake_run):
            raw = csv_dashboard.run_csv(data, "target", "folder/sample.csv")
        report = json.loads(raw)
        self.assertEqual(report["dataset"], "sample.csv")
        self.assertEqual(report["input_sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(len(paths), 1)
        self.assertFalse(paths[0].exists())

    def test_failure_is_reported_and_temp_files_are_removed(self):
        paths = []
        def fake_run(cmd, **kwargs):
            paths.append(Path(cmd[2]).parent)
            return SimpleNamespace(returncode=1, stderr="bad input")
        with patch("csv_dashboard.subprocess.run", side_effect=fake_run):
            with self.assertRaisesRegex(ValueError, "bad input"):
                csv_dashboard.run_csv(b"x", "target", "sample.csv")
        self.assertEqual(len(paths), 1)
        self.assertFalse(paths[0].exists())

    def test_adaptive_uses_local_script_and_preserves_report_and_provenance(self):
        data = b"x,label\r\n1,a\r\n"
        result = {"dataset": "input.csv", "cv_scores": {"forest": {"mean": 0.8}}}
        result["runtime_versions"] = {"python": "3.12.1", "numpy": "2.1.0",
                                      "pandas": "2.2.1", "scikit-learn": "1.6.0"}

        def fake_run(cmd, **kwargs):
            source, output = Path(cmd[2]), Path(cmd[-1])
            self.assertEqual(cmd[:2], [sys.executable, str(csv_dashboard.ROOT / "adaptive_search.py")])
            self.assertEqual(cmd[3:6], ["--target", "label", "--output"])
            self.assertEqual(kwargs["timeout"], 120)
            self.assertEqual(source.read_bytes(), data)
            self.assertEqual(source.parent, output.parent)
            self.assertFalse(output.exists())
            output.write_text(json.dumps(result), encoding="utf-8")
            return SimpleNamespace(returncode=0)

        with patch("csv_dashboard.subprocess.run", side_effect=fake_run) as runner:
            raw = csv_dashboard.run_csv(data, "label", r"folder\sample.csv", "adaptive")
        self.assertFalse(Path(runner.call_args.args[0][2]).parent.exists())
        self.assertEqual(json.loads(raw), {
            **result, "dataset": "sample.csv", "input_sha256": hashlib.sha256(data).hexdigest(),
        })

    def test_unknown_mode_never_launches_a_script(self):
        with patch("csv_dashboard.subprocess.run") as runner:
            with self.assertRaises(ValueError):
                csv_dashboard.run_csv(b"x", "label", "sample.csv", "../other.py")
            runner.assert_not_called()

    def test_adaptive_timeout_cleans_up(self):
        with patch("csv_dashboard.subprocess.run", side_effect=subprocess.TimeoutExpired("cmd", 120)) as runner:
            with self.assertRaises(subprocess.TimeoutExpired):
                csv_dashboard.run_csv(b"x", "label", "sample.csv", "adaptive")
        self.assertFalse(Path(runner.call_args.args[0][2]).parent.exists())


class ComparisonTests(unittest.TestCase):
    def test_cv_rows_preserve_order_and_round_only_for_display(self):
        means = {"logistic": 0.95833333, "forest": 1.0}
        self.assertEqual(csv_dashboard.cv_rows(means), [
            {"Candidate": "logistic", "Mean training CV accuracy": "0.9583"},
            {"Candidate": "forest", "Mean training CV accuracy": "1.0000"},
        ])
        self.assertEqual(means, {"logistic": 0.95833333, "forest": 1.0})


def report_fixture(mode):
    """Self-contained UI report fixtures, not evidence of independent model quality."""
    common = {"dataset": "iris_sample.csv", "target": "target", "rows": 150,
              "seed": 42, "train_rows": 120, "test_rows": 30}
    if mode == "baseline":
        return {**common,
                "input_sha256": hashlib.sha256((csv_dashboard.ROOT / "iris_sample.csv").read_bytes()).hexdigest(),
                "cv_accuracy_mean": {"dummy": 1 / 3, "logistic": 23 / 24, "forest": 0.95},
                "selected_model": "logistic", "test_accuracy": 28 / 30, "test_macro_f1": 28 / 30}
    if mode == "adaptive":
        folds = {"dummy": [1 / 3] * 5,
                 "logistic": [23/24, 1, 23/24, 23/24, 22/24],
                 "forest": [23/24, 1, 23/24, 23/24, 22/24],
                 "logistic_low": [23/24, 22/24, 20/24, 22/24, 23/24],
                 "logistic_high": [1, 1, 23/24, 23/24, 22/24]}
        return {**common, "refined_family": "logistic", "selected_model": "logistic_high",
                "cv_scores": {name: {"mean": sum(values)/len(values), "folds": values}
                              for name, values in folds.items()},
                "refinements": ["logistic_low", "logistic_high"], "test_accuracy": 1.0, "test_macro_f1": 1.0}
    raise ValueError("Unknown fixture mode")


class MarkdownReportTests(unittest.TestCase):

    def test_versions_come_only_from_the_saved_result(self):
        for mode in ("baseline", "adaptive"):
            with self.subTest(mode=mode):
                report = report_fixture(mode)
                self.assertNotIn("## Runtime versions", csv_dashboard.render_markdown(report, mode))
                report["runtime_versions"] = {
                    "pandas": "2.2.1", "scikit-learn": "1.6.0", "numpy": "2.1.0", "python": "3.12.1",
                }
                text = csv_dashboard.render_markdown(report, mode)
                self.assertIn("## Runtime versions\n\n- Python: 3.12.1\n- NumPy: 2.1.0\n"
                              "- pandas: 2.2.1\n- scikit-learn: 1.6.0", text)
                self.assertEqual(text, csv_dashboard.render_markdown(report, mode))
                report["runtime_versions"] = {"python": "3.12\n<script>"}
                partial = csv_dashboard.render_markdown(report, mode)
                self.assertNotIn("<script>", partial)
                self.assertIn("NumPy: Unavailable", partial)

    def test_baseline_report_is_deterministic_and_preserves_result(self):
        report = report_fixture("baseline")
        before = json.dumps(report)
        text = csv_dashboard.render_markdown(report, "baseline")
        self.assertEqual(text, csv_dashboard.render_markdown(json.loads(before), "baseline"))
        self.assertEqual(json.dumps(report), before)
        for expected in (
            "Dataset: iris_sample.csv", "Input SHA-256: " + report["input_sha256"],
            "Target: target", "Mode: Baseline", "Seed: 42", "Total rows: 150",
            "Training rows: 120", "Held-out rows: 30", "Round 1",
            "| logistic | 0.9583 |", "Selected model: logistic",
            "Held-out accuracy: 0.9333", "Held-out macro F1: 0.9333",
            "not independent final validation", "leakage", "grouped", "time-ordered",
            "does not guarantee improvement",
        ):
            self.assertIn(expected, text)
        self.assertNotIn("Round 2", text)

    def test_adaptive_rounds_and_missing_provenance(self):
        report = report_fixture("adaptive")
        text = csv_dashboard.render_markdown(report, "adaptive")
        first, second = text.split("### Round 2")
        self.assertIn("Mode: Adaptive search", first)
        self.assertIn("Input SHA-256: Unavailable", first)
        self.assertIn("| forest | 0.9583 |", first)
        self.assertNotIn("logistic_low", first)
        self.assertIn("| logistic_low | 0.9167 |", second)
        self.assertIn("| logistic_high | 0.9667 |", second)
        self.assertIn("Selected model: logistic_high", second)
        self.assertIn("Held-out macro F1: 1.0000", second)
        report["input_sha256"] = hashlib.sha256((csv_dashboard.ROOT / "iris_sample.csv").read_bytes()).hexdigest()
        self.assertIn(report["input_sha256"], csv_dashboard.render_markdown(report, "adaptive"))

    def test_untrusted_fields_cannot_add_markup_or_table_cells(self):
        report = report_fixture("baseline")
        report.update(dataset="<img src=x>.csv", target="a\r\n# injected [x](url) &copy;",
                      selected_model="__bold__")
        report["cv_accuracy_mean"] = {"a|b`c\n*bad*": 0.0}
        text = csv_dashboard.render_markdown(report, "baseline")
        for unsafe in ("<img", "\n# injected", "[x](url)", "&copy;", "__bold__", "`", "*bad*"):
            self.assertNotIn(unsafe, text)
        self.assertIn("| a&#124;b&#96;c &#42;bad&#42; | 0.0000 |", text)


class DashboardModeTests(unittest.TestCase):
    def setUp(self):
        self.ui = self.enterContext(patch("csv_dashboard.st"))
        self.ui.session_state = {}
        self.ui.columns.return_value = (Mock(), Mock())
        self.ui.file_uploader.return_value = Mock(size=1)
        self.ui.file_uploader.return_value.name = "sample.csv"
        self.ui.file_uploader.return_value.getvalue.return_value = b"x"
        self.ui.text_input.return_value = "label"
        self.ui.button.return_value = True
        self.runner = self.enterContext(patch("csv_dashboard.run_csv"))

    def test_controls_each_clear_the_previous_result(self):
        self.ui.button.return_value = False
        csv_dashboard.show_csv_experiment()
        self.assertEqual(self.ui.radio.call_args.kwargs["options"], ["baseline", "adaptive"])
        for widget in (self.ui.file_uploader, self.ui.text_input, self.ui.radio):
            self.ui.session_state["csv_result"] = "old"
            widget.call_args.kwargs["on_change"]()
            self.assertNotIn("csv_result", self.ui.session_state)

    def test_each_mode_renders_its_scores_and_download(self):
        initial = {"forest": {"mean": 0.8, "folds": [0.8] * 5}}
        refined = {"forest_medium": {"mean": 0.7, "folds": [0.7] * 5}}
        baseline = {"cv_accuracy_mean": {"forest": 0.8}}
        adaptive = {"cv_scores": {**initial, **refined}, "refined_family": "forest",
                    "refinements": list(refined)}
        first = call([{"Candidate": "forest", "Mean training CV accuracy": "0.8000"}], hide_index=True)
        second = call([{"Candidate": "forest_medium", "Mean training CV accuracy": "0.7000"}], hide_index=True)
        for mode, fields, expected in [
            ("baseline", baseline, [first]),
            ("adaptive", adaptive, [first, second]),
        ]:
            with self.subTest(mode=mode):
                self.ui.dataframe.reset_mock()
                self.ui.expander.reset_mock()
                self.ui.radio.return_value = mode
                raw = json.dumps(dict(fields, selected_model="forest", test_accuracy=0.9, test_macro_f1=0.85))
                self.runner.return_value = raw
                csv_dashboard.show_csv_experiment()
                self.runner.assert_called_with(b"x", "label", "sample.csv", mode)
                self.assertEqual(self.ui.dataframe.call_args_list, expected)
                self.ui.json.assert_not_called()
                if mode == "adaptive":
                    self.ui.expander.assert_called_once_with("Training accuracy by fold", expanded=False)
                    folds = self.ui.expander.return_value.dataframe.call_args.args[0]
                    self.assertEqual([row["Candidate"] for row in folds], ["forest", "forest_medium"])
                    self.assertEqual(folds[0]["Fold 1"], "0.8000")
                    self.assertEqual(folds[1]["Fold 5"], "0.7000")
                else:
                    self.ui.expander.assert_not_called()
                self.ui.metric.assert_called_with("Selected model", "forest")
                left, right = self.ui.columns.return_value
                left.metric.assert_called_with("Held-out accuracy", 0.9)
                right.metric.assert_called_with("Held-out macro F1", 0.85)
                self.assertIn("not independent final validation", self.ui.warning.call_args.args[0])
                self.ui.download_button.assert_any_call(
                    "Download JSON", raw, file_name="csv_results.json", mime="application/json"
                )
                self.ui.download_button.assert_any_call(
                    "Download Markdown report", csv_dashboard.render_markdown(json.loads(raw), mode),
                    file_name="csv_report.md", mime="text/markdown", on_click="ignore",
                )

    def test_downloads_use_existing_session_result_without_running(self):
        self.ui.button.return_value = False
        self.ui.radio.return_value = "adaptive"
        raw = json.dumps(report_fixture("adaptive"))
        self.ui.session_state["csv_result"] = raw
        csv_dashboard.show_csv_experiment()
        self.runner.assert_not_called()
        self.assertEqual(self.ui.download_button.call_count, 2)
        self.assertEqual(self.ui.session_state["csv_result"], raw)
