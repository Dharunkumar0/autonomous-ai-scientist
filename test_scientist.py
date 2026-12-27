"""Regression and integration tests for v2. All unit tests run offline, without GPU."""
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from scientist_core import (Plan, candidate, evaluation_inputs, export_run, predict_csv, prepare, read_table,
                            row_groups, run_experiment, sha256, split_data, table_bytes)
from scientist_agent import (CATALOG, choose_dataset, discover, fetch_dataset, plan_agent,
                             research, review_agent, _check_uci)


def sample(task="classification", n=90, offset=0):
    rng = np.random.default_rng(42 + offset)
    x = rng.normal(size=n)
    cat = np.where(x > 0, "north", "south").astype(object)
    cat[::11] = None
    z = rng.normal(size=n)
    y = np.where(x + z * .3 > 0, "yes", "no") if task == "classification" else x * 3 + z
    return table_bytes(pd.DataFrame({"x": x, "cat": cat, "z": z, "label": y}))


class FakeLLM:
    def __init__(self, response):
        self.response = response
    def json(self, system, payload, schema=None):
        return self.response


class FakeResponse(io.BytesIO):
    def geturl(self):
        return CATALOG["car"].url


class DataTests(unittest.TestCase):
    def test_bom_quotes_and_explicit_empty(self):
        frame = read_table(b'\xef\xbb\xbfx,y\n"a,b",\n"line\nnext",c\n')
        self.assertEqual(frame.iloc[0, 0], "a,b")
        self.assertTrue(pd.isna(frame.iloc[0, 1]))
        self.assertEqual(frame.iloc[1, 0], "line\nnext")

    def test_bad_records_rejected(self):
        for raw in (b"x,x\n1,2", b"x,y\n1,2,3", b"x,y\n1", b"x,y\n1,\x00b", b",y\n1,2"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    read_table(raw)

    def test_missing_target_rejected(self):
        data = sample().replace(b"yes", b"", 1)
        with self.assertRaises(ValueError):
            prepare(data, "label", "classification")

    def test_numeric_equivalents_group_together(self):
        x = read_table(b"x,y\n1,foo\n1.0,foo\n2,foo")
        groups = row_groups(x)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])

    def test_row_groups_do_not_leak(self):
        df = read_table(sample())
        df = pd.concat([df, df.iloc[:25]], ignore_index=True)
        x, y = prepare(table_bytes(df), "label", "classification")
        tr, te, _, _, _, _ = split_data(x, y, "classification")
        self.assertEqual(len(np.intersect1d(row_groups(tr), row_groups(te))), 0)

    def test_explicit_entities_stay_together_and_are_excluded(self):
        frame = read_table(sample())
        frame["entity"] = [str(i // 2) for i in range(len(frame))]
        data = table_bytes(frame)
        x, y, external, groups = evaluation_inputs(data, "label", "classification", group_column="entity")
        tr, te, _, _, _, _ = split_data(x, y, "classification", external, groups)
        self.assertNotIn("entity", tr.columns)
        self.assertFalse(set(frame.loc[tr.index, "entity"]).intersection(set(frame.loc[te.index, "entity"])))
        _, report = run_experiment(data, "label", Plan("classification", "macro_f1"), group_column="entity")
        self.assertEqual(report["split_protocol"], "entity-and-duplicate-group")
        self.assertNotIn("entity", report["feature_names"])

    def test_external_entity_overlap_rejected(self):
        left = read_table(sample())
        right = read_table(sample(offset=8))
        left["entity"] = [str(i // 2) for i in range(len(left))]
        right["entity"] = [str(i // 2) for i in range(len(right))]
        with self.assertRaisesRegex(ValueError, "entities"):
            evaluation_inputs(table_bytes(left), "label", "classification", table_bytes(right), "entity")

    def test_external_overlap_rejected(self):
        data = sample()
        with self.assertRaisesRegex(ValueError, "overlaps"):
            run_experiment(data, "label", Plan("classification", "macro_f1"), external_data=data)

    def test_numeric_target_copy_different_format_rejected(self):
        frame = read_table(sample("regression"))
        frame["leak"] = frame["label"].map(lambda v: "+" + str(float(v)) if float(v) >= 0 else str(float(v)))
        with self.assertRaisesRegex(ValueError, "duplicates"):
            run_experiment(table_bytes(frame), "label", Plan("regression", "mae"))

    def test_leaked_target_rejected(self):
        frame = read_table(sample())
        frame["leak"] = frame["label"]
        with self.assertRaisesRegex(ValueError, "duplicates"):
            run_experiment(table_bytes(frame), "label", Plan("classification", "macro_f1"))

    def test_catalog_zip_only_reads_named_member(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as z:
            z.writestr("car.data", "\n".join(["vhigh,vhigh,2,2,small,low,unacc"] * 60))
            z.writestr("../do_not_extract", "irrelevant")
        class Opener:
            def open(self, *args, **kwargs):
                return FakeResponse(stream.getvalue())
        data, spec, provenance = fetch_dataset("car", Opener())
        self.assertEqual(spec.target, "class")
        self.assertEqual(provenance["license"], "CC BY 4.0")
        self.assertEqual(len(read_table(data)), 60)

    def test_catalog_rejects_arbitrary_source(self):
        with self.assertRaises(ValueError):
            fetch_dataset("https://example.org")
        with self.assertRaises(ValueError):
            _check_uci("https://archive.ics.uci.edu.example.org/file")

    def test_discovery_and_unknown_goal(self):
        self.assertEqual(choose_dataset("Predict car acceptability"), "car")
        self.assertEqual(discover("predict wine quality")[0].id, "wine_quality")
        with self.assertRaises(ValueError):
            choose_dataset("unknown subject")


class AgentTests(unittest.TestCase):
    def test_runtime_environment_override(self):
        import os, subprocess, sys
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run([sys.executable, "-B", "-c",
                "from scientist_agent import RUNTIME, SERVER, MODEL; import json; print(json.dumps([str(RUNTIME),str(SERVER),str(MODEL)]))"],
                env=dict(os.environ, AI_SCIENTIST_RUNTIME=tmp),
                cwd=Path(__file__).resolve().parent, capture_output=True, text=True, check=True, timeout=30)
            paths = json.loads(out.stdout)
            self.assertEqual(Path(paths[0]), Path(tmp))
            self.assertEqual(Path(paths[1]), Path(tmp) / "llama" / "llama-server.exe")
            self.assertEqual(Path(paths[2]), Path(tmp) / "qwen2.5-1.5b-instruct-q4_k_m.gguf")

    def test_explicit_metric_is_preserved_on_fallback(self):
        self.assertEqual(plan_agent("maximize accuracy", "classification")[0].metric, "accuracy")
        self.assertEqual(plan_agent("minimize RMSE", "regression")[0].metric, "rmse")
        self.assertEqual(plan_agent("minimize MAE", "regression", FakeLLM({"metric":"rmse","search_rounds":2,"preferred_family":"linear"}))[0].metric, "mae")

    def test_plan_local_schema(self):
        plan, _ = plan_agent("maximize macro f1", "classification",
            FakeLLM({"metric":"macro_f1", "search_rounds":2, "preferred_family":"forest"}))
        self.assertEqual(plan.origin, "local_llm")
        self.assertEqual(plan.preferred_family, "forest")

    def test_plan_rejects_unbounded_or_extra_actions(self):
        for response in (
            {"metric":"accuracy", "search_rounds":2, "preferred_family":"forest"},
            {"metric":"macro_f1", "search_rounds":100, "preferred_family":"forest"},
            {"metric":"macro_f1", "search_rounds":2, "preferred_family":"forest", "command":"shell"},
            {"metric":"macro_f1", "search_rounds":2, "preferred_family":"unknown"}):
            with self.subTest(response=response):
                plan, _ = plan_agent("classify", "classification", FakeLLM(response))
                self.assertEqual(plan.origin, "deterministic")

    def test_review_rejects_unapproved_action(self):
        report = {"review":["flag"], "plan":{}, "selected_model":"forest", "held_out_metrics":{"accuracy":.8}}
        result = review_agent(report, FakeLLM({"action":"run_shell"}))
        self.assertEqual(result["origin"], "deterministic")

    def test_reviewer_cannot_dismiss_generalization_warning(self):
        report = {"review":["Held-out error/performance differs materially from training CV"], "plan":{},
                  "selected_model":"forest", "held_out_metrics":{"accuracy":.5}}
        result = review_agent(report, FakeLLM({"action":"no_change"}))
        self.assertEqual(result["origin"], "deterministic")
        self.assertEqual(result["action"], "check_leakage")
        self.assertIn("overridden", result["status"])

    def test_invalid_candidate(self):
        with self.assertRaises(ValueError):
            candidate("classification", "run shell")

    def test_research_fallback_is_explicit_and_exports(self):
        class Offline:
            def __enter__(self):
                raise RuntimeError("GPU unavailable")
            def __exit__(self, *args):
                return False
        with tempfile.TemporaryDirectory() as root:
            model, report, directory = research("Classify test rows", data=sample(), target="label",
                task="classification", use_llm=True, output_root=Path(root), llm_factory=Offline)
            self.assertFalse(report["local_llm"]["planning_used"])
            self.assertTrue(any("fallback" in event for event in report["events"]))
            self.assertTrue((directory / "model.joblib").is_file())

    def test_model_reviewer_valid_action(self):
        report = {"review":["flag"], "plan":{}, "selected_model":"linear", "held_out_metrics":{}}
        self.assertEqual(review_agent(report, FakeLLM({"action":"inspect_errors"}))["origin"], "local_llm")


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = sample()
        cls.model, cls.report = run_experiment(cls.data, "label", Plan("classification", "macro_f1"))

    def test_selection_uses_cv_and_bounded_fits(self):
        scores = self.report["candidate_scores"]
        self.assertEqual(len(scores), 6)
        self.assertEqual(self.report["selected_model"], max(scores, key=lambda n: scores[n]["mean"]))
        self.assertEqual(self.report["cv_folds"], 3)
        self.assertEqual(self.report["data_sha256"], sha256(self.data))

    def test_unknown_category_and_missing_prediction(self):
        result = predict_csv(self.model, b"x,cat,z\n2,very-new,1\n,,-1\n", ["x","cat","z"])
        self.assertEqual(len(read_table(result)), 2)
        with self.assertRaises(ValueError):
            predict_csv(self.model, b"x,z,cat\n1,2,north", ["x","cat","z"])

    def test_export_roundtrip(self):
        with tempfile.TemporaryDirectory() as root:
            directory, report = export_run(self.model, self.report, Path(root))
            artifact = directory / "model.joblib"
            self.assertEqual(report["model_sha256"], sha256(artifact.read_bytes()))
            recovered = joblib.load(artifact)  # trusted file generated in this test
            x = read_table(b"x,cat,z\n1,north,1")
            self.assertEqual(recovered.predict(x).tolist(), self.model.predict(x).tolist())
            other, _ = export_run(self.model, self.report, Path(root))
            self.assertNotEqual(directory, other)

    def test_external_regression(self):
        _, report = run_experiment(sample("regression"), "label", Plan("regression", "mae"),
                                   external_data=sample("regression", offset=8))
        self.assertEqual(report["evaluation"], "external")
        self.assertLess(report["held_out_metrics"]["mae"], 2)
        scores = report["candidate_scores"]
        self.assertEqual(report["selected_model"], min(scores, key=lambda n: scores[n]["mean"]))

    def test_invalid_plan(self):
        with self.assertRaises(ValueError):
            Plan("regression", "accuracy")
        with self.assertRaises(ValueError):
            Plan("classification", "macro_f1", True)


if __name__ == "__main__":
    unittest.main()
