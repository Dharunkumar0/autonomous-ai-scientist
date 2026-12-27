"""Offline Streamlit entry-point tests with a real trained/exported model."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from scientist_core import Plan, export_run, run_experiment
from test_scientist import sample

APP = Path(__file__).resolve().with_name("scientist_app.py")


class WorkbenchTests(unittest.TestCase):
    def test_initial_screen_requires_acknowledgement(self):
        at = AppTest.from_file(str(APP)).run(timeout=30)
        self.assertFalse(at.exception)
        self.assertTrue(at.button[0].disabled)
        self.assertIn("Autonomous AI Scientist", at.title[0].value)

    def test_saved_history_requires_explicit_trust(self):
        from scientist_registry import list_runs, load_trusted_run, verified_model_file
        model, report = run_experiment(sample(), "label", Plan("classification", "macro_f1"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory, _ = export_run(model, report, root)
            with patch("scientist_registry.list_runs", side_effect=lambda _: list_runs(root)), \
                 patch("scientist_registry.verified_model_file", side_effect=lambda _, run: verified_model_file(root, run)), \
                 patch("scientist_registry.load_trusted_run", side_effect=lambda _, run, trusted: load_trusted_run(root, run, trusted=trusted)) as load:
                at = AppTest.from_file(str(APP)).run(timeout=30)
                at.radio[0].set_value("Run history").run(timeout=30)
                self.assertFalse(at.exception)
                self.assertEqual(load.call_count, 0)
                at.checkbox[0].check().run(timeout=30)
                at.button[0].click().run(timeout=30)
                self.assertFalse(at.exception)
                self.assertEqual(load.call_count, 1)
                self.assertEqual(at.session_state["history_loaded_model"][0], directory.name)

    def test_research_entrypoint_and_stale_result_reset(self):
        model, report = run_experiment(sample(), "label", Plan("classification", "macro_f1"))
        report.update({"research_goal": "test", "review_agent": {"action": "inspect_errors"},
                       "local_llm": {"planning_used": False, "review_used": False}})
        with tempfile.TemporaryDirectory() as root:
            directory, report = export_run(model, report, Path(root))
            with patch("scientist_agent.research", return_value=(model, report, directory)) as run:
                at = AppTest.from_file(str(APP)).run(timeout=30)
                at.checkbox[1].check().run(timeout=30)
                at.button[0].click().run(timeout=30)
                self.assertFalse(at.exception)
                self.assertEqual(run.call_count, 1)
                self.assertGreaterEqual(len(at.metric), 3)
                self.assertTrue((directory / "report.md").is_file())
                self.assertIsNotNone(at.session_state["research_result"])
                at.text_area[0].set_value("different research goal").run(timeout=30)
                self.assertFalse(at.exception)
                self.assertNotIn("research_result", at.session_state)


if __name__ == "__main__":
    unittest.main()
