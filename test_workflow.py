import unittest

from workflow import render_report, validate_results


def valid_result():
    result = {}
    result["dataset"] = "Iris (scikit-learn)"
    result["seed"] = 42
    result["cv_accuracy"] = {"dummy": 0.3, "logistic": 0.9, "forest": 0.8}
    result["selected_model"] = "logistic"
    result["classes"] = ["setosa", "versicolor", "virginica"]
    result["confusion_matrix"] = [[10, 0, 0], [0, 10, 0], [0, 0, 10]]
    result["test_accuracy"] = 1.0
    result["test_macro_f1"] = 1.0
    result["protocol"] = "Fixture protocol"
    return result

class WorkflowTests(unittest.TestCase):
    def test_valid_result_and_report(self):
        result = valid_result()
        validate_results(result)
        report = render_report(result)
        self.assertIn("Held-out accuracy: 1.0000", report)
        self.assertIn("not a general scientific discovery", report)

    def test_rejects_inconsistent_results(self):
        cases = [("dataset", "other"), ("selected_model", "forest")]
        cases += [("test_accuracy", 0.5), ("test_macro_f1", 0.5)]
        cases += [("confusion_matrix", [[1]])]
        for key, value in cases:
            with self.subTest(key=key):
                result = valid_result()
                result[key] = value
                with self.assertRaises(ValueError):
                    validate_results(result)
