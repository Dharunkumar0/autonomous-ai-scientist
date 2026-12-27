"""Run a bounded local experiment and create a review report."""
import json
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = PROJECT_DIR / "results.json"
REPORT_PATH = PROJECT_DIR / "review.md"
RUN_TIMEOUT = 120
EXPECTED_MODELS = {"dummy", "logistic", "forest"}

def validate_results(result: dict) -> None:
    """Reject malformed or internally inconsistent artifacts."""
    if result.get("dataset") != "Iris (scikit-learn)" or result.get("seed") != 42:
        raise ValueError("Unexpected dataset or seed")
    scores = result["cv_accuracy"]
    if set(scores) != EXPECTED_MODELS:
        raise ValueError("Unexpected model set")
    if any(not 0 <= score <= 1 for score in scores.values()):
        raise ValueError("CV scores must be between 0 and 1")
    if result["selected_model"] != max(scores, key=scores.get):
        raise ValueError("Selected model does not match the CV winner")
    classes = result["classes"]
    matrix = result["confusion_matrix"]
    if classes != ["setosa", "versicolor", "virginica"]:
        raise ValueError("Unexpected class labels")
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("Confusion matrix must be 3 by 3")
    if any(type(count) is not int or count < 0 for row in matrix for count in row):
        raise ValueError("Confusion counts must be nonnegative integers")
    total = sum(sum(row) for row in matrix)
    if total != 30:
        raise ValueError("Unexpected held-out test size")
    accuracy = sum(matrix[i][i] for i in range(3)) / total
    f1_scores = []
    for i in range(3):
        denominator = sum(matrix[i]) + sum(row[i] for row in matrix)
        f1_scores.append(2 * matrix[i][i] / denominator if denominator else 0.0)
    macro_f1 = sum(f1_scores) / 3
    if [sum(row) for row in matrix] != [10, 10, 10]:
        raise ValueError("Unexpected per-class test counts")
    reported_accuracy = result["test_accuracy"]
    reported_f1 = result["test_macro_f1"]
    if not 0 <= reported_accuracy <= 1 or abs(accuracy - reported_accuracy) > 1e-9:
        raise ValueError("Accuracy does not match the confusion matrix")
    if not 0 <= reported_f1 <= 1 or abs(macro_f1 - reported_f1) > 1e-9:
        raise ValueError("Macro F1 does not match the confusion matrix")

def run_experiment() -> dict:
    """Run the fixed baseline in the project directory."""
    command = [sys.executable, str(PROJECT_DIR / "baseline.py")]
    completed = subprocess.run(command, cwd=PROJECT_DIR, capture_output=True, text=True, timeout=RUN_TIMEOUT)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr or "Baseline failed")
    result = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    validate_results(result)
    return result

def render_report(result: dict) -> str:
    """Turn validated evidence into a concise, bounded review."""
    scores = result["cv_accuracy"]
    lines = ["# Iris experiment review", "", "## Scope"]
    lines.append("Deterministic local workflow; no LLM or autonomous research agent.")
    lines.append("Question: how do the fixed candidates compare on training CV?")
    lines.append("Budget: three candidates, five folds each, one final fit; 120-second timeout.")
    lines.append("")
    lines.append("## Evidence")
    lines.append(result["protocol"])
    for model in ("dummy", "logistic", "forest"):
        lines.append(f"- {model}: mean CV accuracy {scores[model]:.4f}")
    selected = result["selected_model"]
    accuracy = result["test_accuracy"]
    macro_f1 = result["test_macro_f1"]
    lines.append(f"Selected by CV: {selected}. Held-out accuracy: {accuracy:.4f}; macro F1: {macro_f1:.4f}.")
    lines.append("")
    lines.append("## Interpretation")
    lines.append("This is a small, fixed comparison, not a general scientific discovery.")
    lines.append("The held-out set has only 30 samples; results may vary with another split.")
    lines.append("The candidates and dataset were chosen in advance. No LLM or external data is used.")
    lines.append("Future work: validate on additional datasets and splits before drawing broader conclusions.")
    return "\n".join(lines) + "\n"

def main() -> None:
    result = run_experiment()
    report = render_report(result)
    report_path = REPORT_PATH
    report_path.write_text(report, encoding="utf-8")
    print(f"Validated results and wrote {report_path}")

if __name__ == "__main__":
    main()
