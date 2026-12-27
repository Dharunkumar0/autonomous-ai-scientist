"""Bounded two-round model search for small labelled numeric CSV files."""

import argparse
import json
from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tabular_experiment import SEED, load_data, runtime_versions

def make_candidate(name):
    imputer = SimpleImputer(strategy="median")
    if name == "dummy":
        return make_pipeline(imputer, DummyClassifier(strategy="most_frequent"))
    if name in ("logistic", "logistic_low", "logistic_high"):
        c = {"logistic": 1.0, "logistic_low": 0.1, "logistic_high": 10.0}[name]
        return make_pipeline(imputer, StandardScaler(), LogisticRegression(C=c, max_iter=1000, random_state=SEED))
    if name in ("forest", "forest_shallow", "forest_medium"):
        depth = {"forest": None, "forest_shallow": 3, "forest_medium": 8}[name]
        return make_pipeline(imputer, RandomForestClassifier(n_estimators=50, max_depth=depth, random_state=SEED))
    raise ValueError(f"Unknown candidate: {name}")

def score_candidate(name, x_train, y_train, cv):
    folds = cross_val_score(make_candidate(name), x_train, y_train, cv=cv, scoring="accuracy", error_score="raise")
    return {"mean": float(folds.mean()), "folds": folds.tolist()}

def run_search(path, target):
    """Choose a refinement from training CV, then evaluate one winner."""
    x, y = load_data(path, target)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=SEED, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    initial = ("dummy", "logistic", "forest")
    scores = {name: score_candidate(name, x_train, y_train, cv) for name in initial}
    family = max(("logistic", "forest"), key=lambda name: scores[name]["mean"])
    refinements = ("logistic_low", "logistic_high") if family == "logistic" else ("forest_shallow", "forest_medium")
    for name in refinements:
        scores[name] = score_candidate(name, x_train, y_train, cv)
    selected = max(scores, key=lambda name: scores[name]["mean"])
    model = make_candidate(selected)
    model.fit(x_train, y_train)
    prediction = model.predict(x_test)
    result = dict(dataset=Path(path).name, target=target, rows=len(x), seed=SEED)
    result["runtime_versions"] = runtime_versions()
    result.update(train_rows=len(x_train), test_rows=len(x_test), refined_family=family)
    result.update(selected_model=selected, cv_scores=scores, refinements=list(refinements))
    result["test_accuracy"] = float(accuracy_score(y_test, prediction))
    result["test_macro_f1"] = float(f1_score(y_test, prediction, average="macro", zero_division=0))
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="Local labelled numeric CSV file")
    parser.add_argument("--target", required=True, help="Name of the label column")
    parser.add_argument("--output", default="adaptive_results.json", help="New JSON output path")
    args = parser.parse_args()
    if Path(args.csv_path).resolve() == Path(args.output).resolve():
        parser.error("Output must differ from the input CSV")
    if Path(args.output).exists():
        parser.error("Output exists; choose a new path")
    try:
        result = run_search(args.csv_path, args.target)
        serialized = json.dumps(result, indent=2, allow_nan=False)
        with Path(args.output).open("x", encoding="utf-8") as output:
            output.write(serialized)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(f"Results written to {args.output}")

if __name__ == "__main__":
    main()
