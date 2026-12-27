"""Run a bounded numeric CSV classification experiment locally."""
import argparse
import csv
import json
import platform
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
MAX_ROWS = 2000
MAX_FEATURES = 20
MAX_BYTES = 5_000_000


def runtime_versions():
    """Record only versions from the interpreter and libraries running the experiment."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
    }


def validate_records(source):
    """Check logical records before pandas can infer an index or pad short rows."""
    width = None
    rows = 0
    # Allow a quoted field up to the existing file limit.
    previous_limit = csv.field_size_limit(MAX_BYTES)
    try:
        for line in source:
            if not line.strip(" \t\r\n"):
                continue
            # Only skip blanks between records. The reader consumes any continuation
            # lines directly, including blank lines inside a quoted value.
            record = next(csv.reader(chain((line,), source), strict=True))
            # The pandas C parser can silently truncate any field at a NUL.
            if any("\x00" in field for field in record):
                location = "headers" if width is None else f"data row {rows + 1}"
                raise ValueError(f"CSV {location} cannot contain null characters")
            if width is None:
                width = len(record)
                if len(set(record)) != width:
                    raise ValueError("Duplicate CSV headers are not allowed")
                continue
            rows += 1
            if rows > MAX_ROWS:
                raise ValueError("CSV exceeds the row limit")
            if len(record) != width:
                raise ValueError(
                    f"CSV data row {rows} has {len(record)} fields; expected {width} from the header"
                )
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV: {exc}") from exc
    finally:
        csv.field_size_limit(previous_limit)
    if width is None:
        raise ValueError("CSV header is missing")


def load_data(path, target):
    """Load a small labelled numeric table; reject unsupported inputs."""
    if Path(path).stat().st_size > MAX_BYTES:
        raise ValueError("CSV exceeds the 5 MB limit")
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        validate_records(source)
        source.seek(0)
        frame = pd.read_csv(source, nrows=MAX_ROWS + 1)
    if len(frame) > MAX_ROWS:
        raise ValueError("CSV exceeds the row limit")
    if target not in frame.columns:
        raise ValueError("Target column not found")
    if frame.shape[1] < 2 or frame.shape[1] - 1 > MAX_FEATURES:
        raise ValueError("CSV must have 1 to 20 feature columns")
    if frame[target].isna().any():
        raise ValueError("Target labels must not be missing")
    y = frame[target].astype(str)
    counts = y.value_counts()
    if not 2 <= len(counts) <= 20 or counts.min() < 10:
        raise ValueError("Use 2 to 20 classes with at least 10 rows per class")
    X = frame.drop(columns=[target])
    try:
        X = X.apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError("Features must be numeric") from exc
    if X.isna().all().any() or np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError("Features must not be all missing or infinite")
    return X, y

def run_experiment(path, target):
    X, y = load_data(path, target)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    models = {
        "dummy": make_pipeline(SimpleImputer(strategy="median"), DummyClassifier(strategy="most_frequent")),
        "logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
        "forest": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = {}
    for name, model in models.items():
        folds = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", error_score="raise")
        scores[name] = float(folds.mean())
    selected = max(scores, key=scores.get)
    models[selected].fit(X_train, y_train)
    prediction = models[selected].predict(X_test)
    return {
        "dataset": Path(path).name,
        "target": target,
        "feature_names": list(X.columns),
        "rows": len(X),
        "classes": int(y.nunique()),
        "seed": SEED,
        "runtime_versions": runtime_versions(),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "cv_accuracy_mean": scores,
        "selected_model": selected,
        "test_accuracy": float(accuracy_score(y_test, prediction)),
        "test_macro_f1": float(f1_score(y_test, prediction, average="macro")),
        }
    
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="Local labelled CSV file")
    parser.add_argument("--target", required=True, help="Name of the label column")
    parser.add_argument("--output", default="tabular_results.json", help="JSON output path")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output")
    args = parser.parse_args()
    if Path(args.csv_path).resolve() == Path(args.output).resolve():
        parser.error("Output must differ from the input CSV")
    if Path(args.output).exists() and not args.overwrite:
        parser.error("Output exists; use --overwrite to replace it")
    try:
        result = run_experiment(args.csv_path, args.target)
        Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(f"Results written to {args.output}")

if __name__ == "__main__":
    main()

