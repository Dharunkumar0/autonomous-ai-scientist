"""Bounded, leakage-aware tabular research engine. No network or LLM execution."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import platform
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             mean_absolute_error, root_mean_squared_error, r2_score)
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MAX_BYTES = 8_000_000
MAX_ROWS = 10_000
MAX_FEATURES = 64
SEED = 42
TASKS = {"classification", "regression"}
METRICS = {"classification": {"macro_f1": "f1_macro", "accuracy": "accuracy"},
           "regression": {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}}
FAMILIES = ("linear", "forest", "extra")
REFINEMENTS = {"linear": ("linear_reg1", "linear_reg2"), "forest": ("forest_depth4", "forest_depth10"),
               "extra": ("extra_depth6", "extra_depth14")}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_table(data: bytes, *, delimiter=",", header=None, min_rows=1) -> pd.DataFrame:
    if not data or len(data) > MAX_BYTES:
        raise ValueError("CSV must be nonempty and at most 8 MB")
    if b"\x00" in data:
        raise ValueError("CSV contains a NUL")
    try:
        source = io.StringIO(data.decode("utf-8-sig"), newline="")
        records = csv.reader(source, delimiter=delimiter, strict=True)
        rows = []
        for record in records:
            if not record or (len(record) == 1 and not record[0].strip()):
                continue
            if any(len(cell) > 4096 for cell in record):
                raise ValueError("CSV field exceeds 4096 characters")
            rows.append(record)
            if len(rows) > MAX_ROWS + 1:
                raise ValueError("CSV exceeds row limit")
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("Invalid UTF-8 CSV") from exc
    if not rows:
        raise ValueError("CSV is empty")
    cols = list(header) if header is not None else rows.pop(0)
    if not 1 <= len(cols) <= MAX_FEATURES + 1 or len(cols) != len(set(cols)) or any(not c.strip() for c in cols):
        raise ValueError("Headers must be unique and nonempty, at most 65 columns")
    if len(rows) < min_rows or len(rows) > MAX_ROWS:
        raise ValueError(f"Expected {min_rows} to {MAX_ROWS} rows")
    if any(len(row) != len(cols) for row in rows):
        raise ValueError("CSV row width differs from header")
    return pd.DataFrame(rows, columns=cols, dtype=object).replace("", np.nan)


def table_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def prepare(data: bytes, target: str, task: str):
    frame = read_table(data, min_rows=50)
    if task not in TASKS or target not in frame or frame.shape[1] < 2:
        raise ValueError("Select a supported task and an existing target with at least one feature")
    y = frame[target]
    if y.isna().any() or y.astype(str).str.strip().eq("").any():
        raise ValueError("Missing target values are not supported")
    if task == "regression":
        y = pd.to_numeric(y, errors="raise").astype(float)
        if not np.isfinite(y).all() or y.nunique() < 2:
            raise ValueError("Regression target must be finite and nonconstant")
    else:
        y = y.astype(str)
        counts = y.value_counts()
        if not 2 <= len(counts) <= 20 or counts.min() < 10:
            raise ValueError("Classification requires 2-20 classes with at least 10 rows each")
    x = frame.drop(columns=[target])
    if x.isna().all().any():
        raise ValueError("Remove entirely empty feature columns")
    return x, y


def row_groups(x):
    # Canonicalize numeric-like values so 1 and 1.0 never cross split boundaries.
    # Conservative grouping may join distinct numeric-looking categories; it cannot improve test leakage.
    def canonical(value):
        if pd.isna(value):
            return "missing:"
        try:
            number = float(value)
            if math.isfinite(number):
                return "number:" + (0.0 if number == 0 else number).hex()
        except (ValueError, TypeError, OverflowError):
            pass
        return "string:" + str(value)
    return pd.util.hash_pandas_object(x.map(canonical), index=False).to_numpy()


class FoldEncoder(BaseEstimator, TransformerMixin):
    """Infer feature types and fit preprocessing only within each training fold."""

    def fit(self, x, y=None):
        self.feature_names_in_ = np.asarray(x.columns, dtype=object)
        self.numeric_ = []
        self.categorical_ = []
        for col in x:
            observed = x[col].dropna()
            number = pd.to_numeric(observed, errors="coerce")
            if len(observed) and number.notna().all() and np.isfinite(number.astype(float)).all():
                self.numeric_.append(col)
            else:
                self.categorical_.append(col)
        transformers = []
        if self.numeric_:
            transformers.append(("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler())]), self.numeric_))
        if self.categorical_:
            transformers.append(("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True)),
                ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=64, sparse_output=True))
            ]), self.categorical_))
        self.encoder_ = ColumnTransformer(transformers, sparse_threshold=1.0)
        self.encoder_.fit(self._convert(x))
        return self

    def _convert(self, x):
        if list(x.columns) != list(self.feature_names_in_):
            raise ValueError("Prediction feature columns or order differ from training schema")
        result = x.copy()
        for col in self.numeric_:
            result[col] = pd.to_numeric(result[col], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
        for col in self.categorical_:
            result[col] = result[col].astype(object).where(result[col].notna(), np.nan)
        return result

    def transform(self, x):
        return self.encoder_.transform(self._convert(x))


def candidate(task, name):
    if task not in TASKS:
        raise ValueError("Unsupported task")
    if name == "dummy":
        model = DummyClassifier(strategy="most_frequent") if task == "classification" else DummyRegressor(strategy="mean")
    elif name in ("linear", "linear_reg1", "linear_reg2"):
        value = {"linear": 1.0, "linear_reg1": 0.1, "linear_reg2": 10.0}[name]
        model = (LogisticRegression(C=value, max_iter=1500, random_state=SEED)
                 if task == "classification" else Ridge(alpha=value, solver="lsqr"))
    elif name in ("forest", "forest_depth4", "forest_depth10"):
        depth = {"forest": None, "forest_depth4": 4, "forest_depth10": 10}[name]
        cls = RandomForestClassifier if task == "classification" else RandomForestRegressor
        model = cls(n_estimators=60, max_depth=depth, random_state=SEED, n_jobs=1)
    elif name in ("extra", "extra_depth6", "extra_depth14"):
        depth = {"extra": None, "extra_depth6": 6, "extra_depth14": 14}[name]
        cls = ExtraTreesClassifier if task == "classification" else ExtraTreesRegressor
        model = cls(n_estimators=60, max_depth=depth, random_state=SEED, n_jobs=1)
    else:
        raise ValueError("Candidate is not allowlisted")
    return Pipeline([("encode", FoldEncoder()), ("model", model)])


@dataclass(frozen=True)
class Plan:
    task: str
    metric: str
    search_rounds: int = 2
    preferred_family: str = "linear"
    origin: str = "deterministic"

    def __post_init__(self):
        if self.task not in TASKS or self.metric not in METRICS[self.task]:
            raise ValueError("Invalid task/metric")
        if type(self.search_rounds) is not int or self.search_rounds not in (1, 2):
            raise ValueError("Search budget must be one or two rounds")
        if self.preferred_family not in FAMILIES:
            raise ValueError("Invalid preferred family")
        if self.origin not in ("deterministic", "local_llm"):
            raise ValueError("Invalid plan origin")

    def as_dict(self):
        return dict(task=self.task, metric=self.metric, search_rounds=self.search_rounds,
                    preferred_family=self.preferred_family, origin=self.origin)


def combine_entity_groups(x: pd.DataFrame, entity_values) -> np.ndarray:
    """Union exact-feature duplicates with explicitly supplied entity IDs."""
    count = len(x)
    parent = list(range(count))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a
    seen_features = {}
    seen_entities = {}
    for i, (feature, entity) in enumerate(zip(row_groups(x), entity_values)):
        first = seen_features.setdefault(int(feature), i)
        union(i, first)
        first = seen_entities.setdefault(str(entity), i)
        union(i, first)
    return np.asarray([find(i) for i in range(count)], dtype=np.int64)


def evaluation_inputs(data, target, task, external_data=None, group_column=None):
    x, y = prepare(data, target, task)
    external = prepare(external_data, target, task) if external_data is not None else None
    groups = None
    if group_column is not None:
        if group_column not in x or x.shape[1] < 2:
            raise ValueError("Group column must exist and leave at least one model feature")
        ids = x[group_column]
        if ids.isna().any() or ids.astype(str).str.strip().eq("").any():
            raise ValueError("Entity group IDs must not be missing")
        x = x.drop(columns=[group_column])
        groups = combine_entity_groups(x, ids)
        if external is not None:
            xt, yt = external
            if group_column not in xt:
                raise ValueError("External test is missing the declared group column")
            test_ids = xt[group_column]
            if test_ids.isna().any() or test_ids.astype(str).str.strip().eq("").any():
                raise ValueError("External entity IDs must not be missing")
            if set(ids.astype(str)).intersection(set(test_ids.astype(str))):
                raise ValueError("External test contains entities already present in development data")
            external = xt.drop(columns=[group_column]), yt
    return x, y, external, groups


def split_data(x, y, task, external=None, groups=None):
    groups = row_groups(x) if groups is None else np.asarray(groups)
    if len(groups) != len(x) or len(np.unique(groups)) < 4:
        raise ValueError("At least four distinct evaluation groups are required")
    if external is not None:
        xt, yt = external
        if list(xt.columns) != list(x.columns):
            raise ValueError("External evaluation feature schema differs")
        if np.intersect1d(row_groups(x), row_groups(xt)).size:
            raise ValueError("External evaluation overlaps development feature rows")
        if task == "classification" and set(yt) != set(y):
            raise ValueError("External evaluation must contain the same known classes")
        return x, xt, y, yt, groups, "external"
    for offset in range(20):
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED + offset).split(x, y, groups))
        if task == "classification":
            if set(y.iloc[a]) != set(y) or set(y.iloc[b]) != set(y):
                continue
        return x.iloc[a], x.iloc[b], y.iloc[a], y.iloc[b], groups[a], "internal"
    raise ValueError("Could not create nonoverlapping class-complete holdout")


def review_data(x, y, groups, task):
    notes = []
    if len(np.unique(groups)) < len(groups):
        notes.append("Duplicate feature rows and any declared entities are grouped across training and validation boundaries.")
    for name in x:
        direct_match = x[name].astype(str).equals(y.astype(str))
        a = pd.to_numeric(x[name], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
        numeric_match = np.isfinite(a).all() and np.isfinite(b).all() and np.array_equal(a, b)
        if direct_match or numeric_match:
            raise ValueError("A feature exactly duplicates the training target: " + str(name))
        if name.casefold() in {"id", "index", "record_id", "patient_id", "timestamp", "date"}:
            notes.append("Review possible identifier/time column: " + str(name))
        if x[name].isna().mean() > .4:
            notes.append("Feature has >40% missing training values: " + str(name))
        if x[name].nunique() > .95 * len(x) and not pd.to_numeric(x[name].dropna(), errors="coerce").notna().all():
            notes.append("High-cardinality nonnumeric feature: " + str(name))
    if task == "classification" and y.value_counts().max() / len(y) > .8:
        notes.append("Class imbalance exceeds 80%; inspect macro F1 and per-class results.")
    notes.append("Exact duplicates are controlled; semantic leakage, related entities and time dependence still require domain review.")
    return notes


def score_mean(values, task):
    return float(np.mean(values)) if task == "classification" else float(-np.mean(values))


def run_experiment(data: bytes, target: str, plan: Plan, *, external_data=None, provenance=None, progress=None, group_column=None):
    x, y, external, all_groups = evaluation_inputs(data, target, plan.task, external_data, group_column)
    xtr, xte, ytr, yte, groups, split_kind = split_data(x, y, plan.task, external, all_groups)
    notes = review_data(xtr, ytr, groups, plan.task)
    cv = (StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
          if plan.task == "classification" else GroupKFold(n_splits=3, shuffle=True, random_state=SEED))
    splits = list(cv.split(xtr, ytr, groups))
    for a, b in splits:
        if np.intersect1d(groups[a], groups[b]).size:
            raise RuntimeError("Cross-validation group overlap")
        if plan.task == "classification" and (set(ytr.iloc[a]) != set(ytr) or set(ytr.iloc[b]) != set(ytr)):
            raise ValueError("Cannot build three class-complete training folds")
    scores = {}
    deadline = time.monotonic() + 300
    def evaluate(name, round_no):
        if time.monotonic() > deadline:
            raise RuntimeError("Five-minute CV search budget exhausted between candidates")
        if progress:
            progress(f"Training {name} (round {round_no})")
        values = cross_val_score(candidate(plan.task, name), xtr, ytr, cv=splits,
                                 scoring=METRICS[plan.task][plan.metric], error_score="raise", n_jobs=1)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite CV scores")
        scores[name] = {"round": round_no, "mean": score_mean(values, plan.task),
                        "std": float(np.std(values)), "folds": [score_mean([v], plan.task) for v in values]}
    order = ["dummy", plan.preferred_family] + [name for name in FAMILIES if name != plan.preferred_family]
    for name in order:
        evaluate(name, 1)
    best = lambda names: (max(names, key=lambda n: scores[n]["mean"]) if plan.task == "classification"
                          else min(names, key=lambda n: scores[n]["mean"]))
    if plan.search_rounds == 2:
        family = best(order[1:])
        for name in REFINEMENTS[family]:
            evaluate(name, 2)
    selected = best(list(scores))
    if time.monotonic() > deadline:
        raise RuntimeError("Five-minute CV search budget exhausted before final fit")
    # Selection is frozen before accessing held-out labels for the final metrics.
    model = candidate(plan.task, selected).fit(xtr, ytr)
    pred = model.predict(xte)
    if plan.task == "classification":
        metrics = {"accuracy": float(accuracy_score(yte, pred)),
                   "macro_f1": float(f1_score(yte, pred, average="macro", zero_division=0))}
        per_class = {str(k): int(v) for k, v in yte.value_counts().to_dict().items()}
        labels = sorted(set(ytr))
        detail = {"labels": labels, "confusion_matrix": confusion_matrix(yte, pred, labels=labels).tolist(),
                  "per_class": classification_report(yte, pred, labels=labels, output_dict=True, zero_division=0)}
    else:
        metrics = {"mae": float(mean_absolute_error(yte, pred)), "rmse": float(root_mean_squared_error(yte, pred)),
                   "r2": float(r2_score(yte, pred))}
        per_class = None
        detail = {"absolute_error_quantiles": {str(q): float(np.quantile(np.abs(np.asarray(yte)-pred), q)) for q in (.5,.9,.95)}}
    if not all(math.isfinite(v) for v in metrics.values()):
        raise ValueError("Nonfinite held-out metrics")
    gap = metrics[plan.metric] - scores[selected]["mean"]
    if (plan.task == "classification" and gap < -.10) or (plan.task == "regression" and gap > .25 * max(scores[selected]["mean"], 1e-9)):
        notes.append("Held-out error/performance differs materially from training CV; investigate generalization.")
    if selected == "dummy":
        notes.append("No candidate beat the baseline by the selection metric; do not claim model improvement.")
    return model, {
        "schema_version": 2, "engine_revision": "2.1", "seed": SEED, "plan": plan.as_dict(), "target": target,
        "data_sha256": sha256(data), "external_sha256": sha256(external_data) if external_data is not None else None,
        "provenance": provenance or {"source": "user-uploaded; user responsible for rights"},
        "feature_names": list(x.columns), "train_rows": len(xtr), "test_rows": len(xte),
        "evaluation": split_kind, "group_column": group_column, "split_protocol": "entity-and-duplicate-group" if group_column else "duplicate-group",
        "cv_folds": 3, "candidate_scores": scores, "selected_model": selected,
        "held_out_metrics": metrics, "held_out_class_counts": per_class, "held_out_detail": detail, "review": notes,
        "cv_improvement_over_dummy": (scores[selected]["mean"]-scores["dummy"]["mean"] if plan.task=="classification" else scores["dummy"]["mean"]-scores[selected]["mean"]),
        "limitations": ["Repeated use of an internal holdout during development is not independent final validation.",
                        "External evaluation is independent only if it was genuinely untouched and representative.",
                        "Supports bounded tabular classification/regression with optional explicit entity groups; not arbitrary scientific tasks or time-series validation.",
                        "No accuracy or improvement guarantee. Model selection uses training CV only."],
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__, "joblib": joblib.__version__}}


def read_bounded(path: Path) -> bytes:
    with path.open("rb") as handle:
        data = handle.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Input exceeds 8 MB")
    return data


def markdown_report(report):
    import html
    import re
    def esc(value):
        text = html.escape(str(value).replace("\r", " ").replace("\n", " "), quote=False)
        return re.sub(r"([\\`*_{}\[\]()#+.!|~-])", r"\\\1", text)
    lines = ["# AI Scientist research report", "",
             "- Goal: " + esc(report.get("research_goal", "Not provided")),
             "- Dataset: " + esc(report["provenance"]["source"]),
             "- Task: " + esc(report["plan"]["task"]),
             "- Selection metric: " + esc(report["plan"]["metric"]),
             "- Plan origin: " + esc(report["plan"]["origin"]),
             "- Data SHA-256: " + report["data_sha256"],
             "- Evaluation: " + esc(report["evaluation"]),
             "- Evaluation status: " + esc(report.get("evaluation_status", "legacy")),
             "- Evaluation caveat: " + esc(report.get("evaluation_warning", "Independent validation not verified.")),
             f"- Training / test rows: {report['train_rows']} / {report['test_rows']}",
             "- Selected model: " + esc(report["selected_model"]), "",
             "## Training CV", "", "| Candidate | Round | Mean | SD |", "|---|---:|---:|---:|"]
    for name, values in report["candidate_scores"].items():
        lines.append(f"| {esc(name)} | {values['round']} | {values['mean']:.4f} | {values['std']:.4f} |")
    lines += ["", "## Held-out results", ""]
    lines += [f"- {esc(k)}: {v:.4f}" for k, v in report["held_out_metrics"].items()]
    lines += ["", "## Data provenance", ""]
    lines += ["- " + esc(k) + ": " + esc(v) for k, v in report["provenance"].items()]
    if report.get("external_provenance"):
        lines += ["", "## External evaluation provenance", ""]
        lines += ["- " + esc(k) + ": " + esc(v) for k, v in report["external_provenance"].items()]
    lines += ["", "## Review and limitations", ""]
    if report.get("review_agent"):
        lines.append("- Advisory action: " + esc(report["review_agent"].get("action", "")))
        lines.append("- Advice: " + esc(report["review_agent"].get("reason", "")))
    lines += ["- " + esc(value) for value in report["review"] + report["limitations"]]
    return "\n".join(lines) + "\n"


def export_run(model, report, root: Path):
    root.mkdir(parents=True, exist_ok=True)
    destination = root / uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=root) as staging:
        stage = Path(staging) / "run"
        stage.mkdir()
        artifact = stage / "model.joblib"
        joblib.dump(model, artifact, compress=3)
        with artifact.open("rb") as handle:
            model_digest = hashlib.file_digest(handle, "sha256").hexdigest()
        source_root = Path(__file__).resolve().parent
        source_digests = {name: sha256((source_root / name).read_bytes()) for name in
                          ("scientist_core.py", "scientist_agent.py", "scientist_registry.py", "scientist_app.py")}
        report = dict(report, model_sha256=model_digest, source_digests_at_export=source_digests,
                      model_warning="Python joblib/pickle can execute code. Load only locally generated, trusted artifacts.")
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        (stage / "report.md").write_text(markdown_report(report), encoding="utf-8")
        manifest = {"run_id": destination.name, "integrity_only": True, "sha256": {
            "model.joblib": model_digest, "report.json": sha256((stage / "report.json").read_bytes()),
            "report.md": sha256((stage / "report.md").read_bytes())}}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        stage.rename(destination)
    return destination, report


def predict_csv(model, data: bytes, feature_names):
    x = read_table(data)
    if list(x.columns) != list(feature_names):
        raise ValueError("Prediction CSV must contain exactly the training feature columns in order")
    values = model.predict(x)
    # Prevent spreadsheet formula interpretation of untrusted string class labels.
    safe = [("'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@", "\t", "\r")) else v)
            for v in values]
    return table_bytes(pd.DataFrame({"prediction": safe}))
