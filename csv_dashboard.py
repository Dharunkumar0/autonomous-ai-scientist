"""Local dashboard component for bounded CSV classification."""
import hashlib
import json
import re
import string
import subprocess
import sys
import tempfile
from pathlib import Path, PureWindowsPath

import streamlit as st

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 5_000_000
SCRIPTS = {"baseline": "tabular_experiment.py", "adaptive": "adaptive_search.py"}
MODE_LABELS = {"baseline": "Baseline", "adaptive": "Adaptive search (two rounds)"}


def clear_result():
    st.session_state.pop("csv_result", None)


def run_csv(data, target, name, mode="baseline"):
    if mode not in SCRIPTS:
        raise ValueError("Unknown CSV experiment mode")
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        source = folder / "input.csv"
        output = folder / "result.json"
        source.write_bytes(data)
        cmd = [
            sys.executable, str(ROOT / SCRIPTS[mode]), str(source),
            "--target", target, "--output", str(output),
        ]
        run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
        if run.returncode != 0:
            raise ValueError(run.stderr.strip() or "Experiment failed")
        raw = output.read_text(encoding="utf-8")
        report = json.loads(raw)
        report["dataset"] = PureWindowsPath(name).name
        report["input_sha256"] = hashlib.sha256(data).hexdigest()

        return json.dumps(report, indent=2, allow_nan=False)


def cv_rows(means):
    return [
        {"Candidate": name, "Mean training CV accuracy": f"{mean:.4f}"}
        for name, mean in means.items()
    ]


def cv_rounds(report, mode):
    if mode == "baseline":
        return [("Round 1 — baseline", report["cv_accuracy_mean"])]
    scores = report["cv_scores"]
    refinements = report["refinements"]
    initial = {name: score["mean"] for name, score in scores.items() if name not in refinements}
    refined = {name: scores[name]["mean"] for name in refinements}
    return [
        ("Round 1 — initial candidates", initial),
        (f"Round 2 — refinements of {report['refined_family']}", refined),
    ]


def markdown_text(value):
    """Keep data on one line and prevent Markdown, HTML and table syntax."""
    if value is None or value == "":
        return "Unavailable"
    text = " ".join(str(value).splitlines())
    escaped = "".join(
        f"&#{ord(char)};" if char in string.punctuation and char not in ".-_" else char
        for char in text
    )
    return re.sub(r"(?<![a-zA-Z0-9])_|_(?![a-zA-Z0-9])", "&#95;", escaped)


def markdown_score(value):
    return "Unavailable" if value is None else f"{value:.4f}"


def render_markdown(report, mode):
    lines = ["# CSV classification report", "", f"- Mode: {MODE_LABELS[mode]}"]
    for label, key in (
        ("Dataset", "dataset"), ("Input SHA-256", "input_sha256"), ("Target", "target"),
        ("Seed", "seed"), ("Total rows", "rows"), ("Training rows", "train_rows"),
        ("Held-out rows", "test_rows"),
    ):
        lines.append(f"- {label}: {markdown_text(report.get(key))}")

    versions = report.get("runtime_versions")
    if versions:
        lines.extend(["", "## Runtime versions", ""])
        for key, label in (
            ("python", "Python"), ("numpy", "NumPy"), ("pandas", "pandas"),
            ("scikit-learn", "scikit-learn"),
        ):
            lines.append(f"- {label}: {markdown_text(versions.get(key))}")

    lines.extend(["", "## Mean training CV accuracy", ""])
    for title, means in cv_rounds(report, mode):
        lines.extend([f"### {markdown_text(title)}", "", "| Candidate | Mean accuracy |", "| --- | ---: |"])
        for name, mean in means.items():
            lines.append(f"| {markdown_text(name)} | {markdown_score(mean)} |")
        lines.append("")

    lines.extend([
        "## Held-out evaluation", "",
        f"- Selected model: {markdown_text(report.get('selected_model'))}",
        f"- Held-out accuracy: {markdown_score(report.get('test_accuracy'))}",
        f"- Held-out macro F1: {markdown_score(report.get('test_macro_f1'))}",
        "", "## Limitations", "",
        "Repeated use of the same holdout is not independent final validation. "
        "Reserve fresh, untouched data for final assessment.",
        "",
        "Random row splits cannot rule out leakage. For grouped observations or repeated "
        "subjects, keep groups together. For time-ordered data, train on earlier rows and "
        "evaluate on later ones.",
        "",
        "Selection by training CV accuracy can be optimistic. Adaptive search does not "
        "guarantee improvement over the baseline.",
        "",
    ])
    return "\n".join(lines)


def show_csv_experiment():
    st.header("Local CSV experiment")
    st.caption("Labelled numeric classification only. Processing is local; no external API is used.")
    st.info("Choose independent rows and a target column. Maximum 5 MB, 2,000 rows and 20 features.")
    upload = st.file_uploader("Labelled CSV", type=["csv"], key="csv_upload", on_change=clear_result)
    target = st.text_input("Target column (exact name)", key="csv_target", on_change=clear_result)
    mode = st.radio(
        "Experiment mode", options=list(SCRIPTS), format_func=MODE_LABELS.get,
        key="csv_mode", on_change=clear_result,
    )
    if st.button("Run CSV experiment"):
        clear_result()
        if upload is None or not target.strip():
            st.error("Choose a CSV and enter its target column.")
        elif upload.size > MAX_BYTES:
            st.error("CSV exceeds the 5 MB limit.")
        else:
            try:
                with st.spinner("Running the bounded experiment..."):
                    st.session_state["csv_result"] = run_csv(upload.getvalue(), target, upload.name, mode)
            except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                st.error(f"Experiment failed: {error}")
    raw = st.session_state.get("csv_result")
    if raw:
        report = json.loads(raw)
        st.success("Experiment complete. No model was saved.")
        st.metric("Selected model", report["selected_model"])
        left, right = st.columns(2)
        left.metric("Held-out accuracy", round(report["test_accuracy"], 4))
        right.metric("Held-out macro F1", round(report["test_macro_f1"], 4))
        st.write("Training-only 5-fold CV accuracy")
        for title, means in cv_rounds(report, mode):
            if mode == "adaptive":
                st.write(title)
            st.dataframe(cv_rows(means), hide_index=True)
        if mode == "adaptive":
            scores = report["cv_scores"]
            details = st.expander("Training accuracy by fold", expanded=False)
            fold_rows = []
            for name, score in scores.items():
                row = {"Candidate": name}
                for i, value in enumerate(score["folds"], 1):
                    row[f"Fold {i}"] = f"{value:.4f}"
                fold_rows.append(row)
            details.dataframe(fold_rows, hide_index=True)
        st.warning(
            "Repeated use of the same holdout is not independent final validation. "
            "Use fresh, untouched data for final assessment. The split does not detect "
            "leakage, repeated subjects or time ordering."
        )
        st.download_button("Download JSON", raw, file_name="csv_results.json", mime="application/json")
        st.download_button(
            "Download Markdown report", render_markdown(report, mode),
            file_name="csv_report.md", mime="text/markdown", on_click="ignore",
        )
