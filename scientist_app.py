"""Streamlit research workbench. Launch locally: py -3.12 -m streamlit run scientist_app.py --server.address 127.0.0.1"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from scientist_agent import CATALOG, discover, research
from scientist_core import MAX_BYTES, markdown_report, predict_csv, read_table, sha256
from scientist_registry import list_runs, load_trusted_run, verified_model_file

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="AI Scientist | Research Workbench", page_icon="🧪", layout="wide")
st.title("Autonomous AI Scientist")
st.caption("Local research workbench · bounded tabular ML · private model inference")
st.info("Goal → data → validated plan → training-only search → held-out evaluation → model export. "
        "No cloud model API or automatic execution of generated code.")

def prediction_panel(model, report, run_id):
    st.subheader("Make predictions")
    st.caption("Upload an unlabelled CSV with exactly these feature columns, in order:")
    st.code(", ".join(report["feature_names"]))
    prediction = st.file_uploader("Prediction CSV (8 MB max)", type=["csv"], key="predict_" + run_id)
    key = "prediction_result_" + run_id
    if prediction is None:
        st.session_state.pop(key, None)
        return
    try:
        if prediction.size > MAX_BYTES:
            raise ValueError("Prediction file exceeds 8 MB")
        raw = prediction.getvalue()
        signature = sha256(raw)
        existing = st.session_state.get(key)
        if existing is not None and existing[0] != signature:
            st.session_state.pop(key, None)
        if st.button("Predict", key="predict_button_" + run_id):
            st.session_state[key] = (signature, predict_csv(model, raw, report["feature_names"]))
        if key in st.session_state:
            output = st.session_state[key][1]
            st.dataframe(pd.read_csv(__import__("io").BytesIO(output)), width="stretch")
            st.download_button("Download predictions", output, file_name="predictions.csv", mime="text/csv")
    except ValueError as exc:
        st.session_state.pop(key, None)
        st.error(str(exc))


def history_panel():
    root = ROOT / "research_runs"
    runs = list_runs(root)
    st.header("Research ledger")
    st.caption("Saved evidence remains available across dashboard sessions.")
    if not runs:
        st.info("No research runs have been saved.")
        return
    rows = []
    for run_id, report in runs:
        metric = report["plan"].get("metric")
        rows.append({"run": run_id[:10], "dataset": report.get("provenance", {}).get("source", "Unknown"),
                     "task": report["plan"].get("task"), "model": report.get("selected_model"),
                     "evaluation": report.get("evaluation_status", report.get("evaluation")),
                     "metric": metric, "value": report["held_out_metrics"].get(metric)})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.warning("Metrics from different datasets, tasks or split protocols are not directly comparable.")
    reports = dict(runs)
    chosen = st.selectbox("Inspect saved run", list(reports),
                          format_func=lambda run_id: run_id[:10] + " · " + reports[run_id].get("provenance", {}).get("source", "Unknown"))
    report = reports[chosen]
    st.json(report, expanded=False)
    st.download_button("Download saved report (JSON)", json.dumps(report, indent=2),
                       file_name="research_report_" + chosen[:10] + ".json", mime="application/json")
    st.download_button("Download report (Markdown)", markdown_report(report),
                       file_name="research_report_" + chosen[:10] + ".md", mime="text/markdown")
    try:
        path, _ = verified_model_file(root, chosen)
        st.success("Saved model SHA-256 verified.")
        st.download_button("Download verified model", path.read_bytes(), file_name="model_" + chosen[:10] + ".joblib")
        trusted = st.checkbox("I trust this model was generated locally and has not been tampered with.", key="trust_" + chosen)
        if not trusted:
            st.session_state.pop("history_loaded_model", None)
        elif st.button("Load local model for predictions"):
            st.session_state["history_loaded_model"] = (chosen, load_trusted_run(root, chosen, trusted=True)[0])
        loaded = st.session_state.get("history_loaded_model")
        if trusted and loaded is not None and loaded[0] == chosen:
            prediction_panel(loaded[1], report, chosen)
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(str(exc))


workspace = st.sidebar.radio("Workspace", ["New experiment", "Run history"])
if workspace == "Run history":
    history_panel()
    st.stop()

with st.sidebar:
    st.header("Experiment setup")
    mode = st.radio("Data source", ["Verified public catalog", "Upload CSV"])
    goal = st.text_area("Research goal", "Classify car acceptability using car attributes", max_chars=500)
    use_llm = st.checkbox("Use local Qwen planning and review", value=True)
    if mode == "Verified public catalog":
        matches = discover(goal) if goal.strip() else []
        options = ["auto", *CATALOG]
        dataset = st.selectbox("Dataset", options, format_func=lambda v: "Auto-match goal" if v == "auto" else CATALOG[v].title)
        if matches:
            st.caption("Matches: " + ", ".join(x.title for x in matches))
        data = None
        task = target = group_column = None
        st.caption("Public catalog downloads use UCI only. Published external test splits are used where available. No uploaded data leaves your laptop.")
    else:
        dataset = "auto"
        task = st.selectbox("Prediction task", ["classification", "regression"])
        uploaded = st.file_uploader("Labelled CSV (8 MB max)", type=["csv"], key="development")
        data = None
        target = group_column = None
        if uploaded is not None:
            try:
                if uploaded.size > MAX_BYTES:
                    raise ValueError("File exceeds 8 MB limit")
                data = uploaded.getvalue()
                frame = read_table(data, min_rows=50)
                target = st.selectbox("Target column", list(frame.columns), index=len(frame.columns)-1)
                group_column = st.selectbox("Optional entity ID column (excluded from training)",
                    [None, *[c for c in frame.columns if c != target]], format_func=lambda v: "None - independent rows" if v is None else v)
                st.caption(f"{len(frame):,} rows · {len(frame.columns)-1} features")
            except (ValueError, OSError) as exc:
                data = None
                st.error(str(exc))
    external_file = st.file_uploader("Optional untouched labelled external test CSV", type=["csv"], key="external")
    external = None
    external_valid = True
    if external_file is not None:
        if external_file.size > MAX_BYTES:
            st.error("External test exceeds 8 MB")
            external_valid = False
        else:
            external = external_file.getvalue()
    acknowledgement = ("Entity IDs correctly identify dependent rows; no additional hidden groups or time ordering. I have rights to use these data." if group_column else "Rows are independent (no hidden groups or time ordering). I have rights to use these data.")
    acknowledged = st.checkbox(acknowledgement)
    allow_reuse = st.checkbox("Permit repeated external evaluation (reproducibility only)", value=False)
    start = st.button("Run research experiment", type="primary", width="stretch",
                      disabled=not acknowledged or not external_valid or not goal.strip() or (mode == "Upload CSV" and data is None))

signature = (mode, goal, dataset, task, target, group_column, use_llm, sha256(data) if data else None,
             sha256(external) if external else None, acknowledged, external_valid, allow_reuse)
if st.session_state.get("research_signature") != signature:
    st.session_state.pop("research_result", None)
    st.session_state["research_signature"] = signature

if start:
    st.session_state.pop("research_result", None)
    messages = []
    with st.status("Research agents running", expanded=True) as status:
        def progress(message):
            messages.append(message)
            st.text(message)
        try:
            model, report, directory = research(goal, data=data, target=target, task=task, dataset=dataset,
                external=external, use_llm=use_llm, output_root=ROOT / "research_runs", progress=progress,
                allow_external_reuse=allow_reuse, group_column=group_column)
            st.session_state["research_result"] = (model, report, directory)
            status.update(label="Research run saved", state="complete")
        except (ValueError, OSError, RuntimeError) as exc:
            status.update(label="Experiment stopped safely", state="error")
            st.error(str(exc))

result = st.session_state.get("research_result")
if result is None:
    st.subheader("Research workflow")
    st.write("Select a verified catalog dataset or upload your own labelled CSV. The local planning agent "
             "proposes a constrained experiment, the training agent compares algorithms, and the review agent "
             "checks the evidence without modifying the model based on test scores.")
    st.warning("For a meaningful final result, use an untouched external test dataset. An internal holdout "
               "is useful for development but loses independence when repeatedly consulted.")
    st.stop()

model, report, directory = result
st.success("Run complete and exported to a new local run directory.")
st.caption(f"Run ID: {directory.name} · {report['provenance']['source']} · {report['evaluation']} evaluation")
st.info(report.get("evaluation_status", "legacy evaluation"))
st.caption(report.get("evaluation_warning", "Independent validation not verified."))
a, b, c = st.columns(3)
a.metric("Selected model", report["selected_model"])
b.metric("Training rows", report["train_rows"])
c.metric("Evaluation rows", report["test_rows"])
columns = st.columns(len(report["held_out_metrics"]))
for column, (name, value) in zip(columns, report["held_out_metrics"].items()):
    column.metric(name.replace("_", " ").title(), f"{value:.4f}")
st.subheader("Training-only candidate search")
table = pd.DataFrame.from_dict(report["candidate_scores"], orient="index")
st.dataframe(table[["round", "mean", "std"]], width="stretch")
st.bar_chart(table["mean"])
st.caption("Higher is better for accuracy/F1; lower is better for MAE/RMSE.")
with st.expander("Validated research plan and provenance"):
    st.json(report["plan"])
    st.json(report["provenance"])
    st.json(report["local_llm"])
with st.expander("Detailed held-out diagnostics"):
    st.json(report["held_out_detail"])
st.subheader("Review and limitations")
for note in report["review"]:
    st.write("• " + note)
st.write("Advisory next action:", report["review_agent"]["action"])
st.write(report["review_agent"].get("reason", report["review_agent"].get("status", "")))
for note in report["limitations"]:
    st.warning(note)
st.subheader("Export")
left, right = st.columns(2)
left.download_button("Download research report (JSON)", json.dumps(report, indent=2),
                     file_name="research_report.json", mime="application/json")
right.download_button("Download trained model (joblib)", (directory / "model.joblib").read_bytes(),
                      file_name="model.joblib", mime="application/octet-stream")
st.download_button("Download research report (Markdown)", (directory / "report.md").read_bytes(),
                   file_name="research_report.md", mime="text/markdown")
st.caption("Load joblib models only when locally generated and trusted. Untrusted models can execute code.")
prediction_panel(model, report, directory.name)
