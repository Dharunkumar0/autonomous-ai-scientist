import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from csv_dashboard import show_csv_experiment

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results.json"

st.set_page_config(page_title="Autonomous AI Scientist", layout="wide")
st.title("Autonomous AI Scientist")
st.caption("Local experiments - bounded prototype, not an LLM agent")
show_csv_experiment()
st.divider()
st.subheader("Built-in Iris baseline")

st.info("Run the fixed experiment and inspect its results. No paid API or cloud is used.")
if st.button("Run Iris baseline"):
    try:
        run = subprocess.run([sys.executable, str(ROOT / "baseline.py")], cwd=ROOT, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        st.error(f"Run failed: {error}")
        st.stop()
    if run.returncode != 0:
        st.error(run.stderr or "Run failed")
        st.stop()
    st.success("Run complete; results.json updated.")
if not RESULTS.exists():
    st.warning("No results yet. Run the baseline first.")
    st.stop()
try:
    report = json.loads(RESULTS.read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError) as error:
    st.error(f"Could not read results: {error}")
    st.stop()
st.subheader("Selected model and held-out evaluation")
st.metric("Selected model", report["selected_model"])
metrics = st.columns(2)
metrics[0].metric("Test accuracy", round(report["test_accuracy"], 4))
metrics[1].metric("Macro F1", round(report["test_macro_f1"], 4))
st.subheader("Training-only cross-validation")
cv = pd.DataFrame({"accuracy": report["cv_accuracy"]})
st.bar_chart(cv)
st.dataframe(cv)
st.subheader("Held-out confusion matrix")
st.caption("Rows = true class; columns = predicted class")
st.dataframe(pd.DataFrame(report["confusion_matrix"], index=report["classes"], columns=report["classes"]))
st.subheader("Protocol and limitations")
st.write(report["protocol"])
st.warning(report["limitation"])
with st.expander("Raw results"):
    st.json(report)