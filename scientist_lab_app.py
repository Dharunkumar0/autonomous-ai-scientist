"""Advanced local Streamlit lab. Run on port 8503; existing workbench stays unchanged."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
from scientist_agent import CATALOG
from scientist_core import MAX_BYTES, read_table, sha256, predict_csv
from scientist_lab import advanced_research, verify_lab, ROOT
from scientist_registry import list_runs, load_trusted_run
from scientist_research import dataset_search, goal_topic, goal_alignment_error

RUNS=ROOT/"research_runs"
st.set_page_config(page_title="AI Scientist | Advanced Research Lab",page_icon="🧪",layout="wide")
st.title("Autonomous AI Scientist")
st.caption("Advanced Research Lab • Version 3 • Local ML and public research evidence")
st.info("Public literature → verified data → AI hypothesis → training-only experiments → frozen model → final evaluation. No arbitrary AI-written code execution or paid API.")

def show_report(report,run_id,model=None):
    st.subheader("Research results")
    st.caption("Run "+run_id+" | "+report["provenance"]["source"])
    st.info(report["evaluation_status"]+": "+report["evaluation_warning"])
    a,b,c=st.columns(3)
    a.metric("Initial best",report["initial_best"])
    b.metric("Final selected",report["selected_model"])
    c.metric("Training CV gain",f"{report['cv_improvement_over_initial']:.4f}")
    for col,(metric,value) in zip(st.columns(len(report["held_out_metrics"])),report["held_out_metrics"].items()):
        col.metric("Holdout "+metric.upper(),f"{value:.4f}")
    st.caption(f"{report['train_rows']} development-fit / {report['test_rows']} holdout rows. No holdout feedback entered the search.")
    st.subheader("Research evidence")
    st.caption("Crossref search: "+report["paper_search_status"]+". Titles and available abstracts only, not full-text review.")
    for paper in report["papers"]:
        st.text(f"{paper['id']} | {paper['title']} ({paper['year']})")
        st.link_button("Open "+paper["id"]+" DOI",paper["url"])
        st.caption("Abstract available: "+str(paper["abstract_available"])+" | Explicit method mentions: "+(", ".join(paper.get("abstract_method_mentions",[])) or "none identified"))
    if not report["papers"]: st.warning("No literature evidence retrieved; hypotheses are exploratory.")
    st.subheader("Hypothesis and experiment ledger")
    st.dataframe(pd.DataFrame(report["hypotheses"]),hide_index=True,width="stretch")
    st.caption("Source considered is a relevance suggestion, not a verified claim that a paper proves the hypothesis.")
    st.write("Stopping condition:",report["stop_reason"])
    scores=pd.DataFrame.from_dict(report["candidate_scores"],orient="index")
    st.dataframe(scores[["round","mean","std"]],width="stretch")
    st.bar_chart(scores["mean"])
    st.caption("Higher is better for accuracy and macro F1; lower for MAE and RMSE.")
    st.subheader("Reviewer")
    st.write(report["review_agent"]["action"],report["review_agent"]["reason"])
    for note in report["review"]+report["limitations"]: st.warning(note)
    with st.expander("Provenance, planning, local AI and diagnostics"):
        st.json(report,expanded=False)
    try:
        artifact,verified,recipe=verify_lab(RUNS,run_id)
        st.success("Report, model and generated recipe hashes verified.")
        st.download_button("Research report (JSON)",(artifact.parent/"report.json").read_bytes(),file_name="research_report.json")
        st.download_button("Research report (Markdown)",(artifact.parent/"report.md").read_bytes(),file_name="research_report.md")
        st.download_button("Download trained model",artifact.read_bytes(),file_name="model.joblib")
        st.download_button("Download generated Python experiment recipe",recipe.read_bytes(),file_name="experiment.py")
        st.caption("Recipe refits the frozen candidate; v3.1 defaults to the recorded training partition without re-scoring holdout. Earlier v3.0 recipes fit all development rows.")
        if model is None:
            trusted=st.checkbox("I trust this locally generated model and its source",key="trust_"+run_id)
            if not trusted: st.session_state.pop("lab_loaded",None)
            if trusted and st.button("Load trusted model",key="load_"+run_id):
                st.session_state["lab_loaded"]=(run_id,load_trusted_run(RUNS,run_id,trusted=True)[0])
            loaded=st.session_state.get("lab_loaded")
            if trusted and loaded and loaded[0]==run_id: model=loaded[1]
        if model is not None:
            st.subheader("Make new predictions")
            st.code(", ".join(verified["feature_names"]))
            uploaded=st.file_uploader("Unlabelled prediction CSV",type=["csv"],key="pred_"+run_id)
            key="pred_result_"+run_id
            if uploaded is None or uploaded.size>MAX_BYTES:
                st.session_state.pop(key,None)
            else:
                raw=uploaded.getvalue()
                signature=sha256(raw)
                prior=st.session_state.get(key)
                if prior and prior[0]!=signature: st.session_state.pop(key,None)
                if st.button("Predict",key="predict_"+run_id):
                    st.session_state[key]=(signature,predict_csv(model,raw,verified["feature_names"]))
                if key in st.session_state:
                    st.download_button("Download predictions",st.session_state[key][1],file_name="predictions.csv")
    except (OSError,ValueError,RuntimeError) as exc:
        st.error(str(exc))

section=st.sidebar.radio("Workspace",["New research","Advanced run history"])
if section=="Advanced run history":
    records=[(i,r) for i,r in list_runs(RUNS) if r.get("engine_revision") in ("3.0","3.1")]
    if not records:
        st.info("No advanced runs saved yet.")
    else:
        options=dict(records)
        selected=st.selectbox("Saved experiments",list(options),format_func=lambda i:i[:10]+" | "+options[i]["provenance"]["source"])
        show_report(options[selected],selected)
    st.stop()

goal=st.text_area("Describe your research goal","Classify ionosphere radar returns using tabular measurements",max_chars=500)
st.caption("The goal and uploaded records stay local. Only the separate public search keywords below are sent to research APIs.")
mode=st.sidebar.radio("Dataset source",["Discover from UCI","Verified five-dataset catalog","Upload CSV"])
task=st.sidebar.selectbox("Task",["classification","regression"])
data=target=group=uci_id=dataset_keywords=external=None
dataset="auto"
valid=True
public_consent=st.checkbox("I confirm the search keywords contain no personal, confidential or proprietary information")
if mode=="Discover from UCI":
    keywords=st.text_input("Public UCI dataset name keywords","ionosphere",max_chars=100)
    dataset_keywords=keywords.strip() or None
    if st.session_state.get("dataset_search_key")!=dataset_keywords:
        st.session_state.pop("dataset_matches",None)
        st.session_state["dataset_search_key"]=dataset_keywords
    if st.button("Discover datasets",disabled=not(public_consent and dataset_keywords)):
        try:
            st.session_state["dataset_matches"]=dataset_search(dataset_keywords)
        except (ValueError,OSError,RuntimeError) as exc:
            st.session_state.pop("dataset_matches",None)
            st.error(str(exc))
    matches=st.session_state.get("dataset_matches",[])
    if matches:
        by_id={m["id"]:m["name"] for m in matches}
        uci_id=st.selectbox("Select discovered dataset",list(by_id),index=0 if len(by_id)==1 else None,placeholder="Choose the dataset for your goal",format_func=lambda i:f"UCI #{i} | {by_id[i]}")
        if uci_id is not None:
            issue=goal_alignment_error(goal,by_id[uci_id])
            st.caption("Selected dataset: "+by_id[uci_id])
            if issue: st.error(issue)
    else:
        st.caption("Search first, then select the dataset that matches your goal.")
    valid=bool(dataset_keywords and public_consent and uci_id is not None and not goal_alignment_error(goal,by_id[uci_id]))
elif mode=="Verified five-dataset catalog":
    hint=goal_topic(goal)
    options=list(CATALOG)
    dataset=st.selectbox("Known dataset",options,index=options.index(hint) if hint in CATALOG else None,
                         placeholder="Choose a dataset that matches your goal",format_func=lambda k:CATALOG[k].title)
    valid=dataset is not None
    if valid:
        spec=CATALOG[dataset]
        task=spec.task
        st.caption(f"Selected dataset: {spec.title} | Actual target: {spec.target} | Task: {spec.task}")
        issue=goal_alignment_error(goal,spec.title)
        if issue:
            st.error(issue)
            valid=False
    st.caption("The catalog uses publisher-defined test splits when available.")
else:
    up=st.file_uploader("Labelled development CSV",type=["csv"])
    valid=False
    if up is not None:
        try:
            if up.size>MAX_BYTES: raise ValueError("CSV exceeds 8 MB")
            data=up.getvalue()
            frame=read_table(data,min_rows=50)
            target=st.selectbox("Target column",list(frame.columns),index=len(frame.columns)-1)
            group=st.selectbox("Optional entity ID column (not a predictor)",[None,*[c for c in frame if c!=target]])
            st.caption(f"{len(frame):,} rows | {len(frame.columns)-1} non-target columns")
            valid=True
        except (ValueError,OSError) as exc: st.error(str(exc))
papers_on=st.checkbox("Search scholarly literature (Crossref)",value=True)
paper_keywords=st.text_input("Public paper search keywords","ionosphere radar signal classification machine learning",max_chars=100) if papers_on else None
if papers_on:
    paper_issue=goal_alignment_error(goal,paper_keywords,"paper search keywords")
    if paper_issue: st.error(paper_issue)
    valid=valid and bool(paper_keywords and paper_keywords.strip() and public_consent and not paper_issue)
ext=st.file_uploader("Optional untouched external labelled CSV",type=["csv"])
if ext:
    if ext.size>MAX_BYTES:
        st.error("External CSV exceeds 8 MB")
        valid=False
    else: external=ext.getvalue()
use_llm=st.sidebar.checkbox("Local Qwen planning and hypothesis agent",value=True)
rounds=st.sidebar.slider("Maximum adaptive rounds",1,3,3)
trust=st.checkbox("I have rights to the data, confirm it matches my intended target and task, and have considered entity/time dependence, sensitive data and dataset limitations")
reuse=st.sidebar.checkbox("Allow external reuse (development reproducibility only)",value=False)
signature=(goal,mode,task,uci_id,dataset_keywords,dataset,target,group,
           sha256(data) if data else None,sha256(external) if external else None,
           paper_keywords,papers_on,use_llm,rounds,public_consent,trust,reuse,valid)
if signature!=st.session_state.get("lab_signature"):
    st.session_state.pop("lab_result",None)
    st.session_state["lab_signature"]=signature
if st.button("Run advanced research",type="primary",disabled=not(valid and trust and goal.strip())):
    st.session_state.pop("lab_result",None)
    with st.status("Research workflow running",expanded=True) as status:
        try:
            model,report,directory=advanced_research(goal,data=data,target=target,task=task,group_column=group,
                 dataset=dataset,uci_id=uci_id,dataset_keywords=dataset_keywords,paper_keywords=paper_keywords,
                 external=external,allow_external_reuse=reuse,use_llm=use_llm,max_rounds=rounds,output_root=RUNS,
                 progress=st.text)
            st.session_state["lab_result"]=(report,directory.name,model)
            status.update(label="Advanced research run saved",state="complete")
        except (ValueError,OSError,RuntimeError) as exc:
            status.update(label="Research stopped safely",state="error")
            st.error(str(exc))
result=st.session_state.get("lab_result")
if result: show_report(*result)
else:
    st.header("What the agents do")
    st.write("Research Agent finds scholarly records. Dataset Agent checks publisher metadata and license. Planner chooses a metric. Hypothesis Agent proposes a permitted experiment configuration; Execution Agent tests it on training folds. Reviewer examines results after one final evaluation.")
    st.warning("This is bounded tabular ML research, not an unrestricted scientist. Only public search strings leave the laptop; local datasets, models and results are not uploaded.")



