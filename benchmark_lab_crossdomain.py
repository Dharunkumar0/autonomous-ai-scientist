"""Cross-domain v3.1 validation. All sources are public and runs use local Qwen.
Internal splits are development estimates, not independent real-world testing.
"""
import json, time, uuid
from pathlib import Path
from scientist_lab import advanced_research, verify_lab, ROOT
from scientist_research import dataset_search, open_uci_dataset
from scientist_core import sha256

CASES=[
    ("Rice variety",545,"rice","classification","Classify Cammeo and Osmancik rice varieties from grain shape measurements","rice variety classification geometric grain features machine learning"),
    ("Chess endgame",22,"chess","classification","Predict whether white wins the king rook versus king pawn chess endgame from categorical board attributes","chess endgame classification decision trees machine learning"),
    ("Concrete strength",165,"concrete compressive strength","regression","Predict concrete compressive strength in MPa using mixture and age measurements","concrete compressive strength prediction regression machine learning"),
    ("Airfoil noise",291,"airfoil self-noise","regression","Predict scaled sound pressure level from airfoil experimental measurements","airfoil self noise prediction regression machine learning"),
    ("House valuation",477,"real estate valuation","regression","Predict house price per unit area using property attributes and location measurements","real estate valuation regression machine learning"),
]

def main():
    results=[]
    for label,uid,keywords,task,goal,paper in CASES:
        print("\nCASE",label,flush=True)
        start=time.monotonic()
        row={"case":label,"uci_id":uid,"dataset_keywords":keywords,"goal":goal,"paper_keywords":paper,"task":task}
        try:
            _,r,d=advanced_research(goal,uci_id=uid,dataset_keywords=keywords,task=task,paper_keywords=paper,
                max_rounds=3,output_root=ROOT/"research_runs",progress=lambda m: print(m,flush=True))
            verify_lab(ROOT/"research_runs",d.name)
            row.update({"status":"completed","dataset":r["provenance"]["source"],"dataset_doi":r["provenance"].get("doi"),
                "run_id":d.name,"evaluation_status":r["evaluation_status"],"initial_model":r["initial_best"],
                "selected_model":r["selected_model"],"metric":r["plan"]["metric"],"metrics":r["held_out_metrics"],
                "train_rows":r["train_rows"],"test_rows":r["test_rows"],
                "initial_cv":r["candidate_scores"][r["initial_best"]]["mean"],
                "selected_cv":r["candidate_scores"][r["selected_model"]]["mean"],
                "cv_gain":r["cv_improvement_over_initial"],"dummy_cv_gain":r["cv_improvement_over_dummy"],
                "candidates":list(r["candidate_scores"]),"hypotheses":r["hypotheses"],"failed_candidates":r["failed_candidates"],
                "paper_search_status":r["paper_search_status"],"paper_count":len(r["papers"]),
                "abstract_count":sum(p["abstract_available"] for p in r["papers"]),"local_llm":r["local_llm"],
                "stop_reason":r["stop_reason"],"review":r["review"],"data_sha256":r["data_sha256"]})
        except Exception as exc:
            row.update({"status":"blocked_or_failed","error_type":type(exc).__name__,"error":str(exc)})
        row["seconds"]=round(time.monotonic()-start,2)
        results.append(row)
        print("RESULT",json.dumps({k:v for k,v in row.items() if k not in ("hypotheses","review","local_llm")},ensure_ascii=True),flush=True)
    guards=[]
    checks=[
      ("Ambiguous dataset keyword", lambda: advanced_research("Classify rice",dataset_keywords="rice",task="classification",use_llm=False)),
      ("Oversized dataset",lambda:open_uci_dataset(602,"classification")),
      ("Rare class dataset",lambda:open_uci_dataset(42,"classification")),
      ("Incompatible task",lambda:open_uci_dataset(545,"regression")),
    ]
    for name,call in checks:
        try:
            call()
            result={"case":name,"status":"unexpectedly accepted"}
        except Exception as exc:
            result={"case":name,"status":"rejected","error_type":type(exc).__name__,"error":str(exc)}
        guards.append(result);print("GUARD",json.dumps(result),flush=True)
    report={"version":"3.1","benchmarks":results,"negative_tests":guards,
            "note":"Internal development holdout estimates, not independently validated real-world results. No paid services."}
    out=ROOT/("cross_domain_validation_"+uuid.uuid4().hex+".json")
    with out.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,allow_nan=False)
    print("REPORT",out,flush=True)

if __name__=="__main__":main()

