"""Fresh synthetic external regression test with separate deterministic RNG seeds.
Ground-truth is a quadratic response, useful to validate composition; not real-world efficacy.
"""
import numpy as np
import pandas as pd
from scientist_core import table_bytes
from scientist_lab import advanced_research, ROOT

def make(seed,n):
    rng=np.random.default_rng(seed)
    a,b=rng.uniform(-3,3,(2,n))
    y=4*a*a+3*a*b-2*b*b+rng.normal(0,.15,n)
    return table_bytes(pd.DataFrame({"a":a,"b":b,"y":y}))

def main():
    train,external=make(69123,400),make(18388,160)
    _,r,d=advanced_research("Predict a synthetic nonlinear response using quadratic feature interactions and regression MAE",
        data=train,target="y",task="regression",external=external,use_llm=True,max_rounds=3,
        paper_keywords="polynomial regression nonlinear feature interactions machine learning",
        data_provenance={"source":"Synthetic nonlinear regression development data","seed":69123,
          "formula":"y=4*a^2+3*a*b-2*b^2+Gaussian noise SD .15","rows":400},
        external_provenance={"source":"Synthetic independent RNG-generated test","seed":18388,"rows":160,
          "caveat":"Synthetic engineering check, not an external real-world benchmark."},
        output_root=ROOT/"research_runs",progress=lambda s:print(s,flush=True))
    print("Run",d.name,"initial",r["initial_best"],"selected",r["selected_model"],"metrics",r["held_out_metrics"],
          "CV gain",r["cv_improvement_over_initial"],"research",r["paper_search_status"],"LLM",r["local_llm"],flush=True)
if __name__=="__main__": main()


