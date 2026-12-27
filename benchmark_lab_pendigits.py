"""One-time external validation: UCI Pendigits, separate publisher writer split.
External reuse protected by the shared research registry. No new score on repeated runs.
"""
import io, zipfile
import numpy as np
from scientist_research import UCI, fetch, LicenseAnchor, utc_now
from scientist_core import read_table, table_bytes, sha256, evaluation_inputs, split_data, row_groups
from scientist_lab import advanced_research, ROOT

PAGE="https://archive.ics.uci.edu/dataset/81/pen-based+recognition+of+handwritten+digits"
ARCHIVE="https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip"
DOI="https://doi.org/10.24432/C5MG6K"

def main():
    checker=LicenseAnchor()
    checker.feed(fetch(PAGE,UCI,3_000_000).decode("utf-8"))
    if not checker.found: raise ValueError("Dataset license not verified")
    raw=fetch(ARCHIVE,UCI,4_000_000)
    names=[f"attribute_{i}" for i in range(1,17)]+["target"]
    csvs=[]
    member_hashes={}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for member,expected in [("pendigits.tra",7494),("pendigits.tes",3498)]:
            if archive.namelist().count(member)!=1: raise ValueError("Ambiguous archive member")
            if archive.getinfo(member).file_size>1_000_000: raise ValueError("Archive member too large")
            b=archive.read(member)
            member_hashes[member]=sha256(b)
            frame=read_table(b,header=names,min_rows=50).map(lambda v:v.strip() if isinstance(v,str) else v)
            if len(frame)!=expected: raise ValueError("Unexpected publisher split size")
            csvs.append(table_bytes(frame))
    train,test=csvs
    x,y,ext,groups=evaluation_inputs(train,"target","classification",test)
    overlap=np.intersect1d(row_groups(x),row_groups(ext[0])).size
    print("Publisher split rows:",len(x),len(ext[0]),"exact cross-split feature overlaps:",overlap,flush=True)
    # Fail before any evaluation if duplicate feature rows cross the boundary.
    split_data(x,y,"classification",ext,groups)
    base={"source":"UCI Pen-Based Recognition of Handwritten Digits","doi":DOI,"license":"CC BY 4.0",
          "creators":["E. Alpaydin","F. Alimoglu"],"repository":PAGE,
          "archive":ARCHIVE,"archive_sha256":sha256(raw),"retrieved_utc":utc_now(),
          "publisher_protocol":"30 development writers and 14 different test writers; writer IDs not in tabular features"}
    _,report,directory=advanced_research("Classify handwritten digits from pen trajectory coordinates",data=train,
        target="target",task="classification",external=test,paper_keywords="pen based handwritten digit recognition machine learning",
        max_rounds=3,output_root=ROOT/"research_runs",progress=lambda s:print(s,flush=True),
        data_provenance=dict(base,member="pendigits.tra",member_sha256=member_hashes["pendigits.tra"]),
        external_provenance=dict(base,member="pendigits.tes",member_sha256=member_hashes["pendigits.tes"]))
    print("Run",directory.name,"selected",report["selected_model"],"metrics",report["held_out_metrics"],
          "status",report["evaluation_status"],"CV gain",report["cv_improvement_over_initial"],"LLM",report["local_llm"],flush=True)
if __name__=="__main__": main()

