"""Offline tests for the advanced research lab: no network or model API needed."""
import json, tempfile, unittest, subprocess, sys, os
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from scientist_core import Plan, table_bytes, sha256
from scientist_research import UCI, CROSSREF, check_url, find_papers, public_citations, dataset_search, open_uci_dataset, query_text
from scientist_lab import ROOT, make_candidate, propose, run_lab, advanced_research, verify_lab
from scientist_registry import reserve_external, load_trusted_run

IRIS=(ROOT/"iris_sample.csv").read_bytes()
TARGET="target"

class FakeLLM:
    def __init__(self, result):
        self.result=result
        self.payload=None
    def json(self, system, payload, schema=None):
        self.payload=payload
        return self.result

def fixture():
    frame=pd.DataFrame({"id":range(100),"a":np.arange(100),"b":np.arange(100)**2,"target":["A","B"]*50})
    meta={"uci_id":123,"name":"Fixture","tasks":["Classification"],"num_instances":100,
          "repository_url":"https://"+UCI+"/dataset/123/fixture",
          "data_url":"https://"+UCI+"/static/public/123/data.csv","dataset_doi":"10.24432/C5TEST",
          "target_col":["target"],"additional_info":{"recommended_data_splits":None,"sensitive_data":None},
          "variables":[{"name":"id","role":"ID"},{"name":"a","role":"Feature"},{"name":"b","role":"Feature"},{"name":"target","role":"Target"}],
          "creators":["Test Author"]}
    return frame,meta

class TestRetrieval(unittest.TestCase):
    def test_private_query_and_host_guard(self):
        for value in ("", "a"*101, "hello\nsecret"):
            with self.assertRaises(ValueError): query_text(value)
        for url in ("http://"+UCI+"/x","https://"+UCI+".evil.com/x","https://user@"+UCI+"/x","https://"+UCI+"/x#fragment"):
            with self.assertRaises(ValueError): check_url(url,UCI)
    def test_paper_dedup_and_abstract_not_exported(self):
        paper={"DOI":"10.1000/test","title":["Example"],"type":"journal-article","abstract":"<p>Example abstract.</p>"}
        items=[paper,paper,dict(paper,DOI="https://evil.invalid"),dict(paper,DOI="10.1000/next",type="component")]
        def fetch(url,host):
            self.assertEqual(host,CROSSREF)
            return json.dumps({"message":{"items":items}}).encode()
        result=find_papers("example machine learning",fetch)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]["abstract"],"Example abstract.")
        self.assertNotIn("abstract",public_citations(result)[0])
        self.assertEqual(public_citations(result)[0]["abstract_method_mentions"],[])
    def test_discovery(self):
        def fetch(url,host): return b'{"status":200,"data":[{"id":123,"name":"Fixture"},{"id":"not-an-ID","name":"bad"}]}'
        self.assertEqual(dataset_search("fixture",fetch),[{"id":123,"name":"Fixture"}])
    def fake_fetch(self,frame,meta,licensed=True):
        def fetch(url,host,limit=1_500_000):
            if "/api/dataset?" in url: return json.dumps({"status":200,"data":meta}).encode()
            if "/dataset/123/" in url:
                return (b'<a href="https://creativecommons.org/licenses/by/4.0/legalcode">Creative Commons Attribution 4.0 International</a>'
                        if licensed else b'<a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY NC</a>')
            if "/static/public/123/data.csv" in url: return table_bytes(frame)
            raise AssertionError(url)
        return fetch
    def test_license_and_schema(self):
        frame,meta=fixture()
        data,target,group,prov=open_uci_dataset(123,"classification",self.fake_fetch(frame,meta))
        self.assertEqual(target,"target"); self.assertIsNone(group)
        self.assertEqual(data.splitlines()[0],b"a,b,target")
        self.assertEqual(prov["license"],"CC BY 4.0")
        self.assertEqual(prov["original_sha256"],sha256(table_bytes(frame)))
    def test_unverified_license(self):
        frame,meta=fixture()
        with self.assertRaisesRegex(ValueError,"license"):
            open_uci_dataset(123,"classification",self.fake_fetch(frame,meta,False))
    def test_wrong_csv_and_doi(self):
        frame,meta=fixture()
        meta["data_url"]="https://evil.invalid/data.csv"
        with self.assertRaisesRegex(ValueError,"standardized CSV"):
            open_uci_dataset(123,"classification",self.fake_fetch(frame,meta))
    def test_preserve_repeated_entity_ids(self):
        frame,meta=fixture(); frame["id"]=np.repeat(np.arange(50),2)
        data,_,group,_=open_uci_dataset(123,"classification",self.fake_fetch(frame,meta))
        self.assertEqual(group,"id"); self.assertEqual(data.splitlines()[0],b"a,b,id,target")
    def test_recommended_split_refused(self):
        frame,meta=fixture(); meta["additional_info"]["recommended_data_splits"]="Use separate publisher test"
        with self.assertRaisesRegex(ValueError,"recommends a split"):
            open_uci_dataset(123,"classification",self.fake_fetch(frame,meta))
    def test_csv_metadata_mismatch(self):
        frame,meta=fixture()
        with self.assertRaisesRegex(ValueError,"schema"):
            open_uci_dataset(123,"classification",self.fake_fetch(frame.drop(columns=["b"]),meta))

class TestLab(unittest.TestCase):
    def test_disallowed_candidate(self):
        with self.assertRaises(ValueError): make_candidate("classification","os.system")
        with self.assertRaises(ValueError): make_candidate("regression","balanced_forest")
    def test_injected_code_and_false_citation_rejected(self):
        scores={"dummy":{"mean":.4},"extra":{"mean":.7}}
        for result in [{"candidate":"import os","source":"none"},{"candidate":"kernel","source":"P99"}]:
            llm=FakeLLM(result)
            proposal=propose("classification",scores,["kernel"],[],llm)
            self.assertEqual(proposal["origin"],"deterministic")
            self.assertNotIn("held_out_metrics",llm.payload)
    def test_valid_model_response_only_cv(self):
        llm=FakeLLM({"candidate":"kernel","source":"P1"})
        proposal=propose("classification",{"dummy":{"mean":.1},"linear":{"mean":.7}},["kernel"],
                         [{"id":"P1","title":"kernel methods","abstract":"Kernel methods."}],llm)
        self.assertEqual(proposal["origin"],"local_llm")
        self.assertIn("training_cv",llm.payload)
        self.assertEqual(proposal["source"],"P1")
    def test_stop_after_two_no_gain_and_no_selection_leakage(self):
        # All candidate CV values supplied here; the real final estimator is fitted once.
        with patch("scientist_lab.cross_val_score",side_effect=[np.array([v]*3) for v in [.4,.9,.8,.85,.7,.7]]):
            _,report=run_lab(IRIS,TARGET,Plan("classification","accuracy"),max_rounds=3)
        self.assertEqual(report["selected_model"],"linear")
        self.assertEqual(report["stop_reason"],"two_consecutive_no_meaningful_gains")
        self.assertEqual(len(report["hypotheses"]),2)
        self.assertEqual(report["cv_improvement_over_initial"],0)

    def test_bounded_polynomial_composition_and_source_check(self):
        from scientist_features import BoundedPolynomial
        with self.assertRaises(ValueError):
            BoundedPolynomial(degree=2,include_bias=False).fit(np.ones((50,17)))
        x=np.linspace(-3,3,100)
        frame=pd.DataFrame({"x":x,"z":np.cos(x)})
        y=3*x**2+0.5*x
        model=make_candidate("regression","poly_linear").fit(frame,y)
        self.assertLess(np.mean(np.abs(model.predict(frame)-y)),0.3)
        llm=FakeLLM({"candidate":"kernel","source":"P1"})
        result=propose("classification",{"linear":{"mean":.4}},["kernel"],
                       [{"id":"P1","title":"Random forest","abstract":"A random forest model was examined."}],llm)
        self.assertEqual(result["source"],"none")
    def test_regression(self):
        rng=np.random.default_rng(23); x=rng.normal(size=100)
        data=table_bytes(pd.DataFrame({"x":x,"z":rng.normal(size=100),"y":2*x+rng.normal(scale=.1,size=100)}))
        _,r=run_lab(data,"y",Plan("regression","mae"),max_rounds=1)
        self.assertLess(r["held_out_metrics"]["mae"],1)
        self.assertEqual(len(r["hypotheses"]),1)
    def test_goal_dataset_mismatch_rejected_before_download(self):
        from scientist_research import goal_topic,goal_alignment_error
        self.assertEqual(goal_topic("Predict car acceptability"),"car")
        self.assertIsNone(goal_topic("Compare car and banknote prediction"))
        self.assertIsNone(goal_alignment_error("Classify rice","Rice variety data"))
        with patch("scientist_lab.fetch_dataset") as download:
            with self.assertRaisesRegex(ValueError,"Goal appears to concern car"):
                advanced_research("Predict car acceptability",dataset="banknote",use_llm=False)
            download.assert_not_called()
        with self.assertRaisesRegex(ValueError,"Goal appears to concern digits"):
            advanced_research("Recognize handwritten digits",dataset_keywords="ionosphere",
                data_search=lambda q:[{"id":52,"name":"Ionosphere"}],
                data_fetch=lambda *a:self.fail("Wrong topic download"),use_llm=False)
        with self.assertRaisesRegex(ValueError,"paper search keywords"):
            advanced_research("Classify car acceptability",dataset="car",paper_keywords="ionosphere classification",use_llm=False)

    def test_ambiguity_fails_before_download(self):
        with self.assertRaisesRegex(ValueError,"unambiguous"):
            advanced_research("Classify",dataset_keywords="example",data_search=lambda q:[{"id":1},{"id":2}],
                              data_fetch=lambda *a: self.fail("Unexpected download"),use_llm=False)
    def test_export_and_manifest_tamper_and_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            original_rename=Path.rename
            calls=[]
            def locked_once(path,dest):
                if path.name=="run" and not calls:
                    calls.append(path)
                    raise PermissionError("Simulated transient OneDrive lock")
                return original_rename(path,dest)
            with patch.object(Path,"rename",locked_once):
                model,r,d=advanced_research("Classify flowers",data=IRIS,target=TARGET,use_llm=False,
                         paper_keywords="iris",papers_fetch=lambda q:[{"id":"P1","title":"Flower classification","doi":"10.1000/test",
                             "url":"https://doi.org/10.1000/test","year":2025,"abstract":"Private abstract text","abstract_available":True}],
                         output_root=root,max_rounds=1)
            self.assertEqual(len(calls),1)
            path,report,recipe=verify_lab(root,d.name)
            self.assertNotIn("abstract",report["papers"][0])
            self.assertEqual(report["paper_search_status"],"retrieved")
            restored,_=load_trusted_run(root,d.name,trusted=True)
            self.assertEqual(type(model),type(restored))
            compile(recipe.read_text(encoding="utf-8"),"experiment.py","exec")
            csv=root/"original.csv"; csv.write_bytes(IRIS)
            outfile=root/"deployment.joblib"
            env=dict(os.environ,PYTHONPATH=str(ROOT))
            subprocess.run([sys.executable,"-B",str(recipe),str(csv),str(outfile)],check=True,env=env,timeout=45)
            self.assertTrue(outfile.is_file())
            recipe.write_text("tampered",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"hash mismatch"): verify_lab(root,d.name)

if __name__=="__main__": unittest.main()





