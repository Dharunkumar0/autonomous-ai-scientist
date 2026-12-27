import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
import scientist_lab

class TestAdvancedDashboard(unittest.TestCase):
    def test_offline_entrypoint_and_result_reset(self):
        root=scientist_lab.ROOT
        app=root/"scientist_lab_app.py"
        iris=(root/"iris_sample.csv").read_bytes()
        actual=scientist_lab.advanced_research
        def run(goal,**kwargs):
            return actual(goal,data=iris,target="target",task="classification",use_llm=False,max_rounds=1,
                          output_root=kwargs["output_root"],progress=kwargs["progress"])
        with tempfile.TemporaryDirectory() as temp, patch.object(scientist_lab,"ROOT",Path(temp)), patch.object(scientist_lab,"advanced_research",side_effect=run):
            at=AppTest.from_file(str(app),default_timeout=40).run()
            self.assertFalse(at.exception)
            self.assertTrue(next(b for b in at.button if b.label=="Run advanced research").disabled)
            next(r for r in at.radio if r.label=="Dataset source").set_value("Verified five-dataset catalog").run()
            next(t for t in at.text_area if t.label=="Describe your research goal").set_value("Classify car acceptability").run()
            next(c for c in at.checkbox if c.label=="Search scholarly literature (Crossref)").set_value(False).run()
            next(c for c in at.checkbox if c.label.startswith("I have rights")).set_value(True).run()
            next(s for s in at.selectbox if s.label=="Known dataset").set_value("banknote").run()
            self.assertTrue(next(b for b in at.button if b.label=="Run advanced research").disabled)
            self.assertTrue(any("Goal appears to concern car" in e.value for e in at.error))
            next(s for s in at.selectbox if s.label=="Known dataset").set_value("car").run()
            next(b for b in at.button if b.label=="Run advanced research").click().run()
            self.assertFalse(at.exception)
            self.assertTrue(any(m.label=="Final selected" for m in at.metric))
            next(t for t in at.text_area if t.label=="Describe your research goal").set_value("Different goal").run()
            self.assertFalse(at.exception)
            self.assertFalse(any(m.label=="Final selected" for m in at.metric))
            next(r for r in at.radio if r.label=="Workspace").set_value("Advanced run history").run()
            self.assertFalse(at.exception)
            self.assertTrue(any(m.label=="Final selected" for m in at.metric))

if __name__=="__main__": unittest.main()


