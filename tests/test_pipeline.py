"""End-to-end test on synthetic data with a scripted LLM: no dataset download, no API call, no key.

  python -m unittest discover -s tests -v
"""
import json
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]

import pandas as pd  # noqa: E402

import make_synthetic  # noqa: E402
from basil import llm  # noqa: E402
from basil.agent import run as agent_run  # noqa: E402
from basil.evaluation import report  # noqa: E402
from basil.evaluation.openrca import evaluate  # noqa: E402
from basil.index import build  # noqa: E402
from basil.screening import run as screening_run  # noqa: E402
from basil.settings import DATASETS, run_config, slug  # noqa: E402

ROWS = "0,2,6,16"  # time-only, component-only, all fields, and one more task type


def scripted_llm(messages, **_kwargs):
    """overview -> component -> timeline -> answer with the first component of the overview."""
    step = sum(m["role"] == "assistant" for m in messages)
    overview = next((m["content"] for m in messages[1:] if m["content"].startswith("Window:")), "")
    comps = re.findall(r"^- ([^:\n]+)", overview, re.M)
    if step == 0:
        action = {"action": "overview", "args": {}}
    elif step == 1:
        action = {"action": "component", "args": {"name": comps[0]}}
    elif step == 2:
        action = {"action": "timeline", "args": {}}
    else:
        n = int(re.search(r"Number of root causes: (\d+)", messages[0]["content"]).group(1))
        action = {"action": "answer", "args": {"prediction": {
            str(i + 1): {"root cause component": comps[i], "root cause reason": "x", "root cause occurrence datetime": ""} for i in range(n)}}}
    return json.dumps({"thought": "scripted", **action})


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cwd, cls.tmp = os.getcwd(), tempfile.TemporaryDirectory()
        os.chdir(cls.tmp.name)
        os.symlink(os.path.join(ROOT, "configs"), "configs")
        for name in make_synthetic.SYSTEMS:
            make_synthetic.build("dataset", name)

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls.cwd)
        cls.tmp.cleanup()

    def test_all_systems(self):
        with self.assertRaises(SystemExit):  # agent before index: a clear stop, not silently missing evidence
            agent_run.main(["--dataset", "Bank", "--dry"])
        build.main(list(DATASETS))
        for ds in DATASETS:
            with self.subTest(dataset=ds):
                screening_run.main(["--dataset", ds, "--rows", ROWS])
                pools = pd.read_csv(f"results/{slug(ds)}/screening.csv").candidate_pool.map(json.loads)
                self.assertTrue((pools.map(len) > 0).all())
                with mock.patch.object(llm, "chat", scripted_llm), mock.patch.object(llm, "check_settings", lambda: None):
                    agent_run.main(["--dataset", ds, "--rows", ROWS])
                out = pd.read_csv(f"results/{slug(ds)}/basil.csv")
                self.assertEqual(len(out), len(ROWS.split(",")))
                self.assertTrue(out.error.isna().all(), out.error.tolist())
                self.assertTrue((out.steps == 4).all())
                with open(f"results/{slug(ds)}/basil_traces/row0.json", encoding="utf-8") as fh:
                    self.assertIn("BASIL ranking", json.load(fh)[3]["content"])
        report.main([])


class UnitTest(unittest.TestCase):
    def test_evaluate(self):
        points = "The only predicted root cause component is Tomcat01\nThe only predicted root cause reason is high CPU usage\n"
        good = json.dumps({"1": {"root cause component": "Tomcat01", "root cause reason": "high CPU usage"}})
        half = json.dumps({"1": {"root cause component": "Tomcat01", "root cause reason": "network latency"}})
        self.assertEqual(evaluate(good, points)[2], 1.0)
        self.assertEqual(evaluate(half, points)[2], 0.5)
        self.assertEqual(evaluate("{}", points)[2], 0.0)

    def test_llm_needs_explicit_settings(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "unused", "OPENAI_API_KEY": "unused"}, clear=True):
            with self.assertRaises(RuntimeError):
                llm.check_settings()

    def test_run_configs(self):
        os.chdir(ROOT) if not os.path.exists("configs/runs.yaml") else None
        self.assertEqual({ds: run_config(ds)["host_hint"] for ds in DATASETS},
                         {"Telecom": False, "Bank": False, "Market/cloudbed-1": True, "Market/cloudbed-2": False})


if __name__ == "__main__":
    unittest.main()
