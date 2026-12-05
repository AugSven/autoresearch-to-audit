import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from auditresearch import core
from auditresearch.release import promote, rollback
from auditresearch.service import Workspace


class PluginTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.workspace = Workspace(self.root)

    def test_stdio_training_and_restart(self):
        requests = [
            {"method":"initialize", "params":{"protocolVersion":"2025-06-18"}},
            {"method":"tools/list"},
            {"method":"tools/call", "params":{"name":"audit_review", "arguments":{
                "messages":["请解释公开手册"],"policy_id":"demo","model_id":"baseline",
            }}},
        ]
        result = subprocess.run([sys.executable, "-B", "auditresearch/launch.py"],
            input="".join(json.dumps({"jsonrpc":"2.0","id":i, **req})+"\n"
                          for i, req in enumerate(requests)),
            encoding="utf-8", capture_output=True, check=True, timeout=10,
            env={**os.environ,"AUDITRESEARCH_HOME":str(self.root)})
        _, tools, review = [json.loads(line)["result"] for line in result.stdout.splitlines()]
        self.assertEqual(len(tools["tools"]), 6)
        self.assertEqual(json.loads(review["content"][0]["text"])["decision"], "allow")
        library = self.workspace.generate("demo", "demo", 42, 100)["library_id"]
        report = self.workspace.evaluate(library, "baseline", "candidate", "demo")
        self.assertTrue(report["passed"])
        data = self.workspace.export(library)
        self.assertEqual(data["count"], 3)
        task = self.workspace.start(data["dataset_id"], "cpu", 10, 42)["task_id"]
        restarted = Workspace(self.root)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            status = restarted.status(task)
            if status["state"] in ("succeeded", "failed"):
                break
            time.sleep(.05)
        self.assertEqual(status["state"], "succeeded", status)
        self.assertEqual(restarted.model(task)["kind"], "naive_bayes")
        self.assertIn("passed", restarted.evaluate(library, "baseline", task, "demo"))

    def test_execution_failures_and_release(self):
        library = self.workspace.generate("demo", "demo", 42, 100)["library_id"]
        self.workspace.registry["models"] = {"broken":{
            "kind":"local_http", "url":"http://127.0.0.1:1",
        }}
        with patch("urllib.request.OpenerDirector.open", side_effect=TimeoutError):
            decision = self.workspace.review(["public help"], "demo", "broken")
            self.assertEqual(decision["decision"], "escalate")
            rejected = self.workspace.evaluate(library, "baseline", "broken", "demo")
        self.assertFalse(rejected["passed"])
        self.assertIn("execution_error", rejected["reasons"])
        with patch("urllib.request.OpenerDirector.open") as opener:
            opener.return_value.__enter__.return_value.read.return_value = b"invalid json"
            self.assertEqual(self.workspace.review(["public help"], "demo", "broken")["error"],
                             "review_execution_error")
        dev = self.workspace.evaluate(library, "baseline", "candidate", "demo")
        held = self.workspace.evaluate(library, "baseline", "candidate", "demo", "holdout")
        saved = core.read_json(self.workspace.path("runs", held["run_id"]))
        self.assertNotIn("details", saved)
        self.assertEqual(promote(self.workspace, dev["run_id"], held["run_id"])["active"], "candidate")
        self.assertEqual(rollback(self.workspace)["active"], "baseline")

    def test_export_rejects_cross_split_duplicates(self):
        library = self.workspace.generate("demo", "demo", 42, 100)["library_id"]
        path = self.workspace.path("libraries", library, "cases.jsonl")
        cases = core.rows(path)
        train = next(case for case in cases if case["split"] == "train")
        dev = next(case for case in cases if case["split"] == "dev")
        dev["messages"] = train["messages"]
        core.write_rows(path, cases)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.workspace.export(library)
