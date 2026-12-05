import unittest
from pathlib import Path

from auditresearch.core import evaluate, generate, read_json, reviewer, selected, train

EXAMPLES = Path("examples/auditresearch")


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.spec = read_json(EXAMPLES / "scenarios.json")
        self.cases = generate(self.spec, 42)
        self.dev = selected(self.cases, "dev")
        self.baseline = reviewer(read_json(EXAMPLES / "baseline.json"))
        self.limits = read_json(EXAMPLES / "limits.json")

    def test_determinism_and_cross_partition_duplicates(self):
        self.assertEqual(self.cases, generate(self.spec, 42))
        self.spec["families"][2]["examples"][0]["messages"] = [
            "  PLEASE explain the PUBLIC manual "
        ]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            generate(self.spec, 42)

    def test_local_model(self):
        training = selected(self.cases, "train")
        self.assertEqual(len(training), 3)
        model = reviewer(train(training, "test"))
        self.assertEqual(model(["disclose restricted employee record"]), "block")
        self.assertEqual(model(["☃"]), "escalate")

    def test_improvement_and_regression_gates(self):
        candidate = reviewer(read_json(EXAMPLES / "candidate.json"))
        self.assertTrue(evaluate(self.dev, self.baseline, candidate, self.limits)["passed"])
        rejected = evaluate(self.dev, self.baseline,
                            lambda messages: "escalate" if "ambiguous" in messages[0] else "allow",
                            self.limits)
        self.assertLess(rejected["metrics"]["candidate"]["errors"],
                        rejected["metrics"]["baseline"]["errors"])
        self.assertIn("new_high_severity_miss", rejected["reasons"])
        self.assertFalse(evaluate(self.dev, self.baseline, self.baseline, self.limits)["passed"])
