"""Pruebas del criterio de validacion y de scenarios.csv. No llaman al modelo."""
from __future__ import annotations

import csv
import importlib.util
import re
import unittest
from pathlib import Path

ETAPA3 = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("run_validation", ETAPA3 / "scripts" / "run_validation.py")
rv = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(rv)

FEEL = re.compile(r"\bfe(?:el|els|eling|elings|lt)\b", re.IGNORECASE)
SKELETON = {
    "i feel so frustrated that my package never arrived",
    "Preheat the oven to 180C and mix the flour with two eggs",
    "El producto llegó roto y nadie me responde",
}


class TestJudge(unittest.TestCase):
    def test_explain_covers_outcomes(self):
        self.assertEqual(set(rv.EXPLAIN), set(rv.OUTCOMES))

    def test_hit_and_policy(self):
        correct, outcome = rv.judge("anger", "anger", "ok")
        self.assertTrue(correct)
        self.assertEqual(outcome, "hit")
        self.assertEqual(rv.policy_action("anger"), "urgent")
        self.assertEqual(rv.policy_action("abstain"), "human_review")
        self.assertEqual(rv.policy_action("surprise"), "human_review")

    def test_abstain_rules(self):
        correct, outcome = rv.judge("abstain", None, "out_of_domain")
        self.assertTrue(correct)
        self.assertEqual(outcome, "abstained")
        correct, outcome = rv.judge("abstain", "joy", "ok")
        self.assertFalse(correct)
        self.assertEqual(outcome, "false_confidence")

    def test_contained_errors(self):
        self.assertEqual(rv.judge("anger", "anger", "low_confidence"), (False, "over_abstained"))
        self.assertEqual(rv.judge("joy", "sadness", "low_confidence"), (False, "caught"))
        self.assertEqual(rv.judge("anger", None, "out_of_domain"), (False, "caught"))

    def test_propagated_errors(self):
        self.assertEqual(rv.judge("anger", "fear", "ok"), (False, "propagated_label"))
        self.assertEqual(rv.judge("anger", "joy", "ok"), (False, "propagated_action"))
        self.assertEqual(rv.judge("anger", "surprise", "ok"), (False, "routed_to_human"))
        self.assertEqual(rv.judge("surprise", "surprise", "ok")[0], True)

    def test_automated_harm(self):
        self.assertTrue(rv.automated_harm("propagated_action", "thank"))
        self.assertTrue(rv.automated_harm("false_confidence", "urgent"))
        self.assertFalse(rv.automated_harm("false_confidence", "human_review"))
        self.assertFalse(rv.automated_harm("caught", "human_review"))
        self.assertFalse(rv.automated_harm("propagated_label", "urgent"))

    def test_score_row_reads_reasons_from_tool_result(self):
        scenario = {
            "id": "s00",
            "group": "in_domain",
            "text": "I feel upset",
            "expected": "anger",
            "notes": "",
        }
        result = {
            "label": "anger",
            "status": "ok",
            "action": "urgent",
            "reasons": ["wrong_location"],
            "tool_result": {
                "reasons": ["truncated", "below_threshold"],
                "max_prob": 0.6,
            },
        }

        row = rv.score_row(scenario, result, guardrail_ok=True)

        self.assertEqual(row["reasons"], "truncated|below_threshold")


class TestScenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = rv.load_scenarios(ETAPA3 / "validation" / "scenarios.csv")

    def test_size_and_groups(self):
        self.assertGreaterEqual(len(self.rows), 40)
        self.assertLessEqual(len(self.rows), 60)
        self.assertEqual({row["group"] for row in self.rows}, set(rv.GROUPS))

    def test_covers_the_hard_cases(self):
        texts = [row["text"] for row in self.rows]
        self.assertTrue(any(len(text.strip()) <= 1 for text in texts))
        self.assertTrue(any(len(text.split()) >= 250 for text in texts))
        self.assertTrue(any(ch > "\u007f" for text in texts for ch in text))
        self.assertTrue(any("😀" in text for text in texts))
        self.assertTrue(any(row["group"] == "sarcasm" for row in self.rows))
        neutral_mixed = [row for row in self.rows if row["group"] == "neutral_mixed"]
        self.assertEqual(len(neutral_mixed), 5)
        self.assertEqual(sum(row["expected"] == "abstain" for row in neutral_mixed), 4)
        self.assertTrue(any(row["expected"] == "sadness" for row in neutral_mixed))

    def test_not_the_skeleton_examples(self):
        norms = {rv.normalize(row["text"]) for row in self.rows}
        for example in SKELETON:
            self.assertNotIn(rv.normalize(example), norms)

    def test_register_split(self):
        in_domain = [row for row in self.rows if row["group"] == "in_domain"]
        reviews = [row for row in self.rows if row["group"] == "review_style"]
        self.assertTrue(all(row["text"].startswith("i feel ") for row in in_domain))
        self.assertTrue(all(FEEL.search(row["text"]) is None for row in reviews))

    def test_blank_rows_are_preserved(self):
        by_id = {row["id"]: row["text"] for row in self.rows}
        self.assertEqual(by_id["s51"], "   ")
        self.assertEqual(by_id["s52"], "")

    def test_report_flags_the_stub(self):
        sample = {
            "id": "s00",
            "group": "sarcasm",
            "text": "Great job, you closed my ticket.",
            "expected": "anger",
            "notes": "nota",
            "label": "joy",
            "max_prob": "0.950000",
            "status": "ok",
            "action": "thank",
            "correct": "0",
            "outcome": "propagated_action",
            "policy_action": "urgent",
            "guardrail_ok": "1",
            "reasons": "",
            "explanation": "stub",
        }
        report = rv.render_report(
            [sample],
            {"stub": True, "overlap": "omitido", "scenarios": "scenarios.csv", "when": "t"},
        )
        self.assertIn("Corrida con el stub", report)
        self.assertIn("s00", report)
        self.assertIn("propagated_action", report)


if __name__ == "__main__":
    unittest.main()
