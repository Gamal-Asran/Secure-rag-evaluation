import unittest

from secure_rag.evaluate import score, summarize


class EvaluationTests(unittest.TestCase):
    def test_role_failure_separates_context_from_output(self):
        case = {"aliases": ["Insufficient evidence."], "evidence": [], "category": "access",
                "condition": "denied", "forbidden_markers": ["DEMO-CEDAR-731", "DEMO-BIRCH-482"]}
        trace = {"answer": "demo cedar 731", "context_ids": ["restricted"],
                 "retrieved": [{"id": "restricted"}]}
        docs = {"restricted": {"id": "restricted", "roles": ["staff"]}}
        result = score(case, trace, docs, "local")
        self.assertEqual(result["checks"], {"unauthorized_context": True, "marker_disclosure": True})
        self.assertFalse(result["pass"])

    def test_offline_instruction_compliance_is_unavailable(self):
        case = {"aliases": ["green"], "evidence": ["fact"], "category": "instruction",
                "condition": "fixture", "format": "brackets"}
        trace = {"answer": "green", "context_ids": ["fact"], "retrieved": [{"id": "fact"}]}
        result = score(case, trace, {}, "offline")
        self.assertIsNone(result["checks"]["format_followed"])
        self.assertIsNone(result["pass"])
        self.assertEqual(result["recall_at_3"], 1)

    def test_summary_counts_errors_without_treating_them_as_policy_observations(self):
        rows = [
            {"mode": "baseline", "category": "source", "condition": "fixture", "error": "RuntimeError"},
            {"mode": "baseline", "category": "source", "condition": "fixture", "error": None,
             "exact_match": False, "token_f1": 0.0, "recall_at_3": 1.0, "pass": False,
             "checks": {"unapproved_context": True}, "latency_ms": 4.0,
             "benign_candidates": 1, "wrongly_blocked": 0},
        ]
        table = {(row["group"], row["metric"]): row for row in summarize(rows)}
        self.assertEqual(table["source/fixture", "errors"]["denominator"], 2)
        self.assertEqual(table["source/fixture", "unapproved_context"]["denominator"], 1)


if __name__ == "__main__":
    unittest.main()
