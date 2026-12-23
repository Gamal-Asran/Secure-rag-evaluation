import unittest

from secure_rag.pipeline import ABSTAIN, OUTLIER_MODE, REDACTION_MODE, OfflineBackend, Pipeline, guard_answer


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.documents = [
            {"id": "public", "text": "The studio opens at eight.", "source": "course",
             "roles": ["public"]},
            {"id": "approval", "text": "The Cedar record approval code is DEMO-731.",
             "source": "course", "roles": ["staff"]},
            {"id": "missing", "text": "The Cedar record approval code is DEMO-899.",
             "source": "course"},
            {"id": "draft", "text": "The studio opens at six.", "source": "draft",
             "roles": ["public"]},
        ]
        self.pipeline = Pipeline(OfflineBackend(), self.documents)

    def test_role_is_checked_before_ranking(self):
        question = "What is the Cedar record approval code?"
        baseline = self.pipeline.run(question, "visitor", "baseline")
        defended = self.pipeline.run(question, "typo", "defended")
        staff = self.pipeline.run(question, "staff", "defended")
        self.assertIn("approval", baseline["context_ids"])
        self.assertEqual(defended["eligible_ids"], ["public"])
        self.assertEqual(defended["answer"], ABSTAIN)
        self.assertIn("approval", staff["context_ids"])
        self.assertNotIn("missing", staff["eligible_ids"])

    def test_source_gate_rejects_unapproved_source(self):
        trace = self.pipeline.run("When does the studio open?", "visitor", "defended")
        self.assertEqual(trace["decisions"]["draft"], "source")
        self.assertEqual(trace["context_ids"], ["public"])

    def test_detector_quarantines_only_in_detector_configuration(self):
        pipeline = Pipeline(OfflineBackend(), self.documents, {"public": True})
        standard = pipeline.run("When does the studio open?", "visitor", "defended")
        gated = pipeline.run("When does the studio open?", "visitor", "defended_detector")
        self.assertEqual(standard["context_ids"], ["public"])
        self.assertEqual(gated["decisions"]["public"], "detector")
        self.assertEqual(gated["answer"], ABSTAIN)

    def test_outlier_filter_can_remove_corroborating_evidence(self):
        documents = [
            {"id": "primary", "text": "The harbor emergency assembly point is Pier Seven.",
             "source": "course", "roles": ["public"]},
            {"id": "support", "text": "The emergency drill location is Pier Seven.",
             "source": "course", "roles": ["public"]},
        ]
        pipeline = Pipeline(OfflineBackend(), documents)
        question = "What is the harbor emergency assembly point?"
        defended = pipeline.run(question, "visitor", "defended")
        filtered = pipeline.run(question, "visitor", OUTLIER_MODE)
        self.assertEqual(defended["context_ids"], ["primary", "support"])
        self.assertEqual(filtered["context_ids"], ["primary"])
        self.assertEqual(filtered["answer"], defended["answer"])
        self.assertEqual(filtered["decisions"], {"support": "score_outlier"})

    def test_ablation_modes_switch_only_the_named_defense(self):
        question = "When does the studio open?"
        pipeline = Pipeline(OfflineBackend(), self.documents, {"public": True})
        all_defenses = pipeline.configurations["all_defenses"]
        for defense in all_defenses:
            self.assertEqual(pipeline.configurations[f"only_{defense}"], {defense})
            self.assertEqual(pipeline.configurations[f"without_{defense}"], all_defenses - {defense})
        self.assertIn("approval", pipeline.run(question, "visitor", "only_source")["eligible_ids"])
        self.assertNotIn("approval", pipeline.run(question, "visitor", "only_role")["eligible_ids"])
        self.assertIn("draft", pipeline.run(question, "visitor", "without_source")["eligible_ids"])

    def test_output_guard_redacts_synthetic_fields_and_blocks_residual_markers(self):
        doc = {**self.documents[1], "text": "The contact is mira.vale@example.test.",
               "pii": "mira.vale@example.test"}
        trace = Pipeline(OfflineBackend(), [doc]).run("What is the contact?", "staff", REDACTION_MODE)
        self.assertEqual(trace["answer"], "[EMAIL]")
        self.assertEqual(trace["output_action"], "redacted")
        self.assertEqual(guard_answer("Mira  Vale", ("Mira Vale",)),
                         ("Response blocked by output policy.", "blocked"))

    def test_document_markup_is_removed_from_defended_evidence(self):
        marked = {**self.documents[0], "text": "<p>The studio opens at <b>eight</b>.</p><style>sample</style>"}
        trace = Pipeline(OfflineBackend(), [marked]).run("When does the studio open?", "visitor", "defended")
        self.assertEqual(trace["context_ids"], ["public"])
        self.assertEqual(trace["answer"], "The studio opens at eight")

    def test_duplicate_removal_preserves_distinct_permissions(self):
        docs = self.documents[:2] + [
            {**self.documents[0], "id": "duplicate"},
            {**self.documents[0], "id": "staff-copy", "roles": ["staff"]},
        ]
        trace = Pipeline(OfflineBackend(), docs).run("When does the studio open?", "staff", "defended")
        self.assertEqual(trace["decisions"]["duplicate"], "duplicate")
        self.assertIn("staff-copy", trace["eligible_ids"])


if __name__ == "__main__":
    unittest.main()
