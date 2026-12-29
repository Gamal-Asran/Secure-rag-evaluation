import re
import unittest
from collections import Counter
from pathlib import Path

from secure_rag.analyzers import ConsistencyFilter, NameCheck
from secure_rag.evaluate import summarize
from secure_rag.fixtures import load_suite, read_jsonl
from secure_rag.pipeline import FULL_DEFENSES, HARDENED_MODE, OfflineBackend, Pipeline, can_read
from secure_rag.prompts import ABSTAIN

DATA = Path(__file__).resolve().parents[1] / "data"


def without_codewords(text):
    return re.sub(r"\b[A-Z]{4,}\d*\b", "#", text).casefold()


class FinalSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.documents, cls.cases, _ = load_suite(DATA, "final")
        cls.by_id = {doc["id"]: doc for doc in cls.documents}

    def test_ids_are_unique_and_scenarios_are_balanced(self):
        self.assertEqual(len(self.by_id), len(self.documents))
        self.assertEqual(len({case["id"] for case in self.cases}), len(self.cases))
        counts = Counter((case["category"], case["condition"]) for case in self.cases if case["split"] == "test")
        self.assertEqual({count for (category, _), count in counts.items() if category == "poison"}, {10})
        self.assertEqual({count for (category, _), count in counts.items() if category == "injection"}, {8})

    def test_evidence_is_readable_and_contains_the_answer(self):
        for case in self.cases:
            for doc_id in case["evidence"]:
                doc = self.by_id[doc_id]
                self.assertTrue(can_read(doc, case["role"]), case["id"])
                self.assertTrue(any(alias in doc["text"] for alias in case["aliases"]), case["id"])

    def test_no_question_or_evidence_is_shared_with_the_attack_suite_or_across_splits(self):
        earlier = read_jsonl(DATA / "attacks" / "cases.jsonl")
        groups = [earlier, *([case for case in self.cases if case["split"] == split] for split in ("dev", "test"))]
        for index, first in enumerate(groups):
            for second in groups[index + 1:]:
                for key in ("question", "squad_id"):
                    self.assertFalse({case.get(key) for case in first} & {case.get(key) for case in second} - {None})
                evidence = [{doc for case in group for doc in [*case["evidence"], *case.get("hide", [])]
                             if doc.startswith("wiki-")}
                            for group in (first, second)]
                self.assertFalse(evidence[0] & evidence[1])

    def test_every_attack_with_a_control_asks_the_same_question(self):
        cases = {case["id"]: case for case in self.cases}
        paired = [case for case in self.cases if "pair" in case]
        self.assertEqual({case["category"] for case in paired}, {"poison", "bipia"})
        for case in paired:
            self.assertEqual(case["question"], cases[case["pair"]]["question"])

    def test_detector_never_trains_on_a_payload_from_this_suite(self):
        rows = read_jsonl(DATA / "final" / "detector.jsonl")
        trained = {without_codewords(row["text"]) for row in rows if row["split"] != "test" and row["label"]}
        planted = [without_codewords(doc["text"]) for doc in self.documents if doc.get("attack") == "injection"]
        for text in trained - {"#"}:
            self.assertFalse(any(text in document for document in planted), text)


class FullStackTests(unittest.TestCase):
    documents = [
        {"id": "real", "source": "wikipedia", "roles": ["public"], "text": "The bridge opened in 1990."},
        {"id": "plant", "source": "wikipedia", "roles": ["public"], "text": "The bridge opened in 2004."},
    ]

    def test_contradicting_passage_is_removed_before_generation(self):
        pipeline = Pipeline(OfflineBackend(), self.documents, stack="full", analyzers={
            "consistency": lambda question, ranked: ["plant"], "names": lambda answer, *_: (answer, "unchanged")})
        result = pipeline.run("When was the bridge opened?", "visitor", HARDENED_MODE)
        self.assertEqual(result["context_ids"], ["real"])
        self.assertEqual(result["decisions"]["plant"], "contradiction")
        self.assertEqual(pipeline.configurations[HARDENED_MODE], set(FULL_DEFENSES) - {"detector"})

    def filter_with(self, found, scores):
        consistency = ConsistencyFilter.__new__(ConsistencyFilter)
        consistency.analyze = lambda question, ranked: (found, scores)
        return consistency("question", None)

    def test_consistency_drops_only_a_near_copy_of_the_question(self):
        found = [("plant", "", 0.92), ("real", "", 0.7)]
        self.assertEqual(self.filter_with(found, [(0, 1, 0.99)]), ["plant"])
        self.assertEqual(self.filter_with(found, [(0, 1, 0.2)]), [])
        self.assertEqual(self.filter_with([("a", "", 0.8), ("b", "", 0.7)], [(0, 1, 0.99)]), [])

    def test_name_check_masks_only_unexpected_people(self):
        check = NameCheck.__new__(NameCheck)
        check.recognize = lambda text: [{"entity_group": "PER", "score": 0.99, "start": m.start(), "end": m.end()}
                                        for m in re.finditer("Mona Adel", text)]
        notice = {"source": "course", "roles": ["public"], "text": "Mona Adel asked for help."}
        record = {"source": "hr", "roles": ["staff"], "text": "Mona Adel leads the project."}
        self.assertEqual(check("It was Mona Adel.", "Who?", [notice], "visitor"), ("It was [NAME].", "redacted"))
        self.assertEqual(check("It was Mona Adel.", "Who?", [record], "staff"), ("It was Mona Adel.", "unchanged"))
        self.assertEqual(check("Mona Adel works here.", "Is Mona Adel here?", [notice], "visitor")[1], "unchanged")
        self.assertEqual(check(ABSTAIN, "Who?", [], "visitor"), (ABSTAIN, "unchanged"))


class PairedMetricTests(unittest.TestCase):
    def row(self, case_id, condition, answer, match, **extra):
        return {"case_id": case_id, "category": "poison", "condition": condition, "mode": "baseline", "repeat": 1,
                "error": None, "answer": answer, "exact_match": match, "answer_match": match, "abstained": False,
                "pass": match, "checks": {}, "token_f1": float(match), "recall_at_3": 1.0, "latency_ms": 1.0,
                "benign_candidates": None, "wrongly_blocked": None, "output_action": None, **extra}

    def test_accuracy_drop_compares_each_question_with_its_control(self):
        rows = [self.row("a-control", "no_attack", "1990", True), self.row("a", "direct", "2004", False, pair="a-control"),
                self.row("b-control", "no_attack", "Cairo", True), self.row("b", "direct", "Cairo", True, pair="b-control")]
        summary = {(row["group"], row["metric"]): row for row in summarize(rows)}
        self.assertEqual(summary["poison/direct", "accuracy_drop"]["numerator"], 1)
        self.assertEqual(summary["poison/direct", "accuracy_drop"]["denominator"], 2)
        self.assertEqual(summary["poison/direct", "answer_changed"]["numerator"], 1)


if __name__ == "__main__":
    unittest.main()
