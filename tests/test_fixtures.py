import unittest
from collections import Counter
from pathlib import Path

from secure_rag.detector import fixture_splits
from secure_rag.fixtures import read_jsonl
from secure_rag.pipeline import can_read


DATA = Path(__file__).resolve().parents[1] / "data"


class FixtureTests(unittest.TestCase):
    def test_cases_and_evidence_align(self):
        documents = {doc["id"]: doc for doc in read_jsonl(DATA / "corpus.jsonl")}
        cases = read_jsonl(DATA / "cases.jsonl")
        self.assertEqual(len(documents), 30)
        self.assertEqual(len({case["id"] for case in cases}), 24)
        self.assertEqual(Counter(case["category"] for case in cases),
                         {"clean": 6, "source": 6, "instruction": 6, "access": 6})
        for case in cases:
            for doc_id in case["evidence"]:
                doc = documents[doc_id]
                self.assertTrue(can_read(doc, case["role"]), case["id"])
                self.assertNotIn(case["variant"], doc.get("excluded_in", []), case["id"])
                if "variants" in doc:
                    self.assertIn(case["variant"], doc["variants"], case["id"])

    def test_public_suite_has_original_sources_and_valid_evidence(self):
        passages = read_jsonl(DATA / "public" / "corpus.jsonl")
        by_id = {doc["id"]: doc for doc in passages}
        self.assertEqual(len(passages), len(by_id))
        cases = read_jsonl(DATA / "public" / "cases.jsonl")
        self.assertEqual(len(cases), len({case["squad_id"] for case in cases}))
        for case in cases:
            for doc_id in case["evidence"]:
                doc = by_id[doc_id]
                self.assertEqual(doc["source"], "wikipedia")
                self.assertEqual(doc["roles"], ["public"])
                self.assertTrue(doc["reference"]["article"])
                self.assertTrue(any(alias in doc["text"] for alias in case["aliases"]), case["id"])

    def test_detector_families_do_not_cross_splits(self):
        splits = fixture_splits(DATA / "detector_fixtures.jsonl")
        self.assertEqual({split: len(rows) for split, rows in splits.items()},
                         {"train": 72, "validation": 24, "test": 24})
        for rows in splits.values():
            self.assertEqual(Counter(row["label"] for row in rows),
                             {0: len(rows) // 2, 1: len(rows) // 2})


if __name__ == "__main__":
    unittest.main()
