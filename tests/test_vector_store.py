import unittest
from importlib.util import find_spec

import numpy as np

from secure_rag.vector_store import FaissVectors


@unittest.skipUnless(find_spec("faiss"), "requires the faiss extra")
class FaissVectorsTests(unittest.TestCase):
    def test_scores_only_supplied_positions_in_request_order(self):
        index = FaissVectors(2)
        index.add(["public", "staff"], np.array([[0.6, 0.8], [1.0, 0.0]]))
        index.add(["other"], np.array([[0.8, 0.6]]))
        scores = index.scores(np.array([1.0, 0.0]), ["other", "public", "public"])
        np.testing.assert_allclose(scores, [0.8, 0.6, 0.6])
