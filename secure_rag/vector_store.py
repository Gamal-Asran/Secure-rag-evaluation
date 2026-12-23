import numpy as np


class FaissVectors:
    def __init__(self, dimension):
        try:
            import faiss
        except ImportError as error:
            raise ImportError("install the faiss extra to use --vector-store faiss") from error
        self.faiss = faiss
        faiss.omp_set_num_threads(2)
        self.index = faiss.IndexFlatIP(dimension)
        self.positions = {}

    def __contains__(self, text):
        return text in self.positions

    def add(self, texts, vectors):
        offset = self.index.ntotal
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.positions.update((text, offset + row) for row, text in enumerate(texts))

    def scores(self, query, texts):
        # Positions come from the eligible documents, after role and source filtering.
        labels = np.array([self.positions[text] for text in texts], dtype=np.int64)
        distances = np.empty(len(labels), dtype=np.float32)
        query = np.ascontiguousarray(query, dtype=np.float32)
        self.index.compute_distance_subset(
            1, self.faiss.swig_ptr(query), len(labels),
            self.faiss.swig_ptr(distances), self.faiss.swig_ptr(labels),
        )
        return distances
