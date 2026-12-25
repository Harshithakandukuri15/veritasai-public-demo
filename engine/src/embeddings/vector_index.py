import numpy as np


class VectorIndex:
    def __init__(self, vectors, metadata):
        self.vectors = np.asarray(
            vectors,
            dtype=np.float32,
        )

        self.metadata = list(metadata)

        if self.vectors.ndim != 2:
            raise ValueError("Vectors must be two-dimensional")

        if len(self.vectors) != len(self.metadata):
            raise ValueError("Vector and metadata counts differ")

        if not np.isfinite(self.vectors).all():
            raise ValueError("Non-finite embedding detected")

        if len(self.vectors):
            norms = np.linalg.norm(
                self.vectors,
                axis=1,
            )

            if not np.allclose(
                norms, 1.0, atol=1e-4
            ):
                raise ValueError(
                    "Index requires normalized vectors"
                )

    def search(self, query_vector, top_k=5):
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query = np.asarray(
            query_vector,
            dtype=np.float32,
        ).reshape(-1)

        if len(query) != self.vectors.shape[1]:
            raise ValueError("Query dimension mismatch")

        if not np.isfinite(query).all():
            raise ValueError("Invalid query vector")

        norm = np.linalg.norm(query)

        if norm == 0:
            raise ValueError("Query vector cannot be zero")

        query = query / norm

        scores = self.vectors @ query

        indices = np.argsort(
            -scores,
            kind="stable",
        )[:top_k]

        results = []

        for rank, index in enumerate(indices, start=1):
            results.append({
                **self.metadata[int(index)],
                "rank": rank,
                "semantic_score": float(scores[index]),
            })

        return results
