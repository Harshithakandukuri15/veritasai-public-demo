import re
import numpy as np
from rank_bm25 import BM25Okapi


def tokenize(text):
    return re.findall(
        r"[a-z0-9]+",
        text.lower(),
    )


class KeywordRetriever:
    def __init__(self, documents):
        self.documents = list(documents)

        if not self.documents:
            raise ValueError("Empty keyword corpus")

        self.tokens = [
            tokenize(document)
            for document in self.documents
        ]

        if not any(self.tokens):
            raise ValueError("Empty token corpus")

        self.model = BM25Okapi(self.tokens)

    def scores(self, query):
        tokens = tokenize(query)

        if not tokens:
            raise ValueError("Empty query")

        return np.asarray(
            self.model.get_scores(tokens),
            dtype=np.float64,
        )

    def matching_indices(self, query):
        terms = set(tokenize(query))

        return [
            index
            for index, tokens in enumerate(self.tokens)
            if terms.intersection(tokens)
        ]
