import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def extract_concepts(
    papers,
    top_n=8,
    min_df=2,
    max_features=2000,
):
    if not papers:
        raise ValueError("Empty scientific corpus")

    if top_n <= 0:
        raise ValueError("Invalid concept count")

    documents = [
        paper["title"] + " " + paper["abstract"]
        for paper in papers
    ]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=0.85,
        max_features=max_features,
        sublinear_tf=True,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9-]{2,}\b",
    )

    matrix = vectorizer.fit_transform(documents)
    features = vectorizer.get_feature_names_out()

    results = {}

    for index, paper in enumerate(papers):
        row = matrix.getrow(index)

        ranked = sorted(
            zip(row.indices, row.data),
            key=lambda item: (
                -float(item[1]),
                features[item[0]],
            ),
        )[:top_n]

        results[paper["paper_id"]] = [
            {
                "concept": str(features[column]),
                "weight": float(score),
            }
            for column, score in ranked
            if np.isfinite(score) and score > 0
        ]

    return results
