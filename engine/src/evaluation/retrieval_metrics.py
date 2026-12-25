import math


def retrieval_metrics(retrieved, relevant, k=5):
    if k <= 0:
        raise ValueError("Invalid evaluation k")

    relevant = set(relevant)

    if not relevant:
        raise ValueError("No relevance labels")

    retrieved = list(
        dict.fromkeys(retrieved)
    )[:k]

    hits = [
        int(item in relevant)
        for item in retrieved
    ]

    precision = sum(hits) / k
    recall = sum(hits) / len(relevant)

    reciprocal_rank = next(
        (
            1.0 / rank
            for rank, hit in enumerate(
                hits, start=1
            )
            if hit
        ),
        0.0,
    )

    dcg = sum(
        hit / math.log2(rank + 1)
        for rank, hit in enumerate(
            hits, start=1
        )
    )

    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(
            1,
            min(k, len(relevant)) + 1,
        )
    )

    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "reciprocal_rank": reciprocal_rank,
        "ndcg_at_k": dcg / ideal_dcg,
    }
