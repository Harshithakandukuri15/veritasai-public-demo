from collections import defaultdict


def reciprocal_rank_fusion(
    rankings,
    weights=None,
    constant=60,
):
    if constant <= 0:
        raise ValueError("RRF constant must be positive")

    if weights is None:
        weights = [1.0] * len(rankings)

    if len(weights) != len(rankings):
        raise ValueError("Ranking weight mismatch")

    if any(weight < 0 for weight in weights):
        raise ValueError("Weights cannot be negative")

    scores = defaultdict(float)

    for ranking, weight in zip(rankings, weights):
        seen = set()

        for rank, item in enumerate(ranking, start=1):
            if item in seen:
                continue

            seen.add(item)

            scores[item] += (
                weight / (constant + rank)
            )

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0]),
    )
