import math


LABELS = {
    "entailment",
    "contradiction",
    "neutral",
}


def validate_probabilities(probabilities):
    if set(probabilities) != LABELS:
        raise ValueError("Invalid NLI classes")

    values = list(probabilities.values())

    if any(
        not math.isfinite(value)
        or value < 0
        or value > 1
        for value in values
    ):
        raise ValueError("Invalid probabilities")

    if not math.isclose(
        sum(values),
        1.0,
        abs_tol=1e-6,
    ):
        raise ValueError("Probabilities must sum to one")


def normalized_entropy(probabilities):
    validate_probabilities(probabilities)

    entropy = -sum(
        value * math.log(value)
        for value in probabilities.values()
        if value > 0
    )

    return min(
        1.0,
        max(
            0.0,
            entropy / math.log(3),
        ),
    )


def classify_evidence(
    probabilities,
    threshold=0.75,
):
    validate_probabilities(probabilities)

    if not 0.5 < threshold <= 1:
        raise ValueError("Invalid classification threshold")

    label = max(
        probabilities,
        key=probabilities.get,
    )

    score = probabilities[label]

    if score < threshold:
        classification = "UNCERTAIN"
    elif label == "entailment":
        classification = "SUPPORTS"
    elif label == "contradiction":
        classification = "CONTRADICTS"
    else:
        classification = "NEUTRAL"

    return {
        "classification": classification,
        "predicted_label": label,
        "model_score": float(score),
        "uncertainty_entropy": float(
            normalized_entropy(probabilities)
        ),
        "probabilities": probabilities,
    }
