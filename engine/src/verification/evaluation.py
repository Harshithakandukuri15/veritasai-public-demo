from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


LABELS = [
    "contradiction",
    "entailment",
    "neutral",
]


def evaluate_model(engine, examples):
    predictions = engine.predict([
        (
            item["premise"],
            item["hypothesis"],
        )
        for item in examples
    ])

    if len(predictions) != len(examples):
        raise ValueError("Evaluation count mismatch")

    expected = [
        item["expected"]
        for item in examples
    ]

    predicted = [
        max(item, key=item.get)
        for item in predictions
    ]

    details = [
        {
            **example,
            "predicted": label,
            "correct": example["expected"] == label,
            "probabilities": probabilities,
        }
        for example, label, probabilities in zip(
            examples,
            predicted,
            predictions,
        )
    ]

    metrics = classification_report(
        expected,
        predicted,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )

    return {
        "evaluation_type": "handwritten_controlled_smoke_test",
        "examples": len(examples),
        "accuracy": float(
            accuracy_score(expected, predicted)
        ),
        "macro_f1": float(
            metrics["macro avg"]["f1-score"]
        ),
        "labels": LABELS,
        "confusion_matrix": confusion_matrix(
            expected,
            predicted,
            labels=LABELS,
        ).tolist(),
        "classification_report": metrics,
        "results": details,
        "limitation": (
            "A small synthetic evaluation does not establish "
            "scientific-domain verification accuracy."
        ),
    }
