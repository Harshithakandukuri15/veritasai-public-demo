import time
from collections import Counter
from statistics import mean

from src.agents.utils import evidence_text
from src.verification.uncertainty import (
    classify_evidence,
)


def aggregate_evidence(results, config):
    unique = {}

    for item in results:
        paper_id = item["paper_id"]

        if paper_id in unique:
            raise ValueError(
                "Duplicate paper in verification results"
            )

        unique[paper_id] = item

    counts = Counter(
        item["classification"]
        for item in unique.values()
    )

    support = counts["SUPPORTS"]
    conflict = counts["CONTRADICTS"]

    enough_support = (
        support >= config["minimum_supporting_sources"]
    )

    enough_conflict = (
        conflict >= config["minimum_conflicting_sources"]
    )

    if support > 0 and conflict > 0:
        verdict = "MIXED_EVIDENCE"

    elif enough_conflict:
        verdict = "CONTRADICTORY_EVIDENCE"

    elif enough_support:
        verdict = "SUPPORTING_EVIDENCE"

    else:
        verdict = "INSUFFICIENT_EVIDENCE"

    return {
        "verdict": verdict,
        "unique_sources": len(unique),
        "supporting_sources": support,
        "contradicting_sources": conflict,
        "neutral_sources": counts["NEUTRAL"],
        "uncertain_sources": counts["UNCERTAIN"],
        "mean_model_entropy": (
            float(mean(
                item["uncertainty_entropy"]
                for item in unique.values()
            ))
            if unique
            else None
        ),
        "conflicting_evidence_detected": (
            support > 0 and conflict > 0
        ),
        "independent_source_count_verified": False,
        "scientific_truth_established": False,
    }


class EvidenceVerifier:
    def __init__(self, engine, config):
        self.engine = engine
        self.config = config

    def verify(self, claim, evidence):
        started = time.perf_counter()

        if not isinstance(claim, str):
            raise ValueError("Claim must be a string")

        claim = claim.strip()

        if not claim:
            raise ValueError("Research claim is empty")

        if len(claim) > 2000:
            raise ValueError("Research claim is too long")

        selected = {}

        for item in evidence:
            paper_id = item.get("paper_id")
            text = evidence_text(item)

            if (
                not paper_id
                or not text
                or not item.get("url")
                or not item.get("title")
            ):
                continue

            selected.setdefault(
                paper_id,
                {
                    **item,
                    "text": text,
                },
            )

        sources = list(selected.values())

        pairs = [
            (item["text"], claim)
            for item in sources
        ]

        predictions = self.engine.predict(pairs)

        if len(predictions) != len(sources):
            raise ValueError(
                "Evidence and prediction count mismatch"
            )

        results = []

        for index, (item, prediction) in enumerate(
            zip(sources, predictions),
            start=1,
        ):
            classification = classify_evidence(
                prediction,
                threshold=self.config[
                    "classification_threshold"
                ],
            )

            results.append({
                "citation_id": f"S{index}",
                "paper_id": item["paper_id"],
                "title": item["title"],
                "url": item["url"],
                "evidence_text": item["text"],
                "evidence_scope": "abstract",
                **classification,
            })

        summary = aggregate_evidence(
            results,
            self.config,
        )

        return {
            "claim": claim,
            "model": self.config["model_name"],
            "summary": summary,
            "evidence": results,
            "execution_seconds": round(
                time.perf_counter() - started,
                3,
            ),
            "limitations": [
                "NLI predictions are model estimates.",
                "Model probabilities are not calibrated truth probabilities.",
                "Entropy measures model-output uncertainty only.",
                "Scientific evidence is limited to abstracts.",
                "Retrieved papers may not be independent.",
                "The model may truncate long input pairs.",
                "Contradiction predictions require human scientific review.",
            ],
        }
