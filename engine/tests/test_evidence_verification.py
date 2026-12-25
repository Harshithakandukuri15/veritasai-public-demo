import math

import pytest

from src.verification.uncertainty import (
    normalized_entropy,
    classify_evidence,
    validate_probabilities,
)
from src.verification.verifier import (
    EvidenceVerifier,
    aggregate_evidence,
)
from src.verification.evaluation import evaluate_model
from src.verification.workflow import VerifiedResearchWorkflow


CONFIG = {
    "model_name": "test-model",
    "classification_threshold": 0.75,
    "minimum_supporting_sources": 2,
    "minimum_conflicting_sources": 1,
}


SUPPORT = {
    "entailment": 0.95,
    "contradiction": 0.02,
    "neutral": 0.03,
}

CONFLICT = {
    "entailment": 0.02,
    "contradiction": 0.95,
    "neutral": 0.03,
}

NEUTRAL = {
    "entailment": 0.05,
    "contradiction": 0.05,
    "neutral": 0.90,
}

UNCERTAIN = {
    "entailment": 0.40,
    "contradiction": 0.30,
    "neutral": 0.30,
}


class FakeEngine:
    def __init__(self, predictions=None):
        self.predictions = predictions

    def predict(self, pairs):
        if self.predictions is not None:
            return self.predictions[:len(pairs)]

        return [
            SUPPORT.copy()
            for _ in pairs
        ]


def sample_evidence(count=3):
    return [
        {
            "paper_id": f"paper-{index}",
            "title": f"Scientific paper {index}",
            "url": f"https://example.org/{index}",
            "text": "Scientific evidence supports retrieval.",
        }
        for index in range(count)
    ]


def verify(predictions=None, count=3):
    return EvidenceVerifier(
        FakeEngine(predictions),
        CONFIG,
    ).verify(
        "Retrieval can support research.",
        sample_evidence(count),
    )


def test_zero_entropy():
    assert normalized_entropy({
        "entailment": 1.0,
        "contradiction": 0.0,
        "neutral": 0.0,
    }) == 0.0


def test_maximum_entropy():
    assert normalized_entropy({
        "entailment": 1 / 3,
        "contradiction": 1 / 3,
        "neutral": 1 / 3,
    }) == pytest.approx(1.0)


def test_entropy_range():
    assert 0 <= normalized_entropy(SUPPORT) <= 1


def test_uncertain_has_higher_entropy():
    assert (
        normalized_entropy(UNCERTAIN)
        > normalized_entropy(SUPPORT)
    )


def test_missing_probability_class():
    with pytest.raises(ValueError):
        validate_probabilities({
            "entailment": 1.0
        })


def test_invalid_probability_sum():
    with pytest.raises(ValueError):
        validate_probabilities({
            "entailment": 0.8,
            "contradiction": 0.8,
            "neutral": 0.8,
        })


def test_negative_probability():
    with pytest.raises(ValueError):
        validate_probabilities({
            "entailment": 0.8,
            "contradiction": -0.1,
            "neutral": 0.3,
        })


def test_nan_probability():
    with pytest.raises(ValueError):
        validate_probabilities({
            "entailment": math.nan,
            "contradiction": 0.5,
            "neutral": 0.5,
        })


def test_support_classification():
    assert classify_evidence(
        SUPPORT
    )["classification"] == "SUPPORTS"


def test_contradiction_classification():
    assert classify_evidence(
        CONFLICT
    )["classification"] == "CONTRADICTS"


def test_neutral_classification():
    assert classify_evidence(
        NEUTRAL
    )["classification"] == "NEUTRAL"


def test_uncertain_classification():
    assert classify_evidence(
        UNCERTAIN
    )["classification"] == "UNCERTAIN"


def test_invalid_threshold():
    with pytest.raises(ValueError):
        classify_evidence(SUPPORT, 0.2)


def test_supporting_verdict():
    assert verify()["summary"]["verdict"] == (
        "SUPPORTING_EVIDENCE"
    )


def test_contradictory_verdict():
    result = verify([
        CONFLICT,
        CONFLICT,
        NEUTRAL,
    ])

    assert result["summary"]["verdict"] == (
        "CONTRADICTORY_EVIDENCE"
    )


def test_mixed_verdict():
    result = verify([
        SUPPORT,
        CONFLICT,
        NEUTRAL,
    ])

    assert result["summary"]["verdict"] == (
        "MIXED_EVIDENCE"
    )


def test_conflicting_evidence_flag():
    result = verify([
        SUPPORT,
        CONFLICT,
        NEUTRAL,
    ])

    assert result["summary"][
        "conflicting_evidence_detected"
    ]


def test_insufficient_verdict():
    result = verify([
        NEUTRAL,
        UNCERTAIN,
        NEUTRAL,
    ])

    assert result["summary"]["verdict"] == (
        "INSUFFICIENT_EVIDENCE"
    )


def test_single_support_insufficient():
    assert verify(
        count=1
    )["summary"]["verdict"] == (
        "INSUFFICIENT_EVIDENCE"
    )


def test_empty_evidence():
    result = verify(count=0)

    assert result["summary"]["unique_sources"] == 0
    assert result["summary"]["mean_model_entropy"] is None


def test_empty_claim():
    verifier = EvidenceVerifier(
        FakeEngine(),
        CONFIG,
    )

    with pytest.raises(ValueError):
        verifier.verify("", sample_evidence())


def test_non_string_claim():
    verifier = EvidenceVerifier(
        FakeEngine(),
        CONFIG,
    )

    with pytest.raises(ValueError):
        verifier.verify(None, sample_evidence())


def test_long_claim():
    verifier = EvidenceVerifier(
        FakeEngine(),
        CONFIG,
    )

    with pytest.raises(ValueError):
        verifier.verify(
            "a" * 2001,
            sample_evidence(),
        )


def test_duplicate_evidence_removed():
    verifier = EvidenceVerifier(
        FakeEngine(),
        CONFIG,
    )

    evidence = sample_evidence()

    result = verifier.verify(
        "Scientific claim",
        evidence + [evidence[0]],
    )

    assert result["summary"]["unique_sources"] == 3


def test_invalid_evidence_skipped():
    verifier = EvidenceVerifier(
        FakeEngine(),
        CONFIG,
    )

    result = verifier.verify(
        "Scientific claim",
        [{"paper_id": "invalid"}],
    )

    assert not result["evidence"]


def test_prediction_count_mismatch():
    with pytest.raises(ValueError):
        verify([SUPPORT], count=3)


def test_citation_metadata_preserved():
    result = verify()

    original = sample_evidence()[0]
    evidence = result["evidence"][0]

    assert evidence["paper_id"] == original["paper_id"]
    assert evidence["url"] == original["url"]
    assert evidence["title"] == original["title"]


def test_original_evidence_preserved():
    assert verify()["evidence"][0]["evidence_text"] == (
        sample_evidence()[0]["text"]
    )


def test_citation_identifiers_unique():
    evidence = verify()["evidence"]

    assert len({
        item["citation_id"]
        for item in evidence
    }) == len(evidence)


def test_evidence_scope():
    assert verify()["evidence"][0]["evidence_scope"] == "abstract"


def test_no_truth_guarantee():
    assert not verify()["summary"][
        "scientific_truth_established"
    ]


def test_no_independence_guarantee():
    assert not verify()["summary"][
        "independent_source_count_verified"
    ]


def test_duplicate_aggregation_rejected():
    item = verify()["evidence"][0]

    with pytest.raises(ValueError):
        aggregate_evidence(
            [item, item],
            CONFIG,
        )


def test_source_counts():
    result = verify([
        SUPPORT,
        CONFLICT,
        NEUTRAL,
    ])["summary"]

    assert result["supporting_sources"] == 1
    assert result["contradicting_sources"] == 1
    assert result["neutral_sources"] == 1


def test_uncertainty_source_count():
    result = verify([
        UNCERTAIN,
        UNCERTAIN,
        UNCERTAIN,
    ])

    assert result["summary"]["uncertain_sources"] == 3


def test_model_evaluation_accuracy():
    examples = [
        {
            "premise": "Evidence",
            "hypothesis": "Claim",
            "expected": "entailment",
        }
    ]

    result = evaluate_model(
        FakeEngine(),
        examples,
    )

    assert result["accuracy"] == 1.0


def test_model_evaluation_confusion_matrix():
    examples = [
        {
            "premise": "Evidence",
            "hypothesis": "Claim",
            "expected": "entailment",
        }
    ]

    result = evaluate_model(
        FakeEngine(),
        examples,
    )

    assert len(result["confusion_matrix"]) == 3


class FakeWorkflow:
    def run(self, question):
        return {
            "question": question,
            "status": "COMPLETED",
            "evidence": sample_evidence(),
        }


def test_integrated_verification_workflow():
    workflow = VerifiedResearchWorkflow(
        FakeWorkflow(),
        EvidenceVerifier(
            FakeEngine(),
            CONFIG,
        ),
    )

    result = workflow.run(
        "Research question",
        ["Claim one", "Claim two"],
    )

    assert len(result["claim_assessments"]) == 2


def test_missing_claims_rejected():
    workflow = VerifiedResearchWorkflow(
        FakeWorkflow(),
        EvidenceVerifier(
            FakeEngine(),
            CONFIG,
        ),
    )

    with pytest.raises(ValueError):
        workflow.run("Research question", [])


def test_limitations_present():
    assert verify()["limitations"]
