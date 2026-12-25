import json
import time
from collections import Counter
from datetime import datetime, timezone

from src.settings import PROJECT_ROOT
from src.verification.workflow import (
    VerifiedResearchWorkflow,
)
from src.verification.evaluation import evaluate_model


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(path, payload):
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def main():
    started = time.perf_counter()

    output = PROJECT_ROOT / "outputs/verification"

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "Loading research workflow and NLI model...",
        flush=True,
    )

    workflow = VerifiedResearchWorkflow.from_project()

    examples = read_json(
        PROJECT_ROOT / "config/nli_evaluation.json"
    )

    print("\n========== CONTROLLED NLI EVALUATION ==========")

    evaluation = evaluate_model(
        workflow.verifier.engine,
        examples,
    )

    write_json(
        output / "nli_evaluation.json",
        evaluation,
    )

    print("Examples:", evaluation["examples"])
    print("Accuracy:", evaluation["accuracy"])
    print("Macro F1:", evaluation["macro_f1"])

    demonstrations = read_json(
        PROJECT_ROOT / "config/verification_claims.json"
    )

    assessments = []
    runs = []

    for index, item in enumerate(
        demonstrations,
        start=1,
    ):
        print(
            f"\n========== VERIFICATION RUN {index} ==========",
            flush=True,
        )

        print(item["question"], flush=True)

        result = workflow.run(
            item["question"],
            item["claims"],
        )

        original_evidence = {
            evidence["paper_id"]: evidence
            for evidence in result["research"]["evidence"]
        }

        for assessment in result["claim_assessments"]:
            for evidence in assessment["evidence"]:
                original = original_evidence[
                    evidence["paper_id"]
                ]

                assert evidence["url"] == original["url"]
                assert evidence["title"] == original["title"]

                assert (
                    evidence["evidence_text"]
                    == original["text"]
                )

                assert 0 <= evidence["uncertainty_entropy"] <= 1

                assert abs(
                    sum(
                        evidence["probabilities"].values()
                    ) - 1
                ) < 1e-6

            assert not assessment["summary"][
                "scientific_truth_established"
            ]

            assessments.append(assessment)

            print(
                "Claim:",
                assessment["claim"],
                flush=True,
            )

            print(
                "Assessment:",
                assessment["summary"]["verdict"],
                flush=True,
            )

            print(
                "Sources:",
                assessment["summary"]["unique_sources"],
                flush=True,
            )

            print(
                "Mean model entropy:",
                assessment["summary"]["mean_model_entropy"],
                flush=True,
            )

        write_json(
            output / f"verification_run_{index:02d}.json",
            result,
        )

        runs.append(result)

    verdicts = Counter(
        item["summary"]["verdict"]
        for item in assessments
    )

    evidence_count = sum(
        len(item["evidence"])
        for item in assessments
    )

    assert len(assessments) == 10
    assert evidence_count > 0

    report = {
        "status": "PASS",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "verification_model": (
            workflow.verifier.config["model_name"]
        ),
        "research_workflows": len(runs),
        "claims_assessed": len(assessments),
        "evidence_pairs_evaluated": evidence_count,
        "unique_papers_assessed": len({
            evidence["paper_id"]
            for item in assessments
            for evidence in item["evidence"]
        }),
        "verdict_distribution": dict(verdicts),
        "conflicting_claims": sum(
            item["summary"]["conflicting_evidence_detected"]
            for item in assessments
        ),
        "controlled_evaluation_examples": evaluation["examples"],
        "controlled_evaluation_accuracy": evaluation["accuracy"],
        "controlled_evaluation_macro_f1": evaluation["macro_f1"],
        "citation_provenance_verified": True,
        "probability_integrity_verified": True,
        "uncertainty_range_verified": True,
        "scientific_truth_established": False,
        "paid_api_calls": 0,
        "total_seconds": round(
            time.perf_counter() - started,
            3,
        ),
    }

    write_json(
        output / "claim_assessments.json",
        assessments,
    )

    write_json(
        PROJECT_ROOT / "outputs/phase07_verification_report.json",
        report,
    )

    print("\n========== EVIDENCE VERIFICATION REPORT ==========")

    print(
        json.dumps(
            report,
            indent=2,
        )
    )

    return report


if __name__ == "__main__":
    main()
