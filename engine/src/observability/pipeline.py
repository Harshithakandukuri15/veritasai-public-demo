import json
import time
from pathlib import Path
from datetime import datetime, timezone

from src.settings import PROJECT_ROOT
from src.mcp.service import ResearchService
from src.observability.tracing import TraceRecorder
from src.observability.metrics import summarize_events
from src.evaluation.research_quality import evaluate_research
from src.evaluation.system_summary import (
    collect_reports,
    build_evaluation_summary,
)


QUESTIONS = [
    "How does retrieval augmented generation improve factual accuracy?",
    "How do autonomous AI agents perform complex planning?",
    "How can knowledge graphs support scientific reasoning?",
    "What methods reduce hallucinations in language models?",
    "How can scientific evidence reliability be assessed?",
]

CLAIMS = [
    "Retrieval augmented generation can improve factual accuracy.",
    "Knowledge graphs represent relationships between entities.",
    "Language models never produce incorrect information.",
    "Scientific claims always require no supporting evidence.",
    "AI systems can use external information during reasoning.",
]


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


def run():
    started = time.perf_counter()

    config = json.loads(
        (PROJECT_ROOT / "config/observability.json")
        .read_text(encoding="utf-8")
    )

    repetitions = config["benchmark_repetitions"]

    if type(repetitions) is not int:
        raise ValueError("Invalid repetitions")

    if not 1 <= repetitions <= 10:
        raise ValueError("Repetitions outside safe range")

    output = PROJECT_ROOT / "outputs/observability"
    output.mkdir(parents=True, exist_ok=True)

    reports = collect_reports()

    recorder = TraceRecorder(
        PROJECT_ROOT / "logs/phase09_execution.jsonl"
    )

    service = ResearchService()

    print(
        "Loading cached research and NLI models...",
        flush=True,
    )

    workflow = recorder.execute(
        "research_engine_startup",
        lambda: service.workflow,
    )

    verifier = recorder.execute(
        "verification_engine_startup",
        lambda: service.verifier,
    )

    quality_results = []
    research_results = []
    verification_results = []

    for repetition in range(repetitions):
        print(
            f"\nBenchmark repetition "
            f"{repetition + 1}/{repetitions}",
            flush=True,
        )

        for index, question in enumerate(QUESTIONS):
            print(
                f"Research question {index + 1}/5",
                flush=True,
            )

            research = recorder.execute(
                "research_workflow",
                workflow.run,
                question,
            )

            assert research["status"] != "VALIDATION_FAILED"

            quality = evaluate_research(research)

            assert quality["workflow_validation_passed"]
            assert quality["citation_references_valid"]
            assert quality["citation_ids_unique"]
            assert (
                quality["citations"]
                == quality["valid_citations"]
            )

            assert (
                quality["evaluated_excerpts"]
                == quality["grounded_excerpts"]
            )

            quality_results.append({
                "repetition": repetition + 1,
                "question_index": index + 1,
                **quality,
            })

            research_results.append(research)

            verification = recorder.execute(
                "claim_verification",
                verifier.verify,
                CLAIMS[index],
                research["evidence"],
            )

            assert not verification["summary"][
                "scientific_truth_established"
            ]

            for item in verification["evidence"]:
                entropy = item["uncertainty_entropy"]

                assert 0 <= entropy <= 1

                assert abs(
                    sum(item["probabilities"].values())
                    - 1
                ) < 1e-6

            verification_results.append({
                "repetition": repetition + 1,
                "claim_index": index + 1,
                "retrieval_scope": "paired_research_question",
                "assessment": verification,
            })

    print(
        "\nTesting controlled failure monitoring...",
        flush=True,
    )

    def controlled_failure():
        raise ValueError("Controlled monitoring test")

    try:
        recorder.execute(
            "controlled_failure_test",
            controlled_failure,
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Controlled failure was not raised"
        )

    controlled_errors = [
        event for event in recorder.events
        if event["operation"] == "controlled_failure_test"
    ]

    assert len(controlled_errors) == 1
    assert controlled_errors[0]["status"] == "ERROR"
    assert controlled_errors[0]["error_type"] == "ValueError"

    operational_events = [
        event for event in recorder.events
        if event["operation"] != "controlled_failure_test"
    ]

    overall = summarize_events(operational_events)

    assert overall["failed_operations"] == 0

    operation_names = sorted({
        event["operation"]
        for event in operational_events
    })

    performance = {
        name: summarize_events([
            event for event in operational_events
            if event["operation"] == name
        ])
        for name in operation_names
    }

    total_citations = sum(
        item["citations"]
        for item in quality_results
    )

    valid_citations = sum(
        item["valid_citations"]
        for item in quality_results
    )

    total_excerpts = sum(
        item["evaluated_excerpts"]
        for item in quality_results
    )

    grounded_excerpts = sum(
        item["grounded_excerpts"]
        for item in quality_results
    )

    assert total_citations > 0
    assert total_excerpts > 0
    assert total_citations == valid_citations
    assert total_excerpts == grounded_excerpts

    evaluation = build_evaluation_summary(reports)

    unique_trace_ids = {
        event["trace_id"]
        for event in recorder.events
    }

    assert len(unique_trace_ids) == len(recorder.events)

    report = {
        "status": "PASS",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "run_id": recorder.run_id,
        "benchmark_repetitions": repetitions,
        "unique_research_questions": len(QUESTIONS),
        "unique_claims": len(CLAIMS),
        "research_executions": len(research_results),
        "verification_executions": len(verification_results),
        "total_citations_evaluated": total_citations,
        "valid_citations": valid_citations,
        "citation_integrity_percent": round(
            valid_citations / total_citations * 100,
            4,
        ),
        "total_excerpts_evaluated": total_excerpts,
        "grounded_excerpts": grounded_excerpts,
        "excerpt_grounding_percent": round(
            grounded_excerpts / total_excerpts * 100,
            4,
        ),
        "operational_monitoring": overall,
        "performance_by_operation": performance,
        "controlled_failures_detected": len(controlled_errors),
        "trace_events": len(recorder.events),
        "unique_trace_ids": len(unique_trace_ids),
        "maximum_observed_process_memory_mb": max(
            max(
                event["memory_before_mb"],
                event["memory_after_mb"],
            )
            for event in recorder.events
        ),
        "previous_phase_reports_verified": len(reports),
        "paid_api_calls": 0,
        "total_seconds": round(
            time.perf_counter() - started,
            3,
        ),
        "limitations": [
            "Local single-process benchmark.",
            "Repeated queries are not independent test samples.",
            "P95 is descriptive for a small sample.",
            "Memory is sampled RSS, not continuous peak memory.",
            "CPU time is process-wide.",
            "Claim verification uses paired-question evidence.",
            "No production service availability measurement.",
            "No scientific truth guarantee.",
        ],
    }

    write_json(
        output / "evaluation_summary.json",
        evaluation,
    )

    write_json(
        output / "research_quality.json",
        quality_results,
    )

    write_json(
        output / "research_benchmark.json",
        research_results,
    )

    write_json(
        output / "verification_benchmark.json",
        verification_results,
    )

    write_json(
        output / "performance_benchmark.json",
        performance,
    )

    write_json(
        output / "execution_traces.json",
        recorder.events,
    )

    write_json(
        output / "dashboard_summary.json",
        {
            "system": "VeritasAI",
            "monitoring": report,
            "evaluation": evaluation,
            "phase_reports": reports,
        },
    )

    write_json(
        PROJECT_ROOT / "outputs/phase09_observability_report.json",
        report,
    )

    print(
        "\n========== PHASE 9 BENCHMARK REPORT ==========",
        flush=True,
    )

    print(json.dumps(report, indent=2))

    return report


if __name__ == "__main__":
    run()
