import json
import pytest

from src.observability.metrics import (
    percentile,
    latency_statistics,
    summarize_events,
)

from src.observability.tracing import TraceRecorder

from src.evaluation.research_quality import (
    evaluate_research,
)

from src.evaluation.system_summary import (
    build_evaluation_summary,
)


def test_percentile_minimum():
    assert percentile([10, 20, 30], 0) == 10


def test_percentile_maximum():
    assert percentile([10, 20, 30], 100) == 30


def test_percentile_median():
    assert percentile([10, 20, 30], 50) == 20


def test_percentile_interpolation():
    assert percentile([0, 100], 95) == 95


def test_percentile_single_value():
    assert percentile([5], 95) == 5


def test_percentile_unsorted():
    assert percentile([30, 10, 20], 50) == 20


@pytest.mark.parametrize(
    "values,percentage",
    [
        ([], 95),
        ([1], -1),
        ([1], 101),
        ([float("nan")], 95),
        ([float("inf")], 95),
    ],
)
def test_invalid_percentile(values, percentage):
    with pytest.raises(ValueError):
        percentile(values, percentage)


def test_latency_statistics():
    result = latency_statistics([10, 20, 30])

    assert result["samples"] == 3
    assert result["mean_ms"] == 20
    assert result["median_ms"] == 20
    assert result["p95_ms"] == 29


@pytest.mark.parametrize(
    "values",
    [
        [],
        [-1],
        [float("nan")],
        [float("inf")],
    ],
)
def test_invalid_latency(values):
    with pytest.raises(ValueError):
        latency_statistics(values)


def test_success_rate():
    result = summarize_events([
        {"status": "SUCCESS", "duration_ms": 10},
        {"status": "ERROR", "duration_ms": 20},
    ])

    assert result["success_rate_percent"] == 50
    assert result["failed_operations"] == 1


def test_all_successful():
    result = summarize_events([
        {"status": "SUCCESS", "duration_ms": 10},
        {"status": "SUCCESS", "duration_ms": 20},
    ])

    assert result["success_rate_percent"] == 100


def test_all_failed():
    result = summarize_events([
        {"status": "ERROR", "duration_ms": 10},
    ])

    assert result["success_rate_percent"] == 0
    assert result["latency"] is None


def test_empty_events():
    with pytest.raises(ValueError):
        summarize_events([])


def test_trace_return_value(tmp_path):
    recorder = TraceRecorder(tmp_path / "trace.jsonl")

    assert recorder.execute(
        "addition",
        lambda: 2 + 3,
    ) == 5


def test_trace_success(tmp_path):
    recorder = TraceRecorder(tmp_path / "trace.jsonl")
    recorder.execute("test", lambda: True)

    assert recorder.events[0]["status"] == "SUCCESS"


def test_trace_failure(tmp_path):
    recorder = TraceRecorder(tmp_path / "trace.jsonl")

    def fail():
        raise RuntimeError("private error")

    with pytest.raises(RuntimeError):
        recorder.execute("failure", fail)

    event = recorder.events[0]

    assert event["status"] == "ERROR"
    assert event["error_type"] == "RuntimeError"


def test_trace_privacy(tmp_path):
    path = tmp_path / "trace.jsonl"
    recorder = TraceRecorder(path)

    recorder.execute(
        "private_query",
        lambda value: value,
        "sensitive-query-content",
    )

    assert "sensitive-query-content" not in path.read_text()


def test_trace_error_privacy(tmp_path):
    path = tmp_path / "trace.jsonl"
    recorder = TraceRecorder(path)

    def fail():
        raise ValueError("secret-message")

    with pytest.raises(ValueError):
        recorder.execute("test", fail)

    assert "secret-message" not in path.read_text()


def test_trace_unique_ids(tmp_path):
    recorder = TraceRecorder(tmp_path / "trace.jsonl")

    for _ in range(3):
        recorder.execute("test", lambda: True)

    assert len({
        event["trace_id"]
        for event in recorder.events
    }) == 3


def test_trace_jsonl(tmp_path):
    path = tmp_path / "trace.jsonl"
    recorder = TraceRecorder(path)

    recorder.execute("test", lambda: True)

    payload = json.loads(path.read_text().strip())

    assert payload["status"] == "SUCCESS"


def test_trace_duration(tmp_path):
    recorder = TraceRecorder(tmp_path / "trace.jsonl")
    recorder.execute("test", lambda: True)

    assert recorder.events[0]["duration_ms"] >= 0


def test_trace_memory(tmp_path):
    recorder = TraceRecorder(tmp_path / "trace.jsonl")
    recorder.execute("test", lambda: True)

    assert recorder.events[0]["memory_after_mb"] > 0


def test_trace_cpu(tmp_path):
    recorder = TraceRecorder(tmp_path / "trace.jsonl")
    recorder.execute("test", lambda: True)

    assert recorder.events[0]["cpu_time_ms"] >= 0


def test_invalid_operation(tmp_path):
    recorder = TraceRecorder(tmp_path / "trace.jsonl")

    with pytest.raises(ValueError):
        recorder.execute("", lambda: True)


def sample_research():
    return {
        "status": "COMPLETED",
        "answer": "Scientific evidence [S1]",
        "evidence": [{
            "paper_id": "paper-1",
            "title": "Research",
            "url": "https://example.org/1",
            "text": "Scientific evidence.",
        }],
        "citations": [{
            "citation_id": "S1",
            "paper_id": "paper-1",
            "title": "Research",
            "url": "https://example.org/1",
        }],
        "analysis": {
            "findings": [{
                "paper_id": "paper-1",
                "excerpts": ["Scientific evidence."],
            }],
        },
        "validation": {"valid": True},
    }


def test_citation_integrity():
    result = evaluate_research(sample_research())

    assert result["citation_integrity_percent"] == 100


def test_invalid_citation_url():
    research = sample_research()
    research["citations"][0]["url"] = "invalid"

    assert evaluate_research(
        research
    )["citation_integrity_percent"] == 0


def test_invalid_citation_title():
    research = sample_research()
    research["citations"][0]["title"] = "incorrect"

    assert evaluate_research(
        research
    )["valid_citations"] == 0


def test_unknown_paper():
    research = sample_research()
    research["citations"][0]["paper_id"] = "unknown"

    assert evaluate_research(
        research
    )["valid_citations"] == 0


def test_citation_references():
    assert evaluate_research(
        sample_research()
    )["citation_references_valid"]


def test_unknown_citation_reference():
    research = sample_research()
    research["answer"] = "Evidence [S99]"

    assert not evaluate_research(
        research
    )["citation_references_valid"]


def test_duplicate_citations():
    research = sample_research()

    research["citations"].append(
        research["citations"][0].copy()
    )

    assert not evaluate_research(
        research
    )["citation_ids_unique"]


def test_grounded_excerpts():
    assert evaluate_research(
        sample_research()
    )["excerpt_grounding_percent"] == 100


def test_fabricated_excerpt():
    research = sample_research()

    research["analysis"]["findings"][0]["excerpts"] = [
        "Fabricated evidence."
    ]

    assert evaluate_research(
        research
    )["excerpt_grounding_percent"] == 0


def test_source_coverage():
    assert evaluate_research(
        sample_research()
    )["cited_source_coverage_percent"] == 100


def test_empty_research():
    result = evaluate_research({})

    assert result["citation_integrity_percent"] is None
    assert result["excerpt_grounding_percent"] is None


def test_no_truth_guarantee():
    assert not evaluate_research(
        sample_research()
    )["scientific_truth_established"]


def test_failed_workflow_validation():
    research = sample_research()
    research["validation"] = {"valid": False}

    assert not evaluate_research(
        research
    )["workflow_validation_passed"]


def test_evaluation_summary():
    reports = {
        "retrieval": {"evaluation_queries": 10},
        "knowledge_graph": {},
        "verification": {
            "controlled_evaluation_accuracy": 0.8
        },
        "mcp": {"tools_executed": 6},
    }

    result = build_evaluation_summary(reports)

    assert result["retrieval"]["evaluation_queries"] == 10
    assert result["verification"]["accuracy"] == 0.8
    assert result["mcp"]["tools_executed"] == 6
