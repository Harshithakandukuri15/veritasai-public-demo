import pytest

from src.agents.utils import (
    terms,
    sentences,
    lexical_coverage,
    evidence_text,
)
from src.agents.planner import create_plan
from src.agents.workflow import ResearchWorkflow
from src.agents.supervisor import supervise


CONFIG = {
    "retrieval_top_k": 5,
    "minimum_sources": 3,
    "maximum_question_length": 2000,
    "maximum_evidence_sentences": 2,
    "minimum_query_term_coverage": 0.15,
    "enable_graph_retrieval": True,
    "maximum_retrieval_attempts": 2,
    "synthesis_mode": "extractive",
    "llm_enabled": False,
}


class FakeRetriever:
    def __init__(self, count=5, irrelevant=False):
        self.count = count
        self.irrelevant = irrelevant
        self.calls = 0

    def search(self, query, top_k=5, **kwargs):
        self.calls += 1

        text = (
            "Marine organisms inhabit ocean environments."
            if self.irrelevant
            else "Scientific retrieval supports evidence analysis. "
                 "Research systems retrieve relevant documents."
        )

        return [
            {
                "paper_id": f"paper-{index}",
                "title": f"Research paper {index}",
                "url": f"https://example.org/paper/{index}",
                "text": text,
                "score": 1.0 / (index + 1),
            }
            for index in range(
                min(self.count, top_k)
            )
        ]


def workflow(count=5, irrelevant=False, **changes):
    config = {**CONFIG, **changes}

    return ResearchWorkflow(
        FakeRetriever(count, irrelevant),
        FakeRetriever(count, irrelevant),
        config,
    )


def run(count=5, irrelevant=False, **changes):
    return workflow(
        count,
        irrelevant,
        **changes,
    ).run("Scientific retrieval and evidence analysis")


def test_term_extraction():
    assert "retrieval" in terms("The retrieval system")


def test_sentence_split():
    assert len(sentences("First sentence. Second sentence.")) == 2


def test_empty_sentences():
    assert sentences("") == []


def test_lexical_coverage():
    assert lexical_coverage(
        "retrieval evidence",
        "retrieval evidence",
    ) == 1.0


def test_zero_coverage():
    assert lexical_coverage(
        "retrieval",
        "ocean",
    ) == 0.0


def test_empty_query_terms():
    assert lexical_coverage("the", "evidence") == 0.0


def test_evidence_text():
    assert evidence_text({"text": "Evidence"}) == "Evidence"


def test_alternate_evidence_field():
    assert evidence_text({"chunk_text": "Evidence"}) == "Evidence"


def test_missing_evidence_text():
    assert evidence_text({}) == ""


def test_planner_keywords():
    result = create_plan(
        {"question": "Scientific evidence"},
        CONFIG,
    )

    assert "evidence" in result["plan"]["keywords"]


def test_empty_question():
    with pytest.raises(ValueError):
        workflow().run("")


def test_non_string_question():
    with pytest.raises(ValueError):
        workflow().run(None)


def test_long_question():
    with pytest.raises(ValueError):
        workflow().run("a" * 2001)


def test_no_search_terms():
    with pytest.raises(ValueError):
        workflow().run("the and or")


def test_workflow_completed():
    assert run()["status"] == "COMPLETED"


def test_six_specialized_agents():
    result = run()

    assert len({
        item["agent"]
        for item in result["trace"]
    }) == 6


def test_agent_execution_order():
    assert [
        item["agent"]
        for item in run()["trace"]
    ] == [
        "research_planner",
        "retrieval_agent",
        "evidence_analyst",
        "critic_agent",
        "synthesis_agent",
        "supervisor_agent",
    ]


def test_no_unnecessary_retry():
    assert run()["attempts"] == 1


def test_insufficient_evidence_retry():
    assert run(count=1)["attempts"] == 2


def test_retry_limit():
    result = run(
        count=1,
        maximum_retrieval_attempts=1,
    )

    assert result["attempts"] == 1


def test_limited_evidence_status():
    assert run(count=1)["status"] == "LIMITED_EVIDENCE"


def test_empty_retrieval():
    result = run(count=0)

    assert result["status"] == "LIMITED_EVIDENCE"
    assert result["citations"] == []


def test_irrelevant_evidence():
    result = run(irrelevant=True)

    assert result["status"] == "LIMITED_EVIDENCE"
    assert not result["citations"]


def test_unique_papers_after_retry():
    result = run(count=2)

    identifiers = [
        item["paper_id"]
        for item in result["evidence"]
    ]

    assert len(identifiers) == len(set(identifiers))


def test_citation_generation():
    assert len(run()["citations"]) == 5


def test_citation_ids_unique():
    citations = run()["citations"]

    assert len({
        item["citation_id"]
        for item in citations
    }) == len(citations)


def test_validation_checks():
    assert all(run()["validation"].values())


def test_extractive_grounding():
    result = run()

    assert result["validation"]["excerpts_grounded"]


def test_invalid_citation_detected():
    result = run()
    result["answer"] += "\n[S999]"

    assert supervise(result)["status"] == "VALIDATION_FAILED"


def test_modified_source_detected():
    result = run()
    result["citations"][0]["url"] = "https://invalid.example"

    assert supervise(result)["status"] == "VALIDATION_FAILED"


def test_fabricated_excerpt_detected():
    result = run()

    result["analysis"]["findings"][0]["excerpts"] = [
        "Fabricated scientific evidence."
    ]

    assert supervise(result)["status"] == "VALIDATION_FAILED"


def test_limitations_present():
    assert run()["limitations"]


def test_hybrid_only_workflow():
    result = run(enable_graph_retrieval=False)

    assert result["trace"][1]["details"]["mode"] == "hybrid"


def test_execution_trace_duration():
    assert all(
        item["duration_ms"] >= 0
        for item in run()["trace"]
    )


def test_unique_run_ids():
    instance = workflow()

    assert instance.run(
        "scientific retrieval"
    )["run_id"] != instance.run(
        "scientific retrieval"
    )["run_id"]


def test_mermaid_export():
    assert "planner" in workflow().mermaid()


def test_invalid_retry_configuration():
    with pytest.raises(ValueError):
        workflow(maximum_retrieval_attempts=0)


def test_invalid_source_configuration():
    with pytest.raises(ValueError):
        workflow(minimum_sources=0)


def test_invalid_retrieval_capacity():
    with pytest.raises(ValueError):
        workflow(retrieval_top_k=1)
