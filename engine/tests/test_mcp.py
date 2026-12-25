import pytest

from src.mcp.service import (
    ResearchService,
    validate_query,
    validate_top_k,
    read_report,
)
from src.mcp.server import create_server


class FakeWorkflow:
    def run(self, question):
        evidence = [
            {
                "paper_id": f"paper-{index}",
                "title": f"Research paper {index}",
                "url": f"https://example.org/{index}",
                "text": "Scientific evidence.",
            }
            for index in range(5)
        ]

        return {
            "run_id": "test-run",
            "question": question,
            "status": "COMPLETED",
            "evidence": evidence,
            "answer": "Scientific research brief.",
            "citations": [],
            "validation": {"valid": True},
            "trace": [],
            "limitations": ["Abstract evidence only."],
        }


class FakeVerifier:
    def verify(self, claim, evidence):
        return {
            "claim": claim,
            "summary": {
                "unique_sources": len(evidence),
                "scientific_truth_established": False,
            },
        }


class InvalidWorkflow:
    def run(self, question):
        return {
            "status": "VALIDATION_FAILED"
        }


def service():
    return ResearchService(
        workflow=FakeWorkflow(),
        verifier=FakeVerifier(),
    )


def test_valid_query():
    assert validate_query("Research") == "Research"


def test_query_normalization():
    assert validate_query(" Research ") == "Research"


@pytest.mark.parametrize(
    "value",
    ["", " ", None, 123, "a" * 2001],
)
def test_invalid_query(value):
    with pytest.raises(ValueError):
        validate_query(value)


@pytest.mark.parametrize("value", [1, 5, 10])
def test_valid_top_k(value):
    assert validate_top_k(value) == value


@pytest.mark.parametrize(
    "value",
    [0, -1, 11, 1000, True, 2.5, "5"],
)
def test_invalid_top_k(value):
    with pytest.raises(ValueError):
        validate_top_k(value)


def test_search_results():
    result = service().search_papers(
        "Scientific research",
        3,
    )

    assert result["returned_papers"] == 3


def test_search_upper_bound():
    result = service().search_papers(
        "Scientific research",
        10,
    )

    assert result["returned_papers"] <= 10


def test_unique_papers():
    result = service().search_papers("Research")

    identifiers = [
        item["paper_id"]
        for item in result["papers"]
    ]

    assert len(identifiers) == len(set(identifiers))


def test_source_preservation():
    result = service().search_papers("Research")

    assert result["papers"][0]["url"] == (
        "https://example.org/0"
    )


def test_abstract_scope():
    result = service().search_papers("Research")

    assert result["papers"][0]["evidence_scope"] == (
        "abstract"
    )


def test_search_limitations():
    assert service().search_papers(
        "Research"
    )["limitations"]


def test_research_execution():
    result = service().research_question("Research")

    assert result["status"] == "COMPLETED"


def test_research_validation():
    result = service().research_question("Research")

    assert all(result["validation"].values())


def test_research_provenance_failure():
    instance = ResearchService(
        workflow=InvalidWorkflow()
    )

    with pytest.raises(ValueError):
        instance.research_question("Research")


def test_search_provenance_failure():
    instance = ResearchService(
        workflow=InvalidWorkflow()
    )

    with pytest.raises(ValueError):
        instance.search_papers("Research")


def test_claim_provenance_failure():
    instance = ResearchService(
        workflow=InvalidWorkflow()
    )

    with pytest.raises(ValueError):
        instance.verify_claim("Research claim")


def test_claim_verification():
    result = service().verify_claim("Research claim")

    assert result["summary"]["unique_sources"] == 5


def test_no_truth_guarantee():
    result = service().verify_claim("Research claim")

    assert not result["summary"][
        "scientific_truth_established"
    ]


def test_invalid_claim():
    with pytest.raises(ValueError):
        service().verify_claim("")


def test_report_allowlist():
    with pytest.raises(ValueError):
        read_report("../../.env")


def test_unknown_report():
    with pytest.raises(ValueError):
        read_report("unknown.json")


def test_server_creation():
    server = create_server(service())

    assert server is not None


def test_read_only_configuration():
    assert service().config["read_only"] is True


def test_transport_configuration():
    assert service().config["transport"] == "stdio"


def test_external_api_disabled():
    assert service().config[
        "external_api_enabled"
    ] is False
