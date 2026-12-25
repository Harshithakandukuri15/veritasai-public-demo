import pytest

from fastapi.testclient import TestClient

from backend.main import create_app
from backend.repository import ReportRepository


class FakeIntelligence:
    ready = True

    def search(self, query, top_k, mode):
        return {
            "query": query,
            "mode": mode,
            "requested_top_k": top_k,
            "returned_papers": 1,
            "papers": [{
                "paper_id": "test-paper",
                "title": "Scientific research",
                "url": "https://example.org/paper",
                "text": "Scientific evidence.",
            }],
        }

    def research(self, question):
        return {
            "question": question,
            "status": "COMPLETED",
            "answer": "Scientific evidence [S1]",
            "citations": [{
                "citation_id": "S1",
                "paper_id": "test-paper",
            }],
        }

    def verify(self, claim):
        return {
            "claim": claim,
            "summary": {
                "scientific_truth_established": False,
            },
        }


@pytest.fixture
def client():
    app = create_app(
        intelligence=FakeIntelligence(),
        warmup_models=False,
    )

    with TestClient(app) as instance:
        yield instance


def test_root(client):
    assert client.get("/").status_code == 200


def test_health(client):
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["status"] == "READY"


@pytest.mark.parametrize(
    "endpoint",
    [
        "overview",
        "corpus",
        "papers",
        "graph",
        "evaluation",
        "monitoring",
        "traces",
        "mcp",
        "reports",
        "runtime",
    ],
)
def test_read_endpoints(client, endpoint):
    response = client.get(
        f"/api/v1/{endpoint}"
    )

    assert response.status_code == 200


def test_swagger(client):
    assert client.get("/docs").status_code == 200


def test_openapi(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "/api/v1/search" in response.json()["paths"]


def test_corpus_count(client):
    response = client.get("/api/v1/corpus")

    assert response.json()["paper_count"] == 100


def test_pagination(client):
    response = client.get(
        "/api/v1/papers?page=1&page_size=5"
    )

    assert len(response.json()["items"]) == 5


def test_second_page(client):
    first = client.get(
        "/api/v1/papers?page=1&page_size=5"
    ).json()

    second = client.get(
        "/api/v1/papers?page=2&page_size=5"
    ).json()

    first_ids = {
        item["paper_id"] for item in first["items"]
    }

    second_ids = {
        item["paper_id"] for item in second["items"]
    }

    assert first_ids.isdisjoint(second_ids)


@pytest.mark.parametrize(
    "parameters",
    [
        "page=0",
        "page=-1",
        "page_size=0",
        "page_size=101",
    ],
)
def test_invalid_pagination(client, parameters):
    assert client.get(
        "/api/v1/papers?" + parameters
    ).status_code == 422


def test_empty_paper_search(client):
    result = client.get(
        "/api/v1/papers?query=zzzznonexistentzzzz"
    ).json()

    assert result["total"] == 0


def test_graph_integrity(client):
    result = client.get(
        "/api/v1/graph?limit=50"
    ).json()

    assert len(result["nodes"]) <= 50

    ids = {
        node["id"] for node in result["nodes"]
    }

    for edge in result["edges"]:
        assert edge["source"] in ids
        assert edge["target"] in ids


def test_invalid_graph_limit(client):
    assert client.get(
        "/api/v1/graph?limit=1000"
    ).status_code == 422


def test_known_report(client):
    assert client.get(
        "/api/v1/reports/mcp"
    ).status_code == 200


def test_unknown_report(client):
    assert client.get(
        "/api/v1/reports/unknown"
    ).status_code == 404


def test_report_allowlist():
    repository = ReportRepository()

    with pytest.raises(KeyError):
        repository.report("../../.env")


@pytest.mark.parametrize(
    "mode",
    ["keyword", "semantic", "hybrid", "graphrag"],
)
def test_search_modes(client, mode):
    response = client.post(
        "/api/v1/search",
        json={
            "query": "Scientific research",
            "mode": mode,
            "top_k": 3,
        },
    )

    assert response.status_code == 200
    assert response.json()["mode"] == mode


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "a" * 2001},
        {"query": "Research", "top_k": 0},
        {"query": "Research", "top_k": 11},
        {"query": "Research", "top_k": True},
        {"query": "Research", "mode": "invalid"},
        {"query": "Research", "unexpected": True},
        {},
    ],
)
def test_invalid_search(client, payload):
    response = client.post(
        "/api/v1/search",
        json=payload,
    )

    assert response.status_code == 422


def test_research(client):
    response = client.post(
        "/api/v1/research",
        json={"question": "How does RAG work?"},
    )

    assert response.status_code == 200
    assert response.json()["citations"]


def test_invalid_research(client):
    assert client.post(
        "/api/v1/research",
        json={"question": ""},
    ).status_code == 422


def test_verify(client):
    response = client.post(
        "/api/v1/verify",
        json={"claim": "RAG uses retrieval."},
    )

    assert response.status_code == 200

    assert not response.json()["summary"][
        "scientific_truth_established"
    ]


def test_invalid_claim(client):
    assert client.post(
        "/api/v1/verify",
        json={"claim": ""},
    ).status_code == 422


def test_request_id(client):
    response = client.get("/api/v1/health")

    assert response.headers["X-Request-ID"]


def test_response_time(client):
    response = client.get("/api/v1/health")

    assert float(
        response.headers["X-Response-Time-MS"]
    ) >= 0


def test_unique_request_ids(client):
    first = client.get("/api/v1/health")
    second = client.get("/api/v1/health")

    assert first.headers["X-Request-ID"] != (
        second.headers["X-Request-ID"]
    )


def test_allowed_cors(client):
    response = client.options(
        "/api/v1/search",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 200

    assert response.headers[
        "Access-Control-Allow-Origin"
    ] == "http://localhost:5173"


def test_rejected_cors(client):
    response = client.options(
        "/api/v1/search",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 400


def test_security_header(client):
    response = client.get("/api/v1/health")

    assert response.headers[
        "X-Content-Type-Options"
    ] == "nosniff"


def test_runtime_memory(client):
    response = client.get("/api/v1/runtime")

    assert response.json()["memory_rss_mb"] > 0
