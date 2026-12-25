import networkx as nx
import pytest

from src.knowledge_graph.concepts import (
    extract_concepts,
)
from src.knowledge_graph.builder import (
    node_id,
    build_graph,
    graph_statistics,
    shared_relationships,
)
from src.knowledge_graph.storage import (
    export_graph,
    load_graph,
)
from src.knowledge_graph.retriever import (
    GraphRetriever,
    normalize_scores,
)


def sample_papers():
    return [
        {
            "paper_id": "p1",
            "title": "Retrieval systems",
            "abstract": "Scientific retrieval and evidence.",
            "authors": ["Author One"],
            "topics": ["rag"],
            "categories": ["cs.AI"],
            "published": "2025-01-01",
            "url": "https://arxiv.org/abs/p1",
        },
        {
            "paper_id": "p2",
            "title": "Evidence graphs",
            "abstract": "Graph evidence and retrieval.",
            "authors": ["Author One"],
            "topics": ["graphs"],
            "categories": ["cs.AI"],
            "published": "2025-02-01",
            "url": "https://arxiv.org/abs/p2",
        },
        {
            "paper_id": "p3",
            "title": "Agent reasoning",
            "abstract": "Agent planning and graph reasoning.",
            "authors": ["Author Two"],
            "topics": ["agents"],
            "categories": ["cs.CL"],
            "published": "2025-03-01",
            "url": "https://arxiv.org/abs/p3",
        },
    ]


def sample_graph():
    return build_graph(
        sample_papers(),
        {
            "p1": [
                {"concept": "evidence", "weight": 0.8}
            ],
            "p2": [
                {"concept": "evidence", "weight": 0.7}
            ],
            "p3": [
                {"concept": "reasoning", "weight": 0.9}
            ],
        },
    )


def test_deterministic_node_id():
    assert node_id(
        "author", "Author One"
    ) == node_id(
        "author", "Author One"
    )


def test_author_normalization():
    assert node_id(
        "author", " Author  One "
    ) == node_id(
        "author", "author one"
    )


def test_node_type_separation():
    assert node_id(
        "author", "example"
    ) != node_id(
        "concept", "example"
    )


def test_paper_identifier():
    assert node_id(
        "paper", "p1"
    ) == "paper:p1"


def test_graph_paper_count():
    stats = graph_statistics(
        sample_graph()
    )

    assert stats["node_types"]["paper"] == 3


def test_graph_author_count():
    stats = graph_statistics(
        sample_graph()
    )

    assert stats["node_types"]["author"] == 2


def test_graph_concept_count():
    stats = graph_statistics(
        sample_graph()
    )

    assert stats["node_types"]["concept"] == 2


def test_graph_no_isolates():
    assert graph_statistics(
        sample_graph()
    )["isolated_nodes"] == 0


def test_graph_duplicate_paper_rejected():
    papers = sample_papers()

    with pytest.raises(ValueError):
        build_graph(
            papers + [papers[0]],
            {},
        )


def test_author_relationship():
    graph = sample_graph()

    edge = graph[
        "paper:p1"
    ][
        node_id("author", "Author One")
    ]

    assert edge["relation"] == "AUTHORED_BY"


def test_concept_relationship():
    graph = sample_graph()

    edge = graph[
        "paper:p1"
    ][
        node_id("concept", "evidence")
    ]

    assert edge["relation"] == "MENTIONS_CONCEPT"


def test_shared_author():
    shared = shared_relationships(
        sample_graph(),
        "p1", "p2",
    )

    assert any(
        item["kind"] == "author"
        for item in shared
    )


def test_shared_concept():
    shared = shared_relationships(
        sample_graph(),
        "p1", "p2",
    )

    assert any(
        item["kind"] == "concept"
        for item in shared
    )


def test_unrelated_papers():
    assert shared_relationships(
        sample_graph(),
        "p1", "p3",
    ) == []


def test_unknown_paper():
    assert shared_relationships(
        sample_graph(),
        "p1", "unknown",
    ) == []


def test_concept_extraction():
    results = extract_concepts(
        sample_papers(),
        top_n=3,
        min_df=1,
    )

    assert set(results) == {
        "p1", "p2", "p3"
    }

    assert all(
        len(items) <= 3
        for items in results.values()
    )


def test_empty_concept_corpus():
    with pytest.raises(ValueError):
        extract_concepts([])


def test_invalid_concept_limit():
    with pytest.raises(ValueError):
        extract_concepts(
            sample_papers(),
            top_n=0,
        )


def test_graph_json_roundtrip(tmp_path):
    graph = sample_graph()

    paths = export_graph(
        graph,
        tmp_path,
    )

    restored = load_graph(
        paths["graph_json"]
    )

    assert nx.utils.graphs_equal(
        graph, restored
    )


def test_graphml_export(tmp_path):
    paths = export_graph(
        sample_graph(),
        tmp_path,
    )

    graph = nx.read_graphml(
        paths["graphml"]
    )

    assert graph.number_of_nodes() > 0
    assert graph.number_of_edges() > 0


def test_score_normalization():
    assert normalize_scores({
        "a": 2.0,
        "b": 1.0,
    }) == {
        "a": 1.0,
        "b": 0.5,
    }


def test_empty_score_normalization():
    assert normalize_scores({}) == {}


def test_zero_score_normalization():
    assert normalize_scores({
        "a": 0.0
    }) == {
        "a": 0.0
    }


class FakeRetriever:
    def search(
        self,
        query,
        top_k=5,
        mode="hybrid",
        unique_papers=True,
    ):
        return [
            {
                "paper_id": paper["paper_id"],
                "title": paper["title"],
                "text": paper["abstract"],
                "url": paper["url"],
                "score": 1.0 / rank,
            }
            for rank, paper in enumerate(
                sample_papers(),
                start=1,
            )
        ][:top_k]


def sample_retriever():
    return GraphRetriever(
        sample_graph(),
        FakeRetriever(),
        {
            "top_k": 3,
            "seed_papers": 1,
            "pagerank_alpha": 0.85,
            "graph_weight": 0.35,
            "retrieval_weight": 0.65,
        },
    )


def test_graph_retrieval():
    results = sample_retriever().search(
        "scientific evidence"
    )

    assert len(results) == 3


def test_graph_retrieval_unique_papers():
    results = sample_retriever().search(
        "scientific evidence"
    )

    assert len({
        item["paper_id"]
        for item in results
    }) == len(results)


def test_graph_retrieval_citations():
    result = sample_retriever().search(
        "evidence"
    )[0]

    assert result["citation_id"] == "S1"
    assert result["retrieval_mode"] == "graphrag"


def test_graph_score_range():
    results = sample_retriever().search(
        "evidence"
    )

    assert all(
        0 <= item["graph_score"] <= 1
        for item in results
    )


def test_graph_retrieval_top_k():
    results = sample_retriever().search(
        "evidence",
        top_k=1,
    )

    assert len(results) == 1


def test_invalid_graph_top_k():
    with pytest.raises(ValueError):
        sample_retriever().search(
            "evidence",
            top_k=0,
        )


def test_research_subgraph():
    retriever = sample_retriever()

    results = retriever.search(
        "evidence"
    )

    subgraph = retriever.research_subgraph(
        results
    )

    assert subgraph["nodes"]
    assert subgraph["edges"]


def test_subgraph_edge_integrity():
    retriever = sample_retriever()

    subgraph = retriever.research_subgraph(
        retriever.search("evidence")
    )

    identifiers = {
        item["id"]
        for item in subgraph["nodes"]
    }

    assert all(
        edge["source"] in identifiers
        and edge["target"] in identifiers
        for edge in subgraph["edges"]
    )


def test_invalid_graph_weights():
    with pytest.raises(ValueError):
        GraphRetriever(
            sample_graph(),
            FakeRetriever(),
            {
                "graph_weight": 0.8,
                "retrieval_weight": 0.8,
            },
        )
