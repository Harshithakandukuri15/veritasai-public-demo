import numpy as np
import pytest

from src.retrieval.keyword import (
    tokenize,
    KeywordRetriever,
)

from src.retrieval.fusion import (
    reciprocal_rank_fusion,
)

from src.retrieval.hybrid import (
    HybridRetriever,
    matches_filters,
    diversify,
)

from src.evaluation.retrieval_metrics import (
    retrieval_metrics,
)


def test_tokenization():
    assert tokenize(
        "AI Research, 2026!"
    ) == ["ai", "research", "2026"]


def test_keyword_matching():
    retriever = KeywordRetriever([
        "apple fruit",
        "computer science",
    ])

    assert retriever.matching_indices(
        "computer"
    ) == [1]


def test_empty_keyword_corpus():
    with pytest.raises(ValueError):
        KeywordRetriever([])


def test_keyword_score_count():
    retriever = KeywordRetriever([
        "scientific research",
        "machine learning",
    ])

    assert len(
        retriever.scores("research")
    ) == 2


def test_fusion_agreement():
    results = reciprocal_rank_fusion([
        [0, 1, 2],
        [1, 2, 0],
    ])

    assert results[0][0] == 1


def test_fusion_score():
    result = reciprocal_rank_fusion(
        [[0], [0]],
        constant=60,
    )

    assert result[0][1] == pytest.approx(
        2 / 61
    )


def test_fusion_empty():
    assert reciprocal_rank_fusion(
        [[], []]
    ) == []


def test_fusion_invalid_constant():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            [[0]], constant=0
        )


def test_fusion_invalid_weights():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            [[0]], weights=[1, 2]
        )


def test_fusion_negative_weights():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            [[0]], weights=[-1]
        )


def test_fusion_duplicate_handling():
    result = reciprocal_rank_fusion(
        [[0, 0]]
    )

    assert result[0][1] == pytest.approx(
        1 / 61
    )


def record(
    paper_id,
    chunk_id,
    text,
    topic,
    year="2025",
):
    return {
        "paper_id": paper_id,
        "chunk_id": chunk_id,
        "title": text,
        "text": text,
        "embedding_text": text,
        "authors": ["Test Author"],
        "published": year + "-01-01",
        "url": "https://arxiv.org/abs/" + paper_id,
        "topics": [topic],
        "categories": ["cs.AI"],
    }


class FakeEncoder:
    def encode(self, texts):
        return np.array(
            [[1.0, 0.0] for _ in texts],
            dtype=np.float32,
        )


def sample_retriever():
    metadata = [
        record(
            "p1", "c1",
            "retrieval research",
            "rag",
        ),
        record(
            "p1", "c2",
            "retrieval evidence",
            "rag",
        ),
        record(
            "p2", "c3",
            "retrieval agents",
            "agents",
            "2024",
        ),
        record(
            "p3", "c4",
            "knowledge graphs",
            "graphs",
        ),
    ]

    vectors = [
        [1.0, 0.0],
        [1.0, 0.0],
        [0.8, 0.6],
        [0.0, 1.0],
    ]

    return HybridRetriever(
        vectors,
        metadata,
        FakeEncoder(),
        {
            "top_k": 3,
            "candidate_pool": 10,
            "semantic_weight": 1.0,
            "keyword_weight": 1.0,
            "rrf_constant": 60,
        },
    )


def test_paper_diversification():
    retriever = sample_retriever()

    assert diversify(
        [0, 1, 2, 3],
        retriever.metadata,
        3,
    ) == [0, 2, 3]


def test_topic_filter():
    item = sample_retriever().metadata[0]

    assert matches_filters(
        item, topic="rag"
    )

    assert not matches_filters(
        item, topic="agents"
    )


def test_category_filter():
    item = sample_retriever().metadata[0]

    assert matches_filters(
        item, category="cs.AI"
    )

    assert not matches_filters(
        item, category="math"
    )


def test_year_filter():
    item = sample_retriever().metadata[0]

    assert matches_filters(
        item, year_from=2025
    )

    assert not matches_filters(
        item, year_to=2024
    )


@pytest.mark.parametrize(
    "mode",
    ["keyword", "semantic", "hybrid"],
)
def test_retrieval_modes(mode):
    results = sample_retriever().search(
        "retrieval", mode=mode
    )

    assert results

    ids = [
        item["paper_id"]
        for item in results
    ]

    assert len(ids) == len(set(ids))


def test_chunk_level_retrieval():
    results = sample_retriever().search(
        "retrieval",
        mode="semantic",
        unique_papers=False,
        top_k=2,
    )

    assert [
        item["paper_id"]
        for item in results
    ] == ["p1", "p1"]


def test_metadata_filtering():
    results = sample_retriever().search(
        "retrieval",
        topic="agents",
    )

    assert len(results) == 1
    assert results[0]["paper_id"] == "p2"


def test_empty_filtered_results():
    assert sample_retriever().search(
        "research",
        topic="unknown",
    ) == []


def test_empty_keyword_results():
    assert sample_retriever().search(
        "unmatchedword",
        mode="keyword",
    ) == []


def test_citation_metadata():
    result = sample_retriever().search(
        "retrieval"
    )[0]

    assert result["citation_id"] == "S1"
    assert result["url"].startswith("https://")
    assert result["evidence_scope"] == "abstract"


def test_invalid_query():
    with pytest.raises(ValueError):
        sample_retriever().search(" ")


def test_invalid_mode():
    with pytest.raises(ValueError):
        sample_retriever().search(
            "research", mode="unknown"
        )


def test_invalid_top_k():
    with pytest.raises(ValueError):
        sample_retriever().search(
            "research", top_k=0
        )


def test_invalid_year_range():
    with pytest.raises(ValueError):
        sample_retriever().search(
            "research",
            year_from=2026,
            year_to=2020,
        )


def test_perfect_retrieval_metrics():
    metrics = retrieval_metrics(
        ["a", "b"],
        {"a", "b"},
        k=2,
    )

    assert all(
        value == pytest.approx(1.0)
        for value in metrics.values()
    )


def test_partial_retrieval_metrics():
    metrics = retrieval_metrics(
        ["x", "a"],
        {"a", "b"},
        k=2,
    )

    assert metrics["precision_at_k"] == 0.5
    assert metrics["recall_at_k"] == 0.5
    assert metrics["reciprocal_rank"] == 0.5


def test_no_relevant_results():
    metrics = retrieval_metrics(
        ["x"], {"a"}, k=1
    )

    assert all(
        value == 0.0
        for value in metrics.values()
    )


def test_metric_duplicate_handling():
    metrics = retrieval_metrics(
        ["a", "a"],
        {"a", "b"},
        k=2,
    )

    assert metrics["recall_at_k"] == 0.5


def test_empty_relevance_labels():
    with pytest.raises(ValueError):
        retrieval_metrics(
            ["a"], set()
        )
