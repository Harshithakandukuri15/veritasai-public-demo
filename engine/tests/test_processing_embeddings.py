import numpy as np
import pytest

from src.processing.documents import (
    normalize_text,
    split_text,
    process_paper,
)

from src.embeddings.vector_index import VectorIndex


def sample_paper():
    return {
        "paper_id": "2401.00001",
        "title": "Scientific Research",
        "abstract": " ".join(
            f"word{i}" for i in range(250)
        ),
        "authors": ["Example Author"],
        "published": "2024-01-01",
        "categories": ["cs.AI"],
        "topics": ["rag"],
        "url": "https://arxiv.org/abs/2401.00001",
        "source": "arxiv",
    }


def test_normalization():
    assert normalize_text(
        " Hello \n World "
    ) == "Hello World"


def test_empty_text():
    assert split_text("   ") == []


def test_invalid_text():
    with pytest.raises(TypeError):
        normalize_text(None)


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        split_text("hello", 0, 0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        split_text("hello", 10, 10)


def test_negative_overlap():
    with pytest.raises(ValueError):
        split_text("hello", 10, -1)


def test_short_document():
    chunks = split_text("hello world", 10, 2)
    assert len(chunks) == 1
    assert chunks[0]["word_count"] == 2


def test_chunk_size():
    chunks = split_text(
        sample_paper()["abstract"], 120, 25
    )

    assert all(
        chunk["word_count"] <= 120
        for chunk in chunks
    )


def test_chunk_overlap():
    chunks = split_text(
        sample_paper()["abstract"], 120, 25
    )

    assert (
        chunks[0]["text"].split()[-25:]
        == chunks[1]["text"].split()[:25]
    )


def test_complete_word_coverage():
    chunks = split_text(
        sample_paper()["abstract"], 120, 25
    )

    covered = set()

    for chunk in chunks:
        covered.update(
            range(
                chunk["start_word"],
                chunk["end_word"],
            )
        )

    assert covered == set(range(250))


def test_unique_chunk_ids():
    chunks = process_paper(sample_paper())

    assert len({
        chunk["chunk_id"]
        for chunk in chunks
    }) == len(chunks)


def test_deterministic_chunk_ids():
    assert (
        process_paper(sample_paper())
        == process_paper(sample_paper())
    )


def test_source_preservation():
    chunks = process_paper(sample_paper())

    assert all(
        chunk["paper_id"] == "2401.00001"
        for chunk in chunks
    )


def test_evidence_scope():
    assert all(
        chunk["evidence_scope"] == "abstract"
        for chunk in process_paper(sample_paper())
    )


def test_empty_abstract_rejected():
    paper = sample_paper()
    paper["abstract"] = ""

    with pytest.raises(ValueError):
        process_paper(paper)


def test_title_in_embedding():
    chunk = process_paper(sample_paper())[0]

    assert chunk["embedding_text"].startswith(
        "Scientific Research"
    )


def sample_index():
    return VectorIndex(
        np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
        ]),
        [
            {"chunk_id": "a"},
            {"chunk_id": "b"},
            {"chunk_id": "c"},
        ],
    )


def test_vector_search_ranking():
    results = sample_index().search(
        [1.0, 0.0], 3
    )

    assert [
        item["chunk_id"] for item in results
    ] == ["a", "b", "c"]


def test_cosine_similarity():
    result = sample_index().search(
        [2.0, 0.0], 1
    )[0]

    assert result["semantic_score"] == pytest.approx(
        1.0
    )


def test_top_k():
    assert len(
        sample_index().search([1, 0], 2)
    ) == 2


def test_top_k_larger_than_index():
    assert len(
        sample_index().search([1, 0], 100)
    ) == 3


def test_invalid_top_k():
    with pytest.raises(ValueError):
        sample_index().search([1, 0], 0)


def test_dimension_mismatch():
    with pytest.raises(ValueError):
        sample_index().search([1, 0, 0])


def test_zero_query():
    with pytest.raises(ValueError):
        sample_index().search([0, 0])


def test_nan_query():
    with pytest.raises(ValueError):
        sample_index().search([np.nan, 0])


def test_metadata_mismatch():
    with pytest.raises(ValueError):
        VectorIndex([[1, 0]], [])


def test_invalid_vectors():
    with pytest.raises(ValueError):
        VectorIndex(
            [[np.nan, 0]],
            [{"chunk_id": "a"}],
        )


def test_unnormalized_vectors():
    with pytest.raises(ValueError):
        VectorIndex(
            [[5, 0]],
            [{"chunk_id": "a"}],
        )
