import json
import hashlib
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from src.settings import PROJECT_ROOT
from src.processing.documents import process_paper
from src.embeddings.engine import EmbeddingEngine
from src.embeddings.vector_index import VectorIndex


def load_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def write_jsonl(path, records):
    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w", encoding="utf-8"
    ) as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                ) + "\n"
            )

    temporary.replace(path)


def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def run_pipeline():
    started = time.perf_counter()

    config = json.loads(
        (PROJECT_ROOT / "config/embeddings.json")
        .read_text(encoding="utf-8")
    )

    corpus_path = (
        PROJECT_ROOT
        / "data/raw/scientific_papers.jsonl"
    )

    papers = load_jsonl(corpus_path)

    if not papers:
        raise RuntimeError("Empty scientific corpus")

    paper_ids = [
        paper["paper_id"] for paper in papers
    ]

    assert len(paper_ids) == len(set(paper_ids))

    print(
        f"Scientific papers: {len(papers)}",
        flush=True,
    )

    chunks = []

    for paper in papers:
        chunks.extend(
            process_paper(
                paper,
                chunk_size=config["chunk_size_words"],
                overlap=config["chunk_overlap_words"],
            )
        )

    assert chunks

    chunk_ids = [
        chunk["chunk_id"] for chunk in chunks
    ]

    assert len(chunk_ids) == len(set(chunk_ids))

    assert {
        chunk["paper_id"] for chunk in chunks
    } == set(paper_ids)

    print(
        f"Generated chunks: {len(chunks)}",
        flush=True,
    )

    print(
        "Loading pretrained embedding model...",
        flush=True,
    )

    engine = EmbeddingEngine(
        model_name=config["model_name"],
        device=config["device"],
        batch_size=config["batch_size"],
        cpu_threads=config["cpu_threads"],
        max_sequence_length=(
            config["max_sequence_length"]
        ),
    )

    texts = [
        chunk["embedding_text"]
        for chunk in chunks
    ]

    token_lengths = [
        engine.token_length(text)
        for text in texts
    ]

    truncated = sum(
        length > config["max_sequence_length"]
        for length in token_lengths
    )

    print(
        "Encoding scientific documents...",
        flush=True,
    )

    embedding_started = time.perf_counter()

    vectors = engine.encode(
        texts,
        show_progress=True,
    )

    embedding_seconds = (
        time.perf_counter() - embedding_started
    )

    assert vectors.shape == (
        len(chunks),
        config["embedding_dimensions"],
    )

    assert np.isfinite(vectors).all()

    norms = np.linalg.norm(
        vectors,
        axis=1,
    )

    assert np.allclose(
        norms, 1.0, atol=1e-4
    )

    processed_dir = (
        PROJECT_ROOT / "data/processed"
    )

    index_dir = PROJECT_ROOT / "data/indexes"
    output_dir = PROJECT_ROOT / "outputs"

    for directory in (
        processed_dir,
        index_dir,
        output_dir,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    chunk_path = (
        processed_dir / "scientific_chunks.jsonl"
    )

    metadata_path = (
        index_dir / "vector_metadata.jsonl"
    )

    vector_path = (
        index_dir / "scientific_embeddings.npy"
    )

    write_jsonl(chunk_path, chunks)
    write_jsonl(metadata_path, chunks)

    temporary = vector_path.with_suffix(
        ".npy.tmp"
    )

    with temporary.open("wb") as file:
        np.save(
            file,
            vectors,
            allow_pickle=False,
        )

    temporary.replace(vector_path)

    saved_vectors = np.load(
        vector_path,
        allow_pickle=False,
    )

    saved_metadata = load_jsonl(metadata_path)

    assert np.array_equal(
        saved_vectors, vectors
    )

    assert [
        item["chunk_id"]
        for item in saved_metadata
    ] == chunk_ids

    index = VectorIndex(
        saved_vectors,
        saved_metadata,
    )

    queries = [
        "How does retrieval augmented generation improve factual accuracy?",
        "How can autonomous language model agents plan complex tasks?",
        "How can knowledge graphs support scientific reasoning?",
        "What methods reduce hallucinations in large language models?",
        "How can researchers evaluate evidence reliability?",
    ]

    retrieval_results = []

    for query in queries:
        query_vector = engine.encode(
            [query]
        )[0]

        matches = index.search(
            query_vector,
            top_k=3,
        )

        retrieval_results.append({
            "query": query,
            "results": [
                {
                    "rank": match["rank"],
                    "paper_id": match["paper_id"],
                    "title": match["title"],
                    "semantic_score": round(
                        match["semantic_score"], 6
                    ),
                    "url": match["url"],
                    "chunk_id": match["chunk_id"],
                }
                for match in matches
            ],
        })

        print("\nQUERY:", query)

        for match in matches:
            print(
                f"  {match['rank']}. "
                f"{match['title']} "
                f"[{match['semantic_score']:.4f}]"
            )

    manifest = {
        "model": config["model_name"],
        "dimensions": int(vectors.shape[1]),
        "vector_count": len(vectors),
        "normalized": True,
        "corpus_sha256": sha256_file(
            corpus_path
        ),
        "metadata_sha256": sha256_file(
            metadata_path
        ),
        "vectors_sha256": sha256_file(
            vector_path
        ),
        "config": config,
    }

    (index_dir / "index_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    report = {
        "status": "PASS",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "scientific_papers": len(papers),
        "document_chunks": len(chunks),
        "unique_chunk_ids": len(set(chunk_ids)),
        "embedding_model": config["model_name"],
        "embedding_dimensions": int(
            vectors.shape[1]
        ),
        "vectors_generated": len(vectors),
        "embedding_dtype": str(vectors.dtype),
        "embedding_file_bytes": (
            vector_path.stat().st_size
        ),
        "all_vectors_finite": True,
        "all_vectors_normalized": True,
        "paper_coverage_percent": 100.0,
        "chunks_exceeding_model_token_limit": (
            truncated
        ),
        "maximum_input_tokens": max(
            token_lengths
        ),
        "average_chunk_words": round(
            sum(
                chunk["word_count"]
                for chunk in chunks
            ) / len(chunks),
            2,
        ),
        "embedding_seconds": round(
            embedding_seconds, 4
        ),
        "chunks_per_second": round(
            len(chunks)
            / max(embedding_seconds, 1e-9),
            2,
        ),
        "semantic_queries_tested": len(queries),
        "topic_distribution": dict(
            Counter(
                topic
                for chunk in chunks
                for topic in chunk["topics"]
            )
        ),
        "total_seconds": round(
            time.perf_counter() - started, 3
        ),
        "limitations": [
            "Evidence is limited to abstracts.",
            "Similarity scores are not probabilities.",
            "Long inputs may be truncated by the model.",
            "Example retrieval queries are smoke tests, not accuracy evaluation.",
            "The vector index uses exact local cosine search."
        ],
    }

    (
        output_dir
        / "phase03_embedding_report.json"
    ).write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    (
        output_dir
        / "phase03_semantic_search.json"
    ).write_text(
        json.dumps(
            retrieval_results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n========== EMBEDDING REPORT ==========")
    print(json.dumps(report, indent=2))

    return report


if __name__ == "__main__":
    run_pipeline()
