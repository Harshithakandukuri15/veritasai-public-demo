import json
import hashlib

import numpy as np

from src.settings import PROJECT_ROOT
from src.embeddings.engine import EmbeddingEngine
from src.embeddings.vector_index import VectorIndex
from src.retrieval.keyword import KeywordRetriever
from src.retrieval.fusion import reciprocal_rank_fusion


def file_hash(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def matches_filters(
    record,
    topic=None,
    category=None,
    year_from=None,
    year_to=None,
):
    if topic and topic not in record["topics"]:
        return False

    if category and category not in record["categories"]:
        return False

    year = int(record["published"][:4])

    if year_from is not None and year < year_from:
        return False

    if year_to is not None and year > year_to:
        return False

    return True


def diversify(ranked_indices, metadata, top_k):
    selected = []
    seen = set()

    for index in ranked_indices:
        paper_id = metadata[index]["paper_id"]

        if paper_id in seen:
            continue

        seen.add(paper_id)
        selected.append(index)

        if len(selected) >= top_k:
            break

    return selected


class HybridRetriever:
    def __init__(
        self,
        vectors,
        metadata,
        encoder,
        config,
    ):
        index = VectorIndex(vectors, metadata)

        self.vectors = index.vectors
        self.metadata = index.metadata
        self.encoder = encoder
        self.config = config

        if not self.metadata:
            raise ValueError("Empty retrieval index")

        self.keyword = KeywordRetriever([
            item["embedding_text"]
            for item in self.metadata
        ])

    @classmethod
    def from_project(cls):
        directory = PROJECT_ROOT / "data/indexes"

        manifest = json.loads(
            (directory / "index_manifest.json")
            .read_text(encoding="utf-8")
        )

        vector_path = (
            directory / "scientific_embeddings.npy"
        )

        metadata_path = (
            directory / "vector_metadata.jsonl"
        )

        corpus_path = (
            PROJECT_ROOT
            / "data/raw/scientific_papers.jsonl"
        )

        for path, key in [
            (vector_path, "vectors_sha256"),
            (metadata_path, "metadata_sha256"),
            (corpus_path, "corpus_sha256"),
        ]:
            if file_hash(path) != manifest[key]:
                raise ValueError(
                    f"Index integrity failure: {path.name}"
                )

        vectors = np.load(
            vector_path,
            allow_pickle=False,
        )

        metadata = [
            json.loads(line)
            for line in metadata_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        if vectors.shape != (
            manifest["vector_count"],
            manifest["dimensions"],
        ):
            raise ValueError("Manifest shape mismatch")

        config = json.loads(
            (PROJECT_ROOT / "config/retrieval.json")
            .read_text(encoding="utf-8")
        )

        model_config = manifest["config"]

        encoder = EmbeddingEngine(
            model_name=manifest["model"],
            device=model_config["device"],
            batch_size=model_config["batch_size"],
            cpu_threads=model_config["cpu_threads"],
            max_sequence_length=(
                model_config["max_sequence_length"]
            ),
        )

        if encoder.dimensions != vectors.shape[1]:
            raise ValueError("Encoder dimension mismatch")

        return cls(
            vectors,
            metadata,
            encoder,
            config,
        )

    def search(
        self,
        query,
        top_k=None,
        mode="hybrid",
        topic=None,
        category=None,
        year_from=None,
        year_to=None,
        unique_papers=True,
    ):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        if mode not in {
            "keyword", "semantic", "hybrid"
        }:
            raise ValueError("Unknown retrieval mode")

        if top_k is None:
            top_k = self.config["top_k"]

        if top_k <= 0:
            raise ValueError("Invalid top_k")

        if (
            year_from is not None
            and year_to is not None
            and year_from > year_to
        ):
            raise ValueError("Invalid year range")

        allowed = [
            index
            for index, record in enumerate(self.metadata)
            if matches_filters(
                record,
                topic,
                category,
                year_from,
                year_to,
            )
        ]

        if not allowed:
            return []

        pool = max(
            top_k,
            self.config["candidate_pool"],
        )

        semantic_scores = None
        keyword_scores = None
        semantic_ranking = []
        keyword_ranking = []

        if mode in {"semantic", "hybrid"}:
            query_vector = np.asarray(
                self.encoder.encode([query])[0],
                dtype=np.float32,
            )

            if query_vector.shape != (
                self.vectors.shape[1],
            ):
                raise ValueError(
                    "Query embedding dimension mismatch"
                )

            norm = np.linalg.norm(query_vector)

            if (
                not np.isfinite(query_vector).all()
                or norm == 0
            ):
                raise ValueError("Invalid query embedding")

            semantic_scores = (
                self.vectors @ (query_vector / norm)
            )

            semantic_ranking = sorted(
                allowed,
                key=lambda index: (
                    -float(semantic_scores[index]),
                    index,
                ),
            )

        if mode in {"keyword", "hybrid"}:
            keyword_scores = self.keyword.scores(query)

            matched = set(
                self.keyword.matching_indices(query)
            )

            keyword_ranking = sorted(
                [
                    index
                    for index in allowed
                    if index in matched
                ],
                key=lambda index: (
                    -float(keyword_scores[index]),
                    index,
                ),
            )

        if mode == "hybrid":
            fused = reciprocal_rank_fusion(
                [
                    semantic_ranking[:pool],
                    keyword_ranking[:pool],
                ],
                weights=[
                    self.config["semantic_weight"],
                    self.config["keyword_weight"],
                ],
                constant=self.config["rrf_constant"],
            )

            ranking = [
                index for index, score in fused
            ]

            final_scores = dict(fused)

        elif mode == "semantic":
            ranking = semantic_ranking

            final_scores = {
                index: float(semantic_scores[index])
                for index in ranking
            }

        else:
            ranking = keyword_ranking

            final_scores = {
                index: float(keyword_scores[index])
                for index in ranking
            }

        if unique_papers:
            selected = diversify(
                ranking,
                self.metadata,
                top_k,
            )
        else:
            selected = ranking[:top_k]

        results = []

        for rank, index in enumerate(
            selected, start=1
        ):
            record = self.metadata[index]

            results.append({
                "rank": rank,
                "citation_id": f"S{rank}",
                "paper_id": record["paper_id"],
                "chunk_id": record["chunk_id"],
                "title": record["title"],
                "text": record["text"],
                "authors": record["authors"],
                "published": record["published"],
                "url": record["url"],
                "topics": record["topics"],
                "categories": record["categories"],
                "evidence_scope": "abstract",
                "retrieval_mode": mode,
                "score": float(final_scores[index]),
                "semantic_score": (
                    float(semantic_scores[index])
                    if semantic_scores is not None
                    else None
                ),
                "keyword_score": (
                    float(keyword_scores[index])
                    if keyword_scores is not None
                    else None
                ),
            })

        return results
