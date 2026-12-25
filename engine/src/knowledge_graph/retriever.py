import json
import math

import networkx as nx

from src.settings import PROJECT_ROOT
from src.retrieval.hybrid import HybridRetriever
from src.knowledge_graph.builder import (
    node_id,
    shared_relationships,
)
from src.knowledge_graph.storage import (
    load_graph,
    file_hash,
)


def normalize_scores(scores):
    if not scores:
        return {}

    maximum = max(scores.values())

    if maximum <= 0:
        return {
            key: 0.0
            for key in scores
        }

    return {
        key: float(value / maximum)
        for key, value in scores.items()
    }


class GraphRetriever:
    def __init__(
        self,
        graph,
        retriever,
        config,
    ):
        self.graph = graph
        self.retriever = retriever
        self.config = config

        self.paper_nodes = {
            attributes["paper_id"]: identifier
            for identifier, attributes
            in graph.nodes(data=True)
            if attributes["kind"] == "paper"
        }

        if not self.paper_nodes:
            raise ValueError("Graph contains no papers")

        weights = [
            config["graph_weight"],
            config["retrieval_weight"],
        ]

        if any(
            not math.isfinite(value) or value < 0
            for value in weights
        ) or not math.isclose(sum(weights), 1.0):
            raise ValueError("Invalid graph fusion weights")

    @classmethod
    def from_project(cls):
        directory = (
            PROJECT_ROOT
            / "data/indexes/knowledge_graph"
        )

        graph_path = directory / "graph.json"

        manifest = json.loads(
            (directory / "manifest.json")
            .read_text(encoding="utf-8")
        )

        corpus_path = (
            PROJECT_ROOT
            / "data/raw/scientific_papers.jsonl"
        )

        if file_hash(graph_path) != manifest["graph_sha256"]:
            raise ValueError("Graph integrity failure")

        if file_hash(corpus_path) != manifest["corpus_sha256"]:
            raise ValueError("Graph corpus mismatch")

        config = json.loads(
            (
                PROJECT_ROOT
                / "config/knowledge_graph.json"
            ).read_text(encoding="utf-8")
        )

        return cls(
            load_graph(graph_path),
            HybridRetriever.from_project(),
            config,
        )

    def search(self, query, top_k=None):
        if top_k is None:
            top_k = self.config["top_k"]

        if top_k <= 0:
            raise ValueError("Invalid top_k")

        # Retrieve a broad candidate set so graph
        # expansion can rerank non-seed papers.

        candidates = self.retriever.search(
            query,
            top_k=len(self.paper_nodes),
            mode="hybrid",
            unique_papers=True,
        )

        if not candidates:
            return []

        seeds = candidates[
            :self.config["seed_papers"]
        ]

        personalization = {}

        for rank, item in enumerate(
            seeds, start=1
        ):
            identifier = self.paper_nodes.get(
                item["paper_id"]
            )

            if identifier is not None:
                personalization[identifier] = (
                    1.0 / rank
                )

        if not personalization:
            return []

        graph_scores = nx.pagerank(
            self.graph,
            alpha=self.config["pagerank_alpha"],
            personalization=personalization,
            weight="weight",
            max_iter=500,
            tol=1e-8,
        )

        paper_scores = normalize_scores({
            paper_id: graph_scores[identifier]
            for paper_id, identifier
            in self.paper_nodes.items()
        })

        retrieval_scores = normalize_scores({
            item["paper_id"]: item["score"]
            for item in candidates
        })

        evidence = {
            item["paper_id"]: item
            for item in candidates
        }

        # Obtain query-specific evidence passages
        # for papers discovered outside the initial
        # hybrid candidate pool.

        semantic_candidates = self.retriever.search(
            query,
            top_k=len(self.paper_nodes),
            mode="semantic",
            unique_papers=True,
        )

        for item in semantic_candidates:
            evidence.setdefault(
                item["paper_id"],
                item,
            )

        ranked = []

        for paper_id in self.paper_nodes:
            if paper_id not in evidence:
                continue

            retrieval_score = retrieval_scores.get(
                paper_id, 0.0
            )

            graph_score = paper_scores.get(
                paper_id, 0.0
            )

            score = (
                self.config["retrieval_weight"]
                * retrieval_score
                + self.config["graph_weight"]
                * graph_score
            )

            ranked.append(
                (paper_id, score)
            )

        ranked.sort(
            key=lambda item: (
                -item[1], item[0]
            )
        )

        seed_ids = {
            item["paper_id"]
            for item in seeds
        }

        results = []

        for rank, (paper_id, score) in enumerate(
            ranked[:top_k],
            start=1,
        ):
            relationships = []

            for seed in seeds:
                if seed["paper_id"] == paper_id:
                    continue

                shared = shared_relationships(
                    self.graph,
                    paper_id,
                    seed["paper_id"],
                )

                if shared:
                    relationships.append({
                        "related_paper_id": (
                            seed["paper_id"]
                        ),
                        "related_title": seed["title"],
                        "shared_nodes": shared,
                    })

            results.append({
                **evidence[paper_id],
                "rank": rank,
                "citation_id": f"S{rank}",
                "retrieval_mode": "graphrag",
                "score": float(score),
                "graph_score": paper_scores.get(
                    paper_id, 0.0
                ),
                "normalized_retrieval_score": (
                    retrieval_scores.get(
                        paper_id, 0.0
                    )
                ),
                "is_seed_paper": (
                    paper_id in seed_ids
                ),
                "graph_relationships": (
                    relationships[:5]
                ),
            })

        return results

    def research_subgraph(
        self,
        results,
        max_neighbors=12,
    ):
        selected = set()

        for item in results:
            identifier = self.paper_nodes.get(
                item["paper_id"]
            )

            if identifier is None:
                continue

            selected.add(identifier)

            neighbors = sorted(
                self.graph.neighbors(identifier),
                key=lambda neighbor: (
                    -self.graph[identifier][neighbor]["weight"],
                    neighbor,
                ),
            )[:max_neighbors]

            selected.update(neighbors)

        subgraph = self.graph.subgraph(selected)

        return {
            "nodes": [
                {
                    "id": identifier,
                    **attributes,
                }
                for identifier, attributes
                in subgraph.nodes(data=True)
            ],
            "edges": [
                {
                    "source": first,
                    "target": second,
                    **attributes,
                }
                for first, second, attributes
                in subgraph.edges(data=True)
            ],
        }
