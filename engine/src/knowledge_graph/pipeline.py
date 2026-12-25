import json
import time
from statistics import mean, median
from datetime import datetime, timezone

import networkx as nx

from src.settings import PROJECT_ROOT
from src.knowledge_graph.concepts import (
    extract_concepts,
)
from src.knowledge_graph.builder import (
    build_graph,
    graph_statistics,
)
from src.knowledge_graph.storage import (
    export_graph,
    load_graph,
    file_hash,
)
from src.knowledge_graph.retriever import (
    GraphRetriever,
)
from src.retrieval.hybrid import HybridRetriever
from src.evaluation.retrieval_metrics import (
    retrieval_metrics,
)


def write_json(path, payload):
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def run_pipeline():
    started = time.perf_counter()

    config = json.loads(
        (
            PROJECT_ROOT
            / "config/knowledge_graph.json"
        ).read_text(encoding="utf-8")
    )

    corpus_path = (
        PROJECT_ROOT
        / "data/raw/scientific_papers.jsonl"
    )

    papers = [
        json.loads(line)
        for line in corpus_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    print(
        f"Scientific papers: {len(papers)}",
        flush=True,
    )

    concepts = extract_concepts(
        papers,
        top_n=config["concepts_per_paper"],
        min_df=config["minimum_document_frequency"],
        max_features=config["maximum_features"],
    )

    graph = build_graph(papers, concepts)

    stats = graph_statistics(graph)

    assert stats["node_types"]["paper"] == len(papers)
    assert stats["isolated_nodes"] == 0
    assert stats["edges"] > 0

    print("\n========== KNOWLEDGE GRAPH STATISTICS ==========")
    print(json.dumps(stats, indent=2))

    directory = (
        PROJECT_ROOT
        / "data/indexes/knowledge_graph"
    )

    paths = export_graph(
        graph,
        directory,
    )

    restored = load_graph(
        paths["graph_json"]
    )

    assert nx.utils.graphs_equal(
        graph, restored
    )

    graphml = nx.read_graphml(
        paths["graphml"]
    )

    assert set(graphml.nodes) == set(graph.nodes)

    assert {
        frozenset(edge)
        for edge in graphml.edges
    } == {
        frozenset(edge)
        for edge in graph.edges
    }

    write_json(
        directory / "manifest.json",
        {
            "graph_sha256": file_hash(
                paths["graph_json"]
            ),
            "corpus_sha256": file_hash(
                corpus_path
            ),
            "statistics": stats,
        },
    )

    write_json(
        directory / "concepts.json",
        concepts,
    )

    retriever = HybridRetriever.from_project()

    graph_retriever = GraphRetriever(
        restored,
        retriever,
        config,
    )

    queries = json.loads(
        (
            PROJECT_ROOT
            / "config/retrieval_evaluation.json"
        ).read_text(encoding="utf-8")
    )

    k = config["evaluation_k"]

    retriever.encoder.encode([
        "Scientific knowledge graph retrieval"
    ])

    comparisons = {}
    evaluation_results = []

    for mode in ["hybrid", "graphrag"]:
        metrics = []
        latencies = []

        print(
            f"\nEvaluating: {mode}",
            flush=True,
        )

        for item in queries:
            relevant = {
                paper["paper_id"]
                for paper in papers
                if item["topic"] in paper["topics"]
            }

            query_started = time.perf_counter()

            if mode == "hybrid":
                results = retriever.search(
                    item["query"],
                    top_k=k,
                )
            else:
                results = graph_retriever.search(
                    item["query"],
                    top_k=k,
                )

            latency = (
                time.perf_counter()
                - query_started
            ) * 1000

            identifiers = [
                result["paper_id"]
                for result in results
            ]

            assert len(identifiers) == len(
                set(identifiers)
            )

            assert len(identifiers) <= k

            scores = retrieval_metrics(
                identifiers,
                relevant,
                k=k,
            )

            metrics.append(scores)
            latencies.append(latency)

            evaluation_results.append({
                "query": item["query"],
                "mode": mode,
                "expected_topic": item["topic"],
                "metrics": scores,
                "latency_ms": round(latency, 3),
                "results": results,
            })

            print(
                f"  Precision@{k}: "
                f"{scores['precision_at_k']:.3f}"
                f" | {latency:.2f} ms",
                flush=True,
            )

        comparisons[mode] = {
            "precision_at_k": round(
                mean(
                    item["precision_at_k"]
                    for item in metrics
                ), 4
            ),
            "recall_at_k": round(
                mean(
                    item["recall_at_k"]
                    for item in metrics
                ), 4
            ),
            "mrr": round(
                mean(
                    item["reciprocal_rank"]
                    for item in metrics
                ), 4
            ),
            "ndcg_at_k": round(
                mean(
                    item["ndcg_at_k"]
                    for item in metrics
                ), 4
            ),
            "median_latency_ms": round(
                median(latencies), 3
            ),
        }

    demo_query = (
        "How can knowledge graphs and retrieval "
        "augmented generation improve evidence "
        "verification in language models?"
    )

    results = graph_retriever.search(
        demo_query,
        top_k=5,
    )

    assert results

    subgraph = graph_retriever.research_subgraph(
        results
    )

    assert subgraph["nodes"]
    assert subgraph["edges"]

    valid_ids = {
        item["paper_id"]
        for item in papers
    }

    assert all(
        item["paper_id"] in valid_ids
        for item in results
    )

    output = PROJECT_ROOT / "outputs"

    write_json(
        output / "phase05_graph_evaluation.json",
        evaluation_results,
    )

    write_json(
        output / "phase05_graph_demo.json",
        {
            "query": demo_query,
            "results": results,
            "graph": subgraph,
        },
    )

    report = {
        "status": "PASS",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "scientific_papers": len(papers),
        "graph_statistics": stats,
        "concept_assignments": sum(
            len(items)
            for items in concepts.values()
        ),
        "evaluation_queries": len(queries),
        "evaluated_searches": len(
            evaluation_results
        ),
        "evaluation_type": "topic_label_proxy",
        "comparisons": comparisons,
        "json_roundtrip_verified": True,
        "graphml_structure_verified": True,
        "citation_integrity_verified": True,
        "demo_graph_nodes": len(
            subgraph["nodes"]
        ),
        "demo_graph_edges": len(
            subgraph["edges"]
        ),
        "demo_non_seed_papers": sum(
            not item["is_seed_paper"]
            for item in results
        ),
        "total_seconds": round(
            time.perf_counter() - started, 3
        ),
        "limitations": [
            "Graph relationships represent metadata and concept associations.",
            "Shared concepts do not establish causal or factual relationships.",
            "Author names are not identity-disambiguated.",
            "Concept extraction uses TF-IDF rather than verified entity linking.",
            "Graph retrieval uses abstract-level evidence.",
            "Topic labels are weak relevance proxies.",
            "GraphRAG is graph-augmented retrieval, not Microsoft GraphRAG.",
            "LLM answer generation is not implemented in this phase."
        ],
    }

    write_json(
        output / "phase05_graph_report.json",
        report,
    )

    print("\n========== GRAPH RESEARCH DEMO ==========")

    for item in results:
        print(
            f"[{item['citation_id']}] "
            f"{item['title']}"
        )
        print(
            f"    Graph score: "
            f"{item['graph_score']:.4f}"
        )
        print(
            f"    Related seed papers: "
            f"{len(item['graph_relationships'])}"
        )
        print(
            f"    Source: {item['url']}"
        )

    print("\n========== GRAPH REPORT ==========")
    print(json.dumps(report, indent=2))

    return report


if __name__ == "__main__":
    run_pipeline()
