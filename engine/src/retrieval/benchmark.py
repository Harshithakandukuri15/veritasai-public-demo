import json
import time
from statistics import mean, median
from datetime import datetime, timezone

from src.settings import PROJECT_ROOT
from src.retrieval.hybrid import HybridRetriever
from src.evaluation.retrieval_metrics import (
    retrieval_metrics,
)


def run_benchmark():
    started = time.perf_counter()

    retriever = HybridRetriever.from_project()

    queries = json.loads(
        (
            PROJECT_ROOT
            / "config/retrieval_evaluation.json"
        ).read_text(encoding="utf-8")
    )

    k = retriever.config["evaluation_k"]

    # Warm up the pretrained encoder.
    retriever.encoder.encode([
        "Scientific research retrieval"
    ])

    comparisons = {}
    all_results = []

    for mode in [
        "keyword",
        "semantic",
        "hybrid",
    ]:
        metrics = []
        latencies = []

        print(
            f"\nEvaluating mode: {mode}",
            flush=True,
        )

        for item in queries:
            relevant = {
                record["paper_id"]
                for record in retriever.metadata
                if item["topic"] in record["topics"]
            }

            query_started = time.perf_counter()

            results = retriever.search(
                item["query"],
                top_k=k,
                mode=mode,
            )

            latency = (
                time.perf_counter()
                - query_started
            ) * 1000

            ids = [
                result["paper_id"]
                for result in results
            ]

            assert len(ids) == len(set(ids))
            assert len(results) <= k

            scores = retrieval_metrics(
                ids,
                relevant,
                k=k,
            )

            metrics.append(scores)
            latencies.append(latency)

            all_results.append({
                "query": item["query"],
                "expected_topic": item["topic"],
                "mode": mode,
                "latency_ms": round(latency, 3),
                "metrics": scores,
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
                    m["precision_at_k"]
                    for m in metrics
                ), 4
            ),
            "recall_at_k": round(
                mean(
                    m["recall_at_k"]
                    for m in metrics
                ), 4
            ),
            "mrr": round(
                mean(
                    m["reciprocal_rank"]
                    for m in metrics
                ), 4
            ),
            "ndcg_at_k": round(
                mean(
                    m["ndcg_at_k"]
                    for m in metrics
                ), 4
            ),
            "median_latency_ms": round(
                median(latencies), 3
            ),
            "mean_latency_ms": round(
                mean(latencies), 3
            ),
        }

    demo_query = (
        "How can retrieval augmented generation "
        "reduce hallucinations?"
    )

    demo = retriever.search(
        demo_query,
        top_k=5,
        mode="hybrid",
    )

    assert demo

    assert len({
        item["paper_id"] for item in demo
    }) == len(demo)

    filtered = retriever.search(
        demo_query,
        top_k=5,
        topic="retrieval_augmented_generation",
    )

    assert filtered

    assert all(
        "retrieval_augmented_generation"
        in item["topics"]
        for item in filtered
    )

    empty = retriever.search(
        demo_query,
        topic="nonexistent_topic",
    )

    assert empty == []

    report = {
        "status": "PASS",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "indexed_chunks": len(retriever.metadata),
        "indexed_papers": len({
            item["paper_id"]
            for item in retriever.metadata
        }),
        "evaluation_queries": len(queries),
        "retrieval_modes": 3,
        "evaluated_searches": len(all_results),
        "evaluation_k": k,
        "evaluation_type": "topic_label_proxy",
        "comparisons": comparisons,
        "index_integrity_verified": True,
        "unique_paper_retrieval_verified": True,
        "metadata_filtering_verified": True,
        "empty_result_handling_verified": True,
        "total_seconds": round(
            time.perf_counter() - started, 3
        ),
        "limitations": [
            "Topic labels are weak relevance proxies.",
            "Labels originate from ingestion queries.",
            "No independent expert relevance judgments.",
            "Metrics do not establish factual accuracy.",
            "Evidence is limited to abstracts.",
            "Latency excludes initial model loading.",
            "Hybrid retrieval is not guaranteed to outperform either baseline."
        ],
    }

    output = PROJECT_ROOT / "outputs"

    for filename, payload in [
        (
            "phase04_retrieval_report.json",
            report,
        ),
        (
            "phase04_evaluation_results.json",
            all_results,
        ),
        (
            "phase04_research_demo.json",
            {
                "query": demo_query,
                "results": demo,
                "filtered_results": filtered,
            },
        ),
    ]:
        (output / filename).write_text(
            json.dumps(
                payload,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    print("\n========== HYBRID RESEARCH RESULTS ==========")

    for item in demo:
        print(
            f"[{item['citation_id']}] "
            f"{item['title']}"
        )
        print(f"    Source: {item['url']}")
        print(
            f"    Fusion score: "
            f"{item['score']:.6f}"
        )

    print("\n========== BENCHMARK REPORT ==========")
    print(json.dumps(report, indent=2))

    return report


if __name__ == "__main__":
    run_benchmark()
