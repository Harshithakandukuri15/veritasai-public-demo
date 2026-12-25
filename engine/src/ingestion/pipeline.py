import json
import csv
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.ingestion.arxiv_client import ArxivClient
from src.settings import PROJECT_ROOT


def deduplicate(papers):
    unique = {}

    for paper in papers:
        existing = unique.get(paper.paper_id)

        if existing is None:
            unique[paper.paper_id] = paper.model_copy(deep=True)
            continue

        topics = sorted(set(existing.topics + paper.topics))

        if paper.updated > existing.updated:
            unique[paper.paper_id] = paper.model_copy(deep=True)

        unique[paper.paper_id].topics = topics

    return list(unique.values())


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def run_ingestion():
    started = time.perf_counter()

    config = json.loads(
        (PROJECT_ROOT / "config/research_sources.json")
        .read_text(encoding="utf-8")
    )

    raw_dir = PROJECT_ROOT / "data/raw"
    output_dir = PROJECT_ROOT / "outputs"

    raw_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = ArxivClient(
        endpoint=config["endpoint"],
        timeout=config["timeout_seconds"],
        interval=config["request_interval_seconds"],
    )

    collected = []
    rejected = []
    topic_results = {}

    try:
        for topic, query in config["topics"].items():
            print(f"\nCollecting: {topic}", flush=True)

            papers, invalid = client.fetch(
                query=query,
                topic=topic,
                limit=config["papers_per_topic"],
            )

            if not papers:
                raise RuntimeError(
                    f"No valid papers retrieved for {topic}"
                )

            collected.extend(papers)
            rejected.extend(invalid)

            topic_results[topic] = {
                "requested": config["papers_per_topic"],
                "valid": len(papers),
                "rejected": len(invalid),
            }

            print(
                f"Valid: {len(papers)} | "
                f"Rejected: {len(invalid)}",
                flush=True,
            )

    finally:
        client.close()

    unique = deduplicate(collected)

    records = [
        paper.model_dump(mode="json")
        for paper in unique
    ]

    ids = [record["paper_id"] for record in records]

    assert len(ids) == len(set(ids))
    assert all(record["title"] for record in records)
    assert all(record["abstract"] for record in records)
    assert all(record["authors"] for record in records)

    topic_counts = Counter(
        topic
        for record in records
        for topic in record["topics"]
    )

    category_counts = Counter(
        category
        for record in records
        for category in record["categories"]
    )

    report = {
        "status": "PASS",
        "source": "arxiv",
        "collected_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "requested_papers": (
            config["papers_per_topic"]
            * len(config["topics"])
        ),
        "valid_before_deduplication": len(collected),
        "unique_papers": len(records),
        "duplicates_removed": len(collected) - len(records),
        "rejected_records": len(rejected),
        "topic_results": topic_results,
        "topic_coverage": dict(topic_counts),
        "category_distribution": dict(
            category_counts.most_common()
        ),
        "unique_authors": len({
            author
            for record in records
            for author in record["authors"]
        }),
        "average_abstract_words": round(
            sum(
                len(record["abstract"].split())
                for record in records
            ) / len(records), 2
        ),
        "elapsed_seconds": round(
            time.perf_counter() - started, 3
        ),
        "scope": "Metadata and abstracts only",
        "limitations": [
            "arXiv preprints may not be peer reviewed.",
            "Search results are not exhaustive.",
            "Abstracts cannot establish full-paper evidence.",
            "Paper counts depend on API results.",
        ],
    }

    jsonl_path = raw_dir / "scientific_papers.jsonl"
    temporary = jsonl_path.with_suffix(".jsonl.tmp")

    with temporary.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )

    temporary.replace(jsonl_path)

    csv_path = raw_dir / "scientific_papers.csv"

    with csv_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "paper_id", "title", "authors",
                "published", "categories",
                "topics", "url",
            ],
        )
        writer.writeheader()

        for record in records:
            writer.writerow({
                "paper_id": record["paper_id"],
                "title": record["title"],
                "authors": "; ".join(record["authors"]),
                "published": record["published"],
                "categories": "; ".join(
                    record["categories"]
                ),
                "topics": "; ".join(record["topics"]),
                "url": record["url"],
            })

    write_json(
        output_dir / "phase02_ingestion_report.json",
        report,
    )

    write_json(
        output_dir / "phase02_rejected_records.json",
        rejected,
    )

    print("\n========== INGESTION REPORT ==========")
    print(json.dumps(report, indent=2))

    return report


if __name__ == "__main__":
    run_ingestion()
