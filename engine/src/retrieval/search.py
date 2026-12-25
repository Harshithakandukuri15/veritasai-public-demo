import argparse

from src.retrieval.hybrid import HybridRetriever


def main():
    parser = argparse.ArgumentParser(
        description="VeritasAI scientific research search"
    )

    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=5)

    parser.add_argument(
        "--mode",
        choices=["keyword", "semantic", "hybrid"],
        default="hybrid",
    )

    parser.add_argument("--topic")
    parser.add_argument("--category")
    parser.add_argument("--year-from", type=int)
    parser.add_argument("--year-to", type=int)

    args = parser.parse_args()

    retriever = HybridRetriever.from_project()

    results = retriever.search(
        args.query,
        top_k=args.top_k,
        mode=args.mode,
        topic=args.topic,
        category=args.category,
        year_from=args.year_from,
        year_to=args.year_to,
    )

    if not results:
        print("No matching research papers.")
        return

    for result in results:
        print(
            f"\n[{result['citation_id']}] "
            f"{result['title']}"
        )
        print("Authors:", ", ".join(result["authors"]))
        print("Source:", result["url"])
        print("Score:", round(result["score"], 6))
        print("Evidence:", result["text"])
        print("Scope: Scientific abstract")


if __name__ == "__main__":
    main()
