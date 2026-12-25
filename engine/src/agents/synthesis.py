import time

from src.agents.utils import trace_update


def synthesize(state, config):
    started = time.perf_counter()

    findings = state["analysis"]["findings"]

    lines = [
        "Research question: " + state["question"],
        "",
        "Extractive research brief",
        "",
    ]

    citations = []

    if not state["critique"]["sufficient_evidence"]:
        lines.append(
            "The available evidence is insufficient "
            "for a reliable scientific conclusion."
        )
        lines.append("")

    for item in findings:
        if (
            item["query_term_coverage"]
            < config["minimum_query_term_coverage"]
        ):
            continue

        citation = item["citation_id"]

        lines.append(
            f"{item['title']} [{citation}]"
        )

        for excerpt in item["excerpts"]:
            lines.append(
                f'  "{excerpt}" [{citation}]'
            )

        lines.append("")

        citations.append({
            "citation_id": citation,
            "paper_id": item["paper_id"],
            "title": item["title"],
            "url": item["url"],
            "evidence_scope": "abstract",
        })

    if not citations:
        lines.append(
            "No sufficiently relevant excerpts were selected."
        )

    lines.extend(["", "Sources:"])

    for citation in citations:
        lines.append(
            f"[{citation['citation_id']}] "
            f"{citation['url']}"
        )

    lines.extend(["", "Limitations:"])

    lines.extend(
        "- " + item
        for item in state["limitations"]
    )

    return {
        "answer": "\n".join(lines),
        "citations": citations,
        "trace": trace_update(
            state,
            "synthesis_agent",
            started,
            {
                "citations": len(citations),
                "mode": "extractive",
            },
        ),
    }
