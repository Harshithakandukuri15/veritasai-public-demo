import re


def evaluate_research(result):
    evidence = result.get("evidence", [])
    citations = result.get("citations", [])
    answer = result.get("answer", "")

    evidence_by_id = {
        item["paper_id"]: item
        for item in evidence
    }

    known_citations = {
        item["citation_id"]
        for item in citations
    }

    referenced = set(
        re.findall(r"\[(S\d+)\]", answer)
    )

    valid = 0

    for citation in citations:
        original = evidence_by_id.get(
            citation.get("paper_id")
        )

        if original is None:
            continue

        if (
            citation.get("url") == original.get("url")
            and citation.get("title") == original.get("title")
        ):
            valid += 1

    findings = result.get(
        "analysis", {}
    ).get("findings", [])

    grounded = 0
    excerpts = 0

    for finding in findings:
        original = evidence_by_id.get(
            finding.get("paper_id"), {}
        )

        text = original.get(
            "text",
            original.get("chunk_text", ""),
        )

        for excerpt in finding.get("excerpts", []):
            excerpts += 1

            if excerpt in text:
                grounded += 1

    return {
        "status": result.get("status"),
        "retrieved_sources": len(evidence_by_id),
        "citations": len(citations),
        "valid_citations": valid,
        "citation_integrity_percent": (
            round(valid / len(citations) * 100, 4)
            if citations else None
        ),
        "citation_references_valid": (
            referenced == known_citations
        ),
        "citation_ids_unique": (
            len(known_citations) == len(citations)
        ),
        "cited_source_coverage_percent": (
            round(
                len({
                    item["paper_id"]
                    for item in citations
                    if item["paper_id"] in evidence_by_id
                }) / len(evidence_by_id) * 100,
                4,
            )
            if evidence_by_id else None
        ),
        "evaluated_excerpts": excerpts,
        "grounded_excerpts": grounded,
        "excerpt_grounding_percent": (
            round(grounded / excerpts * 100, 4)
            if excerpts else None
        ),
        "workflow_validation_passed": (
            bool(result.get("validation"))
            and all(result["validation"].values())
        ),
        "scientific_truth_established": False,
    }
