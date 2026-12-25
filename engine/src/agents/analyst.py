import time

from src.agents.utils import (
    sentences,
    lexical_coverage,
    trace_update,
)


def analyze_evidence(state, config):
    started = time.perf_counter()

    question = state["question"]
    findings = []

    for item in state.get("evidence", []):
        text = item["text"]

        ranked = sorted(
            enumerate(sentences(text)),
            key=lambda pair: (
                -lexical_coverage(question, pair[1]),
                pair[0],
            ),
        )

        selected = ranked[
            :config["maximum_evidence_sentences"]
        ]

        selected.sort(key=lambda pair: pair[0])

        excerpts = [
            sentence
            for _, sentence in selected
        ]

        if not excerpts:
            continue

        findings.append({
            "citation_id": item["citation_id"],
            "paper_id": item["paper_id"],
            "title": item["title"],
            "url": item["url"],
            "excerpts": excerpts,
            "query_term_coverage": round(
                lexical_coverage(question, text),
                4,
            ),
            "evidence_scope": "abstract",
        })

    analysis = {
        "findings": findings,
        "sources_analyzed": len(findings),
        "evidence_scope": "abstract",
        "method": "extractive_sentence_selection",
    }

    return {
        "analysis": analysis,
        "trace": trace_update(
            state,
            "evidence_analyst",
            started,
            {
                "sources_analyzed": len(findings),
                "excerpts": sum(
                    len(item["excerpts"])
                    for item in findings
                ),
            },
        ),
    }
