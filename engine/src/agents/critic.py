import time

from src.agents.utils import trace_update


def review_evidence(state, config):
    started = time.perf_counter()

    findings = state["analysis"]["findings"]

    relevant = [
        item
        for item in findings
        if item["query_term_coverage"]
        >= config["minimum_query_term_coverage"]
    ]

    limitations = [
        "Evidence is limited to scientific abstracts.",
        "Retrieved papers may include unreviewed preprints.",
        "Lexical coverage is not factual confidence.",
        "Scientific claims have not been independently verified.",
        "Contradiction and entailment checks are not yet implemented.",
    ]

    sufficient = (
        len(relevant) >= config["minimum_sources"]
    )

    retry = (
        not sufficient
        and state["attempts"]
        < config["maximum_retrieval_attempts"]
    )

    if not sufficient:
        limitations.append(
            "Insufficient evidence under the configured retrieval heuristic."
        )

    critique = {
        "sufficient_evidence": sufficient,
        "relevant_source_count": len(relevant),
        "total_sources": len(findings),
        "retry_recommended": retry,
        "decision": (
            "PROCEED"
            if sufficient
            else "RETRY"
            if retry
            else "LIMITED_EVIDENCE"
        ),
    }

    return {
        "critique": critique,
        "limitations": limitations,
        "trace": trace_update(
            state,
            "critic_agent",
            started,
            critique,
        ),
    }


def route_after_critique(state):
    if state["critique"]["retry_recommended"]:
        return "retry"

    return "synthesize"
