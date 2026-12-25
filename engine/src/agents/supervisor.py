import re
import time

from src.agents.utils import trace_update


def supervise(state):
    started = time.perf_counter()

    evidence = {
        item["citation_id"]: item
        for item in state["evidence"]
    }

    citations = state["citations"]

    known = {
        item["citation_id"]
        for item in citations
    }

    used = set(
        re.findall(
            r"\[(S\d+)\]",
            state["answer"],
        )
    )

    checks = {
        "answer_present": bool(state["answer"].strip()),
        "citation_ids_unique": len(known) == len(citations),
        "citation_references_valid": used == known,
        "citation_metadata_valid": all(
            item["citation_id"] in evidence
            and item["paper_id"]
            == evidence[item["citation_id"]]["paper_id"]
            and item["url"]
            == evidence[item["citation_id"]]["url"]
            and item["title"]
            == evidence[item["citation_id"]]["title"]
            for item in citations
        ),
        "excerpts_grounded": all(
            item["citation_id"] in evidence
            and all(
                excerpt in evidence[
                    item["citation_id"]
                ]["text"]
                for excerpt in item["excerpts"]
            )
            for item in state["analysis"]["findings"]
        ),
        "limitations_present": bool(state["limitations"]),
    }

    valid = all(checks.values())

    status = (
        "VALIDATION_FAILED"
        if not valid
        else "COMPLETED"
        if state["critique"]["sufficient_evidence"]
        else "LIMITED_EVIDENCE"
    )

    return {
        "status": status,
        "validation": checks,
        "trace": trace_update(
            state,
            "supervisor_agent",
            started,
            {
                "status": status,
                "checks_passed": sum(checks.values()),
                "total_checks": len(checks),
            },
        ),
    }
