import re
import time

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def terms(text):
    return {
        word
        for word in re.findall(
            r"[a-zA-Z][a-zA-Z0-9-]{2,}",
            text.lower(),
        )
        if word not in ENGLISH_STOP_WORDS
    }


def sentences(text):
    return [
        item.strip()
        for item in re.split(
            r"(?<=[.!?])\s+",
            text.strip(),
        )
        if item.strip()
    ]


def lexical_coverage(question, text):
    query_terms = terms(question)

    if not query_terms:
        return 0.0

    return len(
        query_terms.intersection(terms(text))
    ) / len(query_terms)


def trace_update(state, agent, started, details):
    return [
        *state.get("trace", []),
        {
            "agent": agent,
            "status": "COMPLETED",
            "duration_ms": round(
                (time.perf_counter() - started) * 1000,
                3,
            ),
            "details": details,
        },
    ]


def evidence_text(item):
    for key in (
        "text",
        "chunk_text",
        "passage",
        "evidence_text",
        "abstract",
    ):
        value = item.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""
