import time

from src.agents.utils import terms, trace_update


def create_plan(state, config):
    started = time.perf_counter()

    question = state["question"].strip()

    if not question:
        raise ValueError("Research question is empty")

    if len(question) > config["maximum_question_length"]:
        raise ValueError("Research question is too long")

    keywords = sorted(terms(question))

    if not keywords:
        raise ValueError("No searchable research terms")

    plan = {
        "original_question": question,
        "keywords": keywords,
        "search_query": question,
        "fallback_query": " ".join(keywords),
        "objectives": [
            "Retrieve relevant scientific evidence",
            "Preserve original source identifiers",
            "Identify evidence limitations",
            "Produce a citation-grounded research brief",
        ],
        "preferred_mode": (
            "graphrag"
            if config["enable_graph_retrieval"]
            else "hybrid"
        ),
    }

    return {
        "plan": plan,
        "attempts": 0,
        "evidence": [],
        "trace": trace_update(
            state,
            "research_planner",
            started,
            {
                "keywords": len(keywords),
                "preferred_mode": plan["preferred_mode"],
            },
        ),
    }
