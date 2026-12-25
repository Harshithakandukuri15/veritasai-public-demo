import time

from src.agents.utils import evidence_text, trace_update


class RetrievalAgent:
    def __init__(self, hybrid, graph, config):
        self.hybrid = hybrid
        self.graph = graph
        self.config = config

    def run(self, state):
        started = time.perf_counter()

        attempt = state.get("attempts", 0) + 1
        plan = state["plan"]

        if attempt == 1:
            query = plan["search_query"]
            mode = plan["preferred_mode"]
        else:
            query = plan["fallback_query"]
            mode = "hybrid"

        top_k = self.config["retrieval_top_k"]

        if mode == "graphrag":
            results = self.graph.search(
                query,
                top_k=top_k,
            )
        else:
            results = self.hybrid.search(
                query,
                top_k=top_k,
                mode="hybrid",
                unique_papers=True,
            )

        combined = {}

        for item in [
            *state.get("evidence", []),
            *results,
        ]:
            paper_id = item.get("paper_id")
            text = evidence_text(item)

            if not paper_id or not text:
                continue

            if not item.get("title") or not item.get("url"):
                continue

            if paper_id not in combined:
                combined[paper_id] = {
                    **item,
                    "text": text,
                }

        evidence = []

        for rank, item in enumerate(
            combined.values(),
            start=1,
        ):
            evidence.append({
                **item,
                "citation_id": f"S{rank}",
            })

        return {
            "evidence": evidence,
            "attempts": attempt,
            "trace": trace_update(
                state,
                "retrieval_agent",
                started,
                {
                    "mode": mode,
                    "attempt": attempt,
                    "retrieved": len(results),
                    "unique_sources": len(evidence),
                },
            ),
        }
