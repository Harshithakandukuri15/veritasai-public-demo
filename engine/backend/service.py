import threading

from src.mcp.service import ResearchService


class IntelligenceService:
    def __init__(self, service=None):
        self.service = service or ResearchService()
        self.lock = threading.RLock()
        self.ready = False
        self.graph_retriever = None
        self.hybrid_retriever = None

    def warmup(self):
        with self.lock:
            self.service.workflow
            self.service.verifier

            from src.knowledge_graph.retriever import GraphRetriever

            self.graph_retriever = GraphRetriever.from_project()
            self.hybrid_retriever = self.graph_retriever.retriever
            self.ready = True

    def search(self, query, top_k, mode):
        with self.lock:
            if not self.ready:
                self.warmup()

            if mode == "graphrag":
                results = self.graph_retriever.search(
                    query,
                    top_k=top_k,
                )
            else:
                results = self.hybrid_retriever.search(
                    query,
                    top_k=top_k,
                    mode=mode,
                    unique_papers=True,
                )

            return {
                "query": query,
                "mode": mode,
                "requested_top_k": top_k,
                "returned_papers": len(results),
                "papers": results,
                "evidence_scope": "abstract",
            }

    def research(self, question):
        with self.lock:
            result = self.service.workflow.run(
                question
            )

            if result["status"] == "VALIDATION_FAILED":
                raise RuntimeError(
                    "Research validation failed"
                )

            return result

    def verify(self, claim):
        with self.lock:
            return self.service.verify_claim(claim)
