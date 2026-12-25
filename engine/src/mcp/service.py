import json
from functools import cached_property
from contextlib import redirect_stdout
import sys

from src.settings import PROJECT_ROOT


def read_report(name):
    allowed = {
        "phase03_embedding_report.json",
        "phase05_graph_report.json",
        "phase06_agent_report.json",
        "phase07_verification_report.json",
    }

    if name not in allowed:
        raise ValueError("Report is not allowlisted")

    path = PROJECT_ROOT / "outputs" / name

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def validate_query(value, maximum=2000):
    if not isinstance(value, str):
        raise ValueError("Query must be a string")

    value = value.strip()

    if not value:
        raise ValueError("Query cannot be empty")

    if len(value) > maximum:
        raise ValueError("Query exceeds maximum length")

    return value


def validate_top_k(value, maximum=10):
    if type(value) is not int:
        raise ValueError("top_k must be an integer")

    if not 1 <= value <= maximum:
        raise ValueError(
            f"top_k must be between 1 and {maximum}"
        )

    return value


class ResearchService:
    def __init__(
        self,
        workflow=None,
        verifier=None,
    ):
        self._workflow = workflow
        self._verifier = verifier

        self.config = json.loads(
            (PROJECT_ROOT / "config/mcp.json")
            .read_text(encoding="utf-8")
        )

    @cached_property
    def workflow(self):
        if self._workflow is not None:
            return self._workflow

        from src.agents.workflow import ResearchWorkflow

        with redirect_stdout(sys.stderr):
            return ResearchWorkflow.from_project()

    @cached_property
    def verifier(self):
        if self._verifier is not None:
            return self._verifier

        from src.verification.nli_engine import NLIEngine
        from src.verification.verifier import EvidenceVerifier

        config = json.loads(
            (PROJECT_ROOT / "config/verification.json")
            .read_text(encoding="utf-8")
        )

        with redirect_stdout(sys.stderr):
            return EvidenceVerifier(
                NLIEngine(config),
                config,
            )

    def search_papers(self, query, top_k=5):
        query = validate_query(
            query,
            self.config["maximum_query_length"],
        )

        top_k = validate_top_k(
            top_k,
            self.config["maximum_top_k"],
        )

        with redirect_stdout(sys.stderr):
            research = self.workflow.run(query)

        if research["status"] == "VALIDATION_FAILED":
            raise ValueError(
                "Research provenance validation failed"
            )

        papers = []
        seen = set()

        for item in research["evidence"]:
            paper_id = item["paper_id"]

            if paper_id in seen:
                continue

            seen.add(paper_id)

            papers.append({
                "paper_id": paper_id,
                "title": item["title"],
                "url": item["url"],
                "text": item["text"],
                "evidence_scope": "abstract",
            })

        return {
            "query": query,
            "requested_top_k": top_k,
            "returned_papers": len(papers[:top_k]),
            "papers": papers[:top_k],
            "retrieval_method": (
                "research_workflow_retrieval"
            ),
            "limitations": [
                "Results contain abstract-level evidence.",
                "Requested top_k is an upper bound.",
                "Retrieval relevance is not factual truth.",
            ],
        }

    def research_question(self, question):
        question = validate_query(
            question,
            self.config["maximum_query_length"],
        )

        with redirect_stdout(sys.stderr):
            result = self.workflow.run(question)

        if result["status"] == "VALIDATION_FAILED":
            raise ValueError(
                "Research provenance validation failed"
            )

        return {
            "run_id": result["run_id"],
            "question": question,
            "status": result["status"],
            "answer": result["answer"],
            "citations": result["citations"],
            "validation": result["validation"],
            "trace": result["trace"],
            "limitations": result["limitations"],
        }

    def verify_claim(self, claim):
        claim = validate_query(
            claim,
            self.config["maximum_query_length"],
        )

        with redirect_stdout(sys.stderr):
            research = self.workflow.run(claim)

            if research["status"] == "VALIDATION_FAILED":
                raise ValueError(
                    "Research provenance validation failed"
                )

            assessment = self.verifier.verify(
                claim,
                research["evidence"],
            )

        return assessment

    def corpus_statistics(self):
        report = read_report(
            "phase03_embedding_report.json"
        )

        fields = (
            "scientific_papers",
            "document_chunks",
            "unique_chunk_ids",
            "embedding_model",
            "embedding_dimensions",
            "vectors_generated",
            "paper_coverage_percent",
            "topic_distribution",
        )

        return {
            key: report[key]
            for key in fields
            if key in report
        }

    def knowledge_graph_summary(self):
        report = read_report(
            "phase05_graph_report.json"
        )

        return {
            "report": report,
            "scope": "stored_graph_execution_report",
        }

    def system_health(self):
        reports = {
            "embeddings": "phase03_embedding_report.json",
            "knowledge_graph": "phase05_graph_report.json",
            "agents": "phase06_agent_report.json",
            "verification": "phase07_verification_report.json",
        }

        components = {}

        for component, filename in reports.items():
            try:
                report = read_report(filename)

                components[component] = {
                    "status": report.get(
                        "status",
                        "UNKNOWN",
                    ),
                    "available": True,
                }

            except (OSError, ValueError):
                components[component] = {
                    "status": "UNAVAILABLE",
                    "available": False,
                }

        ready = all(
            item["status"] == "PASS"
            for item in components.values()
        )

        return {
            "project": "VeritasAI",
            "status": "READY" if ready else "DEGRADED",
            "transport": "stdio",
            "read_only": True,
            "components": components,
            "health_scope": "stored_report_readiness",
        }
