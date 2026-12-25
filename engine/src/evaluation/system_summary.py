import json

from src.settings import PROJECT_ROOT


REPORTS = {
    "ingestion": "phase02_ingestion_report.json",
    "embeddings": "phase03_embedding_report.json",
    "retrieval": "phase04_retrieval_report.json",
    "knowledge_graph": "phase05_graph_report.json",
    "agents": "phase06_agent_report.json",
    "verification": "phase07_verification_report.json",
    "mcp": "phase08_mcp_report.json",
}


def collect_reports():
    collected = {}

    for name, filename in REPORTS.items():
        path = PROJECT_ROOT / "outputs" / filename

        report = json.loads(
            path.read_text(encoding="utf-8")
        )

        if report.get("status") != "PASS":
            raise ValueError(
                f"Invalid phase report: {name}"
            )

        collected[name] = report

    return collected


def build_evaluation_summary(reports):
    retrieval = reports["retrieval"]
    graph = reports["knowledge_graph"]
    verification = reports["verification"]
    mcp = reports["mcp"]

    return {
        "retrieval": {
            "evaluation_queries": retrieval.get(
                "evaluation_queries"
            ),
            "evaluated_searches": retrieval.get(
                "evaluated_searches"
            ),
            "evaluation_type": retrieval.get(
                "evaluation_type"
            ),
            "comparisons": retrieval.get(
                "comparisons", {}
            ),
        },
        "graph_retrieval": {
            "evaluation_queries": graph.get(
                "evaluation_queries"
            ),
            "evaluation_type": graph.get(
                "evaluation_type"
            ),
            "comparisons": graph.get(
                "comparisons", {}
            ),
        },
        "verification": {
            "model": verification.get(
                "verification_model"
            ),
            "controlled_examples": verification.get(
                "controlled_evaluation_examples"
            ),
            "accuracy": verification.get(
                "controlled_evaluation_accuracy"
            ),
            "macro_f1": verification.get(
                "controlled_evaluation_macro_f1"
            ),
            "claims_assessed": verification.get(
                "claims_assessed"
            ),
            "verdict_distribution": verification.get(
                "verdict_distribution", {}
            ),
        },
        "mcp": {
            "protocol_version": mcp.get(
                "protocol_version"
            ),
            "tools_executed": mcp.get(
                "tools_executed"
            ),
            "resources_read": mcp.get(
                "resources_read"
            ),
            "total_seconds": mcp.get(
                "total_seconds"
            ),
            "tool_execution_seconds": mcp.get(
                "tool_execution_seconds", {}
            ),
        },
        "limitations": [
            "Retrieval relevance uses topic-label proxies.",
            "NLI evaluation uses a small controlled dataset.",
            "Citation integrity does not prove factual truth.",
            "MCP measurements come from one integration run.",
        ],
    }
