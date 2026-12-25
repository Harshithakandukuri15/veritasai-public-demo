import json

from mcp.server.fastmcp import FastMCP

from src.mcp.service import ResearchService


def create_server(service=None):
    service = service or ResearchService()

    server = FastMCP(
        "VeritasAI",
        instructions=(
            "Research scientific literature using "
            "abstract-level evidence. Preserve citations "
            "and disclose uncertainty. Never treat model "
            "scores as proof of scientific truth."
        ),
    )

    @server.tool()
    def search_papers(
        query: str,
        top_k: int = 5,
    ) -> dict:
        """Retrieve relevant scientific papers and citations."""
        return service.search_papers(query, top_k)

    @server.tool()
    def research_question(question: str) -> dict:
        """Run the specialized scientific research workflow."""
        return service.research_question(question)

    @server.tool()
    def verify_claim(claim: str) -> dict:
        """Assess support, contradiction and uncertainty for a claim."""
        return service.verify_claim(claim)

    @server.tool()
    def corpus_statistics() -> dict:
        """Return scientific corpus and embedding statistics."""
        return service.corpus_statistics()

    @server.tool()
    def knowledge_graph_summary() -> dict:
        """Return stored knowledge graph execution statistics."""
        return service.knowledge_graph_summary()

    @server.tool()
    def system_health() -> dict:
        """Inspect stored component readiness reports."""
        return service.system_health()

    @server.resource("veritasai://corpus/statistics")
    def corpus_resource() -> str:
        """Scientific corpus metadata."""
        return json.dumps(
            service.corpus_statistics(),
            indent=2,
        )

    @server.resource("veritasai://system/health")
    def health_resource() -> str:
        """Research system readiness."""
        return json.dumps(
            service.system_health(),
            indent=2,
        )

    @server.resource("veritasai://graph/summary")
    def graph_resource() -> str:
        """Stored knowledge graph summary."""
        return json.dumps(
            service.knowledge_graph_summary(),
            indent=2,
        )

    @server.prompt()
    def scientific_research(question: str) -> str:
        """Create a citation-grounded research instruction."""
        from src.mcp.service import validate_query

        question = validate_query(question)

        return (
            "Research the following question using VeritasAI: "
            + question
            + "\nUse search_papers and research_question. "
            "Assess explicit claims using verify_claim. "
            "Separate supporting, conflicting and "
            "inconclusive evidence. Preserve citations. "
            "Disclose abstract-level evidence limitations. "
            "Do not present NLI scores as truth probabilities."
        )

    return server


mcp = create_server()


if __name__ == "__main__":
    import sys
    import faulthandler
    from contextlib import redirect_stdout

    faulthandler.enable(file=sys.stderr)
    faulthandler.dump_traceback_later(
        60, repeat=True, file=sys.stderr
    )

    with redirect_stdout(sys.stderr):
        print(
            "MCP STARTUP: Initializing research engine",
            file=sys.stderr,
            flush=True,
        )

        service = ResearchService()
        workflow = service.workflow

        print(
            "MCP STARTUP: Research engine ready",
            file=sys.stderr,
            flush=True,
        )

        verifier = service.verifier

        print(
            "MCP STARTUP: NLI model ready",
            file=sys.stderr,
            flush=True,
        )

        server = create_server(service)

    faulthandler.cancel_dump_traceback_later()

    print(
        "MCP STARTUP: Starting protocol transport",
        file=sys.stderr,
        flush=True,
    )

    server.run(transport="stdio")
