from datetime import timedelta
import os
import asyncio
import json
import sys
import time
from datetime import datetime, timezone

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from src.settings import PROJECT_ROOT


EXPECTED_TOOLS = {
    "search_papers",
    "research_question",
    "verify_claim",
    "corpus_statistics",
    "knowledge_graph_summary",
    "system_health",
}


def decode_result(result):
    if result.isError:
        raise RuntimeError(
            f"MCP tool execution failed: {result.content}"
        )

    structured = getattr(
        result,
        "structuredContent",
        None,
    )

    if structured is not None:
        return structured

    for item in result.content:
        if item.type == "text":
            return json.loads(item.text)

    raise ValueError("Missing MCP response content")


async def run():
    started = time.perf_counter()

    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp.server"],
        cwd=str(PROJECT_ROOT),
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
        },
    )

    output = PROJECT_ROOT / "outputs/mcp"
    output.mkdir(parents=True, exist_ok=True)

    async with stdio_client(parameters) as (
        read_stream,
        write_stream,
    ):
        async with ClientSession(
            read_stream,
            write_stream,
            read_timeout_seconds=timedelta(seconds=180),
        ) as session:

            initialization = await session.initialize()

            print(
                "MCP protocol:",
                initialization.protocolVersion,
                flush=True,
            )

            tools = await session.list_tools()

            tool_names = {
                item.name
                for item in tools.tools
            }

            assert tool_names == EXPECTED_TOOLS

            resources = await session.list_resources()
            prompts = await session.list_prompts()

            assert len(resources.resources) == 3
            assert len(prompts.prompts) == 1

            calls = [
                ("system_health", {}),
                ("corpus_statistics", {}),
                ("knowledge_graph_summary", {}),
                (
                    "search_papers",
                    {
                        "query": (
                            "Retrieval augmented generation "
                            "and factual accuracy"
                        ),
                        "top_k": 3,
                    },
                ),
                (
                    "research_question",
                    {
                        "question": (
                            "How can language models "
                            "reduce hallucinations?"
                        )
                    },
                ),
                (
                    "verify_claim",
                    {
                        "claim": (
                            "Retrieval augmented generation "
                            "can improve factual accuracy."
                        )
                    },
                ),
            ]

            results = {}
            timings = {}

            for name, arguments in calls:
                print(
                    "Executing MCP tool:",
                    name,
                    flush=True,
                )

                call_started = time.perf_counter()

                response = await session.call_tool(
                    name,
                    arguments=arguments,
                )

                payload = decode_result(response)

                results[name] = payload

                timings[name] = round(
                    time.perf_counter() - call_started,
                    3,
                )

                print(
                    f"PASS: {name} "
                    f"({timings[name]} seconds)",
                    flush=True,
                )

            health = results["system_health"]
            corpus = results["corpus_statistics"]
            search = results["search_papers"]
            research = results["research_question"]
            verification = results["verify_claim"]

            assert health["status"] == "READY"
            assert corpus["scientific_papers"] == 100
            assert corpus["embedding_dimensions"] == 384

            assert 0 < search["returned_papers"] <= 3

            identifiers = [
                item["paper_id"]
                for item in search["papers"]
            ]

            assert len(identifiers) == len(set(identifiers))

            assert all(research["validation"].values())

            assert verification["summary"]["unique_sources"] > 0

            assert not verification["summary"][
                "scientific_truth_established"
            ]

            resource_checks = []

            for resource in resources.resources:
                response = await session.read_resource(
                    resource.uri
                )

                assert response.contents

                payload = json.loads(
                    response.contents[0].text
                )

                assert isinstance(payload, dict)

                resource_checks.append(
                    str(resource.uri)
                )

            prompt = await session.get_prompt(
                "scientific_research",
                arguments={
                    "question": "How does RAG work?"
                },
            )

            assert prompt.messages

            invalid = await session.call_tool(
                "search_papers",
                arguments={
                    "query": "",
                    "top_k": 3,
                },
            )

            assert invalid.isError

            invalid_limit = await session.call_tool(
                "search_papers",
                arguments={
                    "query": "Scientific research",
                    "top_k": 1000,
                },
            )

            assert invalid_limit.isError

            report = {
                "status": "PASS",
                "generated_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                "protocol_version": (
                    initialization.protocolVersion
                ),
                "transport": "stdio",
                "server_name": (
                    initialization.serverInfo.name
                ),
                "tools_discovered": len(tool_names),
                "tools_executed": len(results),
                "tool_names": sorted(tool_names),
                "resources_discovered": len(
                    resources.resources
                ),
                "resources_read": len(resource_checks),
                "prompts_discovered": len(
                    prompts.prompts
                ),
                "prompts_executed": 1,
                "invalid_requests_rejected": 2,
                "tool_execution_seconds": timings,
                "real_protocol_test": True,
                "paid_api_calls": 0,
                "total_seconds": round(
                    time.perf_counter() - started,
                    3,
                ),
            }

            (output / "tool_results.json").write_text(
                json.dumps(
                    results,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )

            (
                PROJECT_ROOT
                / "outputs/phase08_mcp_report.json"
            ).write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )

            print(
                "\n========== MCP INTEGRATION REPORT =========="
            )

            print(json.dumps(report, indent=2))

            return report


if __name__ == "__main__":
    asyncio.run(run())
