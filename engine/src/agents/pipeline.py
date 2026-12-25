import json
import time
from datetime import datetime, timezone

from src.settings import PROJECT_ROOT
from src.agents.workflow import ResearchWorkflow


QUESTIONS = [
    "How does retrieval augmented generation improve factual accuracy?",
    "How can autonomous language model agents plan complex tasks?",
    "How can knowledge graphs support scientific reasoning?",
    "What methods reduce hallucinations in large language models?",
    "How can researchers evaluate evidence reliability?",
]


def write_json(path, payload):
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def main():
    started = time.perf_counter()

    print("Initializing LangGraph research workflow...")

    workflow = ResearchWorkflow.from_project()

    output = PROJECT_ROOT / "outputs/research"
    output.mkdir(parents=True, exist_ok=True)

    (output / "workflow.mmd").write_text(
        workflow.mermaid(),
        encoding="utf-8",
    )

    results = []

    for index, question in enumerate(QUESTIONS, start=1):
        print(f"\n========== RESEARCH RUN {index} ==========")
        print(question)

        run_started = time.perf_counter()

        result = workflow.run(question)

        result["execution_seconds"] = round(
            time.perf_counter() - run_started,
            3,
        )

        assert result["status"] in {
            "COMPLETED",
            "LIMITED_EVIDENCE",
        }

        assert all(result["validation"].values())

        assert result["attempts"] <= (
            workflow.config["maximum_retrieval_attempts"]
        )

        expected_agents = {
            "research_planner",
            "retrieval_agent",
            "evidence_analyst",
            "critic_agent",
            "synthesis_agent",
            "supervisor_agent",
        }

        assert {
            item["agent"]
            for item in result["trace"]
        } == expected_agents

        write_json(
            output / f"research_run_{index:02d}.json",
            result,
        )

        (output / f"research_run_{index:02d}.txt").write_text(
            result["answer"],
            encoding="utf-8",
        )

        results.append(result)

        print("Status:", result["status"])
        print("Citations:", len(result["citations"]))
        print("Attempts:", result["attempts"])
        print("Execution seconds:", result["execution_seconds"])

        for item in result["trace"]:
            print(
                f"  {item['agent']}: "
                f"{item['duration_ms']} ms"
            )

    report = {
        "status": "PASS",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "orchestration_framework": "LangGraph",
        "specialized_agents": 6,
        "research_questions": len(results),
        "completed_research_runs": len(results),
        "sufficient_evidence_runs": sum(
            item["status"] == "COMPLETED"
            for item in results
        ),
        "limited_evidence_runs": sum(
            item["status"] == "LIMITED_EVIDENCE"
            for item in results
        ),
        "agent_executions": sum(
            len(item["trace"])
            for item in results
        ),
        "retrieval_retries": sum(
            item["attempts"] - 1
            for item in results
        ),
        "citations_generated": sum(
            len(item["citations"])
            for item in results
        ),
        "unique_cited_papers": len({
            citation["paper_id"]
            for item in results
            for citation in item["citations"]
        }),
        "validation_checks": sum(
            len(item["validation"])
            for item in results
        ),
        "all_validation_checks_passed": all(
            all(item["validation"].values())
            for item in results
        ),
        "llm_enabled": False,
        "synthesis_mode": "extractive",
        "paid_api_calls": 0,
        "total_seconds": round(
            time.perf_counter() - started,
            3,
        ),
        "limitations": [
            "Agents are deterministic specialized workflow nodes.",
            "No generative LLM is used.",
            "Evidence sufficiency uses a lexical heuristic.",
            "Citation validation does not establish factual truth.",
            "The evidence corpus contains abstracts only.",
        ],
    }

    write_json(
        PROJECT_ROOT / "outputs/phase06_agent_report.json",
        report,
    )

    print("\n========== MULTI-AGENT REPORT ==========")
    print(json.dumps(report, indent=2))

    return report


if __name__ == "__main__":
    main()
