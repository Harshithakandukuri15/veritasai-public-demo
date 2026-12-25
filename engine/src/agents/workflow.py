import json
import uuid

from langgraph.graph import StateGraph, START, END

from src.settings import PROJECT_ROOT
from src.agents.state import ResearchState
from src.agents.planner import create_plan
from src.agents.retrieval_agent import RetrievalAgent
from src.agents.analyst import analyze_evidence
from src.agents.critic import (
    review_evidence,
    route_after_critique,
)
from src.agents.synthesis import synthesize
from src.agents.supervisor import supervise


class ResearchWorkflow:
    def __init__(self, hybrid, graph, config):
        self.config = config

        if not 1 <= config["maximum_retrieval_attempts"] <= 3:
            raise ValueError("Invalid retrieval attempt limit")

        if config["minimum_sources"] < 1:
            raise ValueError("Invalid minimum source count")

        if config["retrieval_top_k"] < config["minimum_sources"]:
            raise ValueError("Insufficient retrieval capacity")

        retrieval = RetrievalAgent(
            hybrid,
            graph,
            config,
        )

        builder = StateGraph(ResearchState)

        builder.add_node(
            "planner",
            lambda state: create_plan(state, config),
        )

        builder.add_node(
            "retrieval",
            retrieval.run,
        )

        builder.add_node(
            "analyst",
            lambda state: analyze_evidence(state, config),
        )

        builder.add_node(
            "critic",
            lambda state: review_evidence(state, config),
        )

        builder.add_node(
            "synthesis",
            lambda state: synthesize(state, config),
        )

        builder.add_node(
            "supervisor",
            supervise,
        )

        builder.add_edge(START, "planner")
        builder.add_edge("planner", "retrieval")
        builder.add_edge("retrieval", "analyst")
        builder.add_edge("analyst", "critic")

        builder.add_conditional_edges(
            "critic",
            route_after_critique,
            {
                "retry": "retrieval",
                "synthesize": "synthesis",
            },
        )

        builder.add_edge("synthesis", "supervisor")
        builder.add_edge("supervisor", END)

        self.workflow = builder.compile()

    @classmethod
    def from_project(cls):
        from src.knowledge_graph.retriever import GraphRetriever

        config = json.loads(
            (PROJECT_ROOT / "config/agents.json")
            .read_text(encoding="utf-8")
        )

        graph = GraphRetriever.from_project()

        return cls(
            graph.retriever,
            graph,
            config,
        )

    def run(self, question):
        if not isinstance(question, str):
            raise ValueError("Question must be a string")

        return self.workflow.invoke(
            {
                "question": question.strip(),
                "run_id": uuid.uuid4().hex,
                "trace": [],
            },
            config={"recursion_limit": 30},
        )

    def mermaid(self):
        return self.workflow.get_graph().draw_mermaid()
