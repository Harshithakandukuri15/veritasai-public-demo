from typing import TypedDict


class ResearchState(TypedDict, total=False):
    question: str
    run_id: str
    plan: dict
    evidence: list[dict]
    analysis: dict
    critique: dict
    answer: str
    citations: list[dict]
    trace: list[dict]
    attempts: int
    status: str
    limitations: list[str]
    validation: dict
