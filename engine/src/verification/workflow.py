import json

from src.settings import PROJECT_ROOT
from src.agents.workflow import ResearchWorkflow
from src.verification.nli_engine import NLIEngine
from src.verification.verifier import EvidenceVerifier


class VerifiedResearchWorkflow:
    def __init__(self, workflow, verifier):
        self.workflow = workflow
        self.verifier = verifier

    @classmethod
    def from_project(cls):
        config = json.loads(
            (PROJECT_ROOT / "config/verification.json")
            .read_text(encoding="utf-8")
        )

        workflow = ResearchWorkflow.from_project()

        verifier = EvidenceVerifier(
            NLIEngine(config),
            config,
        )

        return cls(workflow, verifier)

    def run(self, question, claims):
        if not claims:
            raise ValueError(
                "At least one explicit claim is required"
            )

        if len(claims) > 10:
            raise ValueError("Too many research claims")

        if any(
            not isinstance(claim, str)
            or not claim.strip()
            for claim in claims
        ):
            raise ValueError("Invalid research claim")

        research = self.workflow.run(question)

        if research["status"] == "VALIDATION_FAILED":
            raise ValueError(
                "Research provenance validation failed"
            )

        assessments = [
            self.verifier.verify(
                claim,
                research["evidence"],
            )
            for claim in claims
        ]

        return {
            "research": research,
            "claim_assessments": assessments,
            "verification_scope": "abstract_level_nli",
            "scientific_truth_established": False,
        }
