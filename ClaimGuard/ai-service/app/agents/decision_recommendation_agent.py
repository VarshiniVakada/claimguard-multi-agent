from collections.abc import Callable

from app.agents.base_agent import BaseAgent
from app.models.schemas import ApproachResult, EvidenceCitation
from app.orchestration.contracts import DecisionInput, DecisionOutput
from app.services.evidence_conflict_service import apply_review_findings
from app.services.sufficiency_gateway import evaluate_gateway


class DecisionRecommendationAgent(BaseAgent[DecisionInput, DecisionOutput]):
    name = "decision_recommendation"
    objective = "Apply ESG and issue a citation-grounded recommendation without overriding it."
    tools = ("evidence_sufficiency_gateway", "grounded_citation_renderer", "allowlisted_Ollama_action")
    input_model = DecisionInput
    output_model = DecisionOutput

    def __init__(self, render_recommendation: Callable[..., ApproachResult],
                 citation_label: Callable[[EvidenceCitation], str]):
        self.render_recommendation = render_recommendation
        self.citation_label = citation_label

    def execute(self, request: DecisionInput) -> DecisionOutput:
        verified = request.verified
        gateway = evaluate_gateway(
            verified.assessments, verified.conflicts, [c.document_type for c in request.chunks],
        )
        review = verified.review
        gateway, sources = apply_review_findings(gateway, review.reasons, review.notes, review.sources)
        recommendation = self.render_recommendation(
            request.complaint_text, verified.assessments, gateway, run_llm=request.run_llm,
        )
        for source in sources:
            item = next((c for c in request.chunks if (
                f"{c.source_name} [{c.document_id}]" if c.document_id else c.source_name
            ) == source), None)
            citation = EvidenceCitation(
                citation_id=f"C{len(recommendation.citation_details)+1}",
                role="document_review", source_name=item.source_name if item else source,
                document_id=item.document_id if item else None,
            )
            recommendation.citation_details.append(citation)
            recommendation.citations.append(self.citation_label(citation))
        if sources:
            recommendation.warnings.append(
                "Independent evidence consistency review: reported discrepancies require "
                "manual reconciliation; claim-level scores and counts are unchanged."
            )
        return DecisionOutput(gateway=gateway, recommendation=recommendation)
