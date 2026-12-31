from app.agents.base_agent import BaseAgent
from app.orchestration.contracts import (
    EvidenceVerificationInput, EvidenceVerificationOutput, ReviewFindings,
)
from app.services.evidence_conflict_service import find_review_findings
from app.services.sufficiency_gateway import assess_claim_evidence


class EvidenceVerificationAgent(BaseAgent[EvidenceVerificationInput, EvidenceVerificationOutput]):
    name = "evidence_verification"
    objective = "Assess factual support, source reliability and in-scope conflicts."
    tools = ("NLI_batch", "source_reliability", "entity_checks", "document_consistency_review")
    input_model = EvidenceVerificationInput
    output_model = EvidenceVerificationOutput

    def execute(self, request: EvidenceVerificationInput) -> EvidenceVerificationOutput:
        assessments, conflicts = assess_claim_evidence(
            request.claims, [row.evidence for row in request.retrieved],
        )
        review = ReviewFindings()
        if request.claims and request.review_documents:
            reasons, notes, sources = find_review_findings(
                request.complaint_text, request.chunks,
            )
            review = ReviewFindings(reasons=reasons, notes=notes, sources=sources)
        return EvidenceVerificationOutput(
            assessments=assessments, conflicts=conflicts, review=review,
        )
