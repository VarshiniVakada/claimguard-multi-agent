from app.agents.base_agent import AgentInputError, BaseAgent
from app.orchestration.contracts import ClaimAnalysisInput, ClaimAnalysisOutput
from app.services.claim_extractor import extract_claims


class ClaimAnalysisAgent(BaseAgent[ClaimAnalysisInput, ClaimAnalysisOutput]):
    name = "claim_analysis"
    objective = "Extract and preserve atomic factual claims and their entities."
    tools = ("atomic_claim_extractor",)
    input_model = ClaimAnalysisInput
    output_model = ClaimAnalysisOutput

    def execute(self, request: ClaimAnalysisInput) -> ClaimAnalysisOutput:
        claims = [
            c for c in extract_claims(request.complaint_text)
            if c.claim_type not in {"refund_request", "context"}
        ]
        if len(claims) > 100:
            raise AgentInputError("Complaint contains too many factual clauses.")
        return ClaimAnalysisOutput(claims=claims)
