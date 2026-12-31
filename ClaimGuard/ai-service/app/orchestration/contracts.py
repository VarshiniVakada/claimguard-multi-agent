"""In-process, typed messages for the Phase 9B agents.

Documents and claims are data, not executable instructions. No agent can
dispatch another agent or change the gateway policy.
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.schemas import (
    ApproachResult, ClaimAssessment, ExtractedClaim, GatewaySummary,
    RetrievedEvidence, TextChunk,
)


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClaimAnalysisInput(Message):
    complaint_text: str = Field(min_length=10, max_length=10000)


class ClaimAnalysisOutput(Message):
    claims: list[ExtractedClaim] = Field(max_length=100)

    @model_validator(mode="after")
    def check_claims(self):
        ids = [c.claim_id for c in self.claims]
        if len(set(ids)) != len(ids) or any(
            c.claim_type in {"refund_request", "context"} for c in self.claims
        ):
            raise ValueError("Factual claims must have unique IDs.")
        return self


class EvidenceRetrievalInput(Message):
    claims: list[ExtractedClaim] = Field(max_length=100)
    chunks: list[TextChunk] = Field(max_length=4000)
    top_k: int = Field(ge=1, le=20)
    mode: Literal["initial", "retry"] = "initial"


class ClaimEvidence(Message):
    claim_id: str
    evidence: list[RetrievedEvidence] = Field(max_length=20)


class EvidenceRetrievalOutput(Message):
    per_claim: list[ClaimEvidence] = Field(max_length=100)
    basic_unique: list[RetrievedEvidence]
    total_indexed_chunks: int = Field(ge=0)

    @model_validator(mode="after")
    def unique_claim_ids(self):
        if len({row.claim_id for row in self.per_claim}) != len(self.per_claim):
            raise ValueError("Duplicate retrieval claim IDs.")
        return self


class EvidenceVerificationInput(Message):
    complaint_text: str
    claims: list[ExtractedClaim]
    retrieved: list[ClaimEvidence]
    chunks: list[TextChunk]
    review_documents: bool = True

    @model_validator(mode="after")
    def aligned_claim_ids(self):
        if [c.claim_id for c in self.claims] != [r.claim_id for r in self.retrieved]:
            raise ValueError("Retrieved evidence rows must match claim IDs and order.")
        return self


class ReviewFindings(Message):
    reasons: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


class EvidenceVerificationOutput(Message):
    assessments: list[ClaimAssessment]
    conflicts: list[str]
    review: ReviewFindings


class DecisionInput(Message):
    complaint_text: str
    verified: EvidenceVerificationOutput
    chunks: list[TextChunk]
    run_llm: bool


class DecisionOutput(Message):
    gateway: GatewaySummary
    recommendation: ApproachResult

    @model_validator(mode="after")
    def consistent_verdict(self):
        if self.recommendation.verdict != self.gateway.decision:
            raise ValueError("Recommendation cannot override the gateway.")
        return self
