from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    success: bool = True
    service: str = "ClaimGuard AI Service"
    version: str = "0.9.1"
    architecture_version: str = "phase-9c-v1"
    extractors: List[str] = Field(default_factory=lambda: ["pymupdf", "python-docx", "txt"])
    embedding_model: str
    nli_model: str
    ollama_model: str
    ollama_base_url: str


class TextChunk(BaseModel):
    chunk_id: str
    text: str = Field(..., max_length=4000)
    document_id: Optional[str] = Field(default=None, max_length=128)
    parent_chunk_id: Optional[str] = None
    document_order_refs: List[str] = Field(default_factory=list)
    char_count: int
    word_count: int
    source_name: str = Field(..., max_length=512)
    document_type: str = "other"
    page_number: Optional[int] = None


class ExtractionResponse(BaseModel):
    success: bool = True
    filename: str
    file_type: str
    document_type: str = "other"
    page_count: int
    char_count: int
    word_count: int
    chunk_count: int
    full_text: str
    chunks: List[TextChunk]
    warnings: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


# --- Phase 6: Claim Extraction & Semantic Retrieval (FAISS) ---


class ExtractedEntities(BaseModel):
    order_ids: List[str] = Field(default_factory=list)
    amounts: List[str] = Field(default_factory=list)
    dates: List[str] = Field(default_factory=list)
    defect_terms: List[str] = Field(default_factory=list)


class ExtractedClaim(BaseModel):
    claim_id: str
    text: str
    claim_type: str = "general"
    entities: ExtractedEntities = Field(default_factory=ExtractedEntities)
    source_text: Optional[str] = None


class ClaimExtractionRequest(BaseModel):
    complaint_text: str = Field(..., min_length=5, max_length=10000)


class ClaimExtractionResponse(BaseModel):
    success: bool = True
    claim_count: int
    claims: List[ExtractedClaim]
    entities: ExtractedEntities


class RetrievedEvidence(BaseModel):
    chunk_id: str
    document_id: Optional[str] = None
    parent_chunk_id: Optional[str] = None
    document_order_refs: List[str] = Field(default_factory=list)
    text: str
    source_name: str
    document_type: str = "other"
    page_number: Optional[int] = None
    similarity_score: float
    rank: int


class ClaimRetrievalResult(BaseModel):
    claim: ExtractedClaim
    evidence: List[RetrievedEvidence]


class RetrieveRequest(BaseModel):
    complaint_text: str = Field(..., min_length=5, max_length=10000)
    chunks: List[TextChunk] = Field(..., max_length=4000, description="Extracted document chunks to index in FAISS")
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    persist_index_id: Optional[str] = Field(
        default=None,
        description="Optional claim ID to persist the FAISS index inside vector_store/",
    )


class RetrieveResponse(BaseModel):
    success: bool = True
    query_count: int
    top_k: int
    embedding_model: str
    total_indexed_chunks: int
    results: List[ClaimRetrievalResult]


# --- Phase 7: Reliability, NLI Contradiction Detection & Evidence Sufficiency Gateway ---


class NLIPairRequest(BaseModel):
    evidence: str = Field(..., min_length=3, max_length=4000, description="Premise text from a supporting document")
    claim: str = Field(..., min_length=3, max_length=10000, description="Hypothesis statement from the consumer complaint")


class NLIPairResponse(BaseModel):
    success: bool = True
    label: str
    entailment: float
    contradiction: float
    neutral: float
    model: str


class AssessedEvidence(BaseModel):
    chunk_id: str
    document_id: Optional[str] = None
    parent_chunk_id: Optional[str] = None
    supporting_text: Optional[str] = None
    contradicting_text: Optional[str] = None
    text: str
    source_name: str
    document_type: str = "other"
    page_number: Optional[int] = None
    similarity_score: float
    reliability_score: float
    reliability_tier: str
    authenticity_status: str = "UNVERIFIED"
    entity_match_score: float
    nli_label: str
    entailment_score: float
    contradiction_score: float
    neutral_score: float
    combined_score: float
    conflict_notes: List[str] = Field(default_factory=list)


class ClaimAssessment(BaseModel):
    claim: ExtractedClaim
    verdict: str
    support_score: float
    contradiction_risk: float
    best_reliability: float
    conflict_notes: List[str] = Field(default_factory=list)
    evidence: List[AssessedEvidence] = Field(default_factory=list)


class GatewaySummary(BaseModel):
    decision: str  # SUFFICIENT | PARTIAL | CONTRADICTORY | INSUFFICIENT
    sufficiency_score: float
    avg_support_score: float
    avg_reliability_score: float
    coverage_score: float
    max_contradiction_risk: float
    total_claims: int
    supported_claims: int
    partially_supported_claims: int
    contradicted_claims: int
    unsupported_claims: int
    recommended_action: str
    rationale: str
    detected_conflicts: List[str] = Field(default_factory=list)
    review_notes: List[str] = Field(default_factory=list)
    missing_evidence: List[str] = Field(default_factory=list)
    thresholds: Dict[str, float] = Field(default_factory=dict)


class EvidenceCitation(BaseModel):
    citation_id: str
    claim_id: Optional[str] = None
    role: str  # support | conflict | document_review
    source_name: str
    document_id: Optional[str] = None
    page_number: Optional[int] = None
    chunk_id: Optional[str] = None
    parent_chunk_id: Optional[str] = None
    matched_text: Optional[str] = None


class ApproachResult(BaseModel):
    approach: str
    label: str
    assessment: str
    verdict: str
    used_retrieval: bool
    used_reliability_scoring: bool
    used_nli: bool
    used_sufficiency_gateway: bool
    citations: List[str] = Field(default_factory=list)
    citation_details: List[EvidenceCitation] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    latency_ms: int = 0
    model: str
    used_ollama: bool = False


class CompareRequest(BaseModel):
    complaint_text: str = Field(..., min_length=10, max_length=10000)
    chunks: List[TextChunk] = Field(default_factory=list, max_length=4000)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    workflow_mode: Literal["adaptive", "sequential"] = "adaptive"
    run_llm: bool = Field(
        default=True,
        description="Set false to evaluate only retrieval, NLI, and Evidence Sufficiency Gateway rapidly",
    )


AgentName = Literal["claim_analysis", "evidence_retrieval", "evidence_verification", "decision_recommendation"]


class AgentTraceStep(BaseModel):
    agent: AgentName
    status: Literal["completed", "failed"]
    latency_ms: int = Field(ge=0)


RoutingStopReason = Literal[
    "no_factual_claims", "no_evidence", "all_claims_supported", "conflict_detected",
    "record_review_required", "search_exhausted", "retry_no_new_spans",
    "retry_completed", "retry_budget_exhausted", "retry_conflict_detected",
]


class AdaptiveRoutingTrace(BaseModel):
    retry_limit: Literal[1] = 1
    retry_attempts: int = Field(ge=0, le=1)
    initial_support_gaps: int = Field(ge=0, le=100)
    remaining_support_gaps: int = Field(ge=0, le=100)
    target_claim_ids: List[str] = Field(default_factory=list, max_length=10)
    retry_top_k: int = Field(ge=0, le=20)
    new_spans: int = Field(ge=0, le=80)
    reverified_claims: int = Field(ge=0, le=10)
    stop_reason: RoutingStopReason


class AgentTrace(BaseModel):
    run_id: str
    stages: List[AgentTraceStep]
    total_latency_ms: int = Field(ge=0)
    routing: Optional[AdaptiveRoutingTrace] = None


class CompareResponse(BaseModel):
    success: bool = True
    pipeline_version: str = "phase-9a-v1"
    architecture_version: Optional[str] = None
    agent_trace: Optional[AgentTrace] = None
    total_indexed_chunks: int
    claim_count: int
    gateway: GatewaySummary
    claim_assessments: List[ClaimAssessment]
    approaches: Dict[str, ApproachResult]
