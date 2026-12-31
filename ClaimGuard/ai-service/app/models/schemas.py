from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    success: bool = True
    service: str = "ClaimGuard AI Service"
    version: str = "0.7.0"
    extractors: List[str] = Field(default_factory=lambda: ["pymupdf", "python-docx", "txt"])
    embedding_model: str
    nli_model: str
    ollama_model: str
    ollama_base_url: str


class TextChunk(BaseModel):
    chunk_id: str
    text: str
    char_count: int
    word_count: int
    source_name: str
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


class ExtractPathRequest(BaseModel):
    file_path: str = Field(..., description="Absolute path to the uploaded PDF, DOCX, or TXT file")
    document_type: str = Field(default="other", description="Evidence category tag (invoice, warranty, etc.)")
    source_name: Optional[str] = Field(default=None, description="Friendly display filename")
    chunk_size: Optional[int] = Field(default=None, ge=100, le=2000)
    chunk_overlap: Optional[int] = Field(default=None, ge=0, le=500)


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


class ClaimExtractionRequest(BaseModel):
    complaint_text: str = Field(..., min_length=5)


class ClaimExtractionResponse(BaseModel):
    success: bool = True
    claim_count: int
    claims: List[ExtractedClaim]
    entities: ExtractedEntities


class RetrievedEvidence(BaseModel):
    chunk_id: str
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
    complaint_text: str = Field(..., min_length=5)
    chunks: List[TextChunk] = Field(..., description="Extracted document chunks to index in FAISS")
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
    evidence: str = Field(..., min_length=3, description="Premise text from a supporting document")
    claim: str = Field(..., min_length=3, description="Hypothesis statement from the consumer complaint")


class NLIPairResponse(BaseModel):
    success: bool = True
    label: str
    entailment: float
    contradiction: float
    neutral: float
    model: str


class AssessedEvidence(BaseModel):
    chunk_id: str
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
    missing_evidence: List[str] = Field(default_factory=list)
    thresholds: Dict[str, float] = Field(default_factory=dict)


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
    warnings: List[str] = Field(default_factory=list)
    latency_ms: int = 0
    model: str
    used_ollama: bool = False


class CompareRequest(BaseModel):
    complaint_text: str = Field(..., min_length=10)
    chunks: List[TextChunk] = Field(default_factory=list)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    run_llm: bool = Field(
        default=True,
        description="Set false to evaluate only retrieval, NLI, and Evidence Sufficiency Gateway rapidly",
    )


class CompareResponse(BaseModel):
    success: bool = True
    total_indexed_chunks: int
    claim_count: int
    gateway: GatewaySummary
    claim_assessments: List[ClaimAssessment]
    approaches: Dict[str, ApproachResult]
