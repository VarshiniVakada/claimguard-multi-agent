from fastapi import APIRouter, HTTPException, Depends

from app.security import require_service_key
from app.config import DEFAULT_TOP_K, EMBEDDING_MODEL
from app.models.schemas import (
    ClaimExtractionRequest,
    ClaimExtractionResponse,
    ClaimRetrievalResult,
    RetrieveRequest,
    RetrieveResponse,
)
from app.services.claim_extractor import extract_claims, extract_entities
from app.services.vector_store import retrieve_evidence_for_claims

router = APIRouter(prefix="/api", tags=["Claims & Retrieval"], dependencies=[Depends(require_service_key)])


@router.post("/extract-claims", response_model=ClaimExtractionResponse)
def extract_claims_endpoint(payload: ClaimExtractionRequest):
    """Split a consumer complaint into atomic verifiable claims and key entities."""
    claims = extract_claims(payload.complaint_text)
    entities = extract_entities(payload.complaint_text)
    return ClaimExtractionResponse(
        claim_count=len(claims),
        claims=claims,
        entities=entities,
    )


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve_evidence_endpoint(payload: RetrieveRequest):
    """Extract claims, embed document chunks with Sentence Transformers, and search via FAISS."""
    try:
        if payload.persist_index_id is not None:
            raise HTTPException(status_code=400, detail="Index persistence is disabled for HTTP requests.")
        top_k = payload.top_k if payload.top_k is not None else DEFAULT_TOP_K
        claims = extract_claims(payload.complaint_text)
        if len(claims) > 100:
            raise HTTPException(status_code=400, detail="Too many claim clauses.")
        claim_texts = [c.text for c in claims]

        evidence_lists, total_indexed = retrieve_evidence_for_claims(
            claims=claim_texts,
            chunks=payload.chunks,
            top_k=top_k,
            persist_index_id=payload.persist_index_id,
        )

        results = [
            ClaimRetrievalResult(claim=claim, evidence=evidence)
            for claim, evidence in zip(claims, evidence_lists)
        ]

        return RetrieveResponse(
            query_count=len(claims),
            top_k=top_k,
            embedding_model=EMBEDDING_MODEL,
            total_indexed_chunks=total_indexed,
            results=results,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Semantic retrieval failed.")
