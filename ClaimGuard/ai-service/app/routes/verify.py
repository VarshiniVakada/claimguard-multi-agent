from fastapi import APIRouter, HTTPException, Depends

from app.security import require_service_key
from app.config import DEFAULT_TOP_K, NLI_MODEL
from app.models.schemas import (
    CompareRequest,
    CompareResponse,
    NLIPairRequest,
    NLIPairResponse,
)
from app.pipelines.comparison_pipelines import compare_all_approaches
from app.services.nli_service import predict_nli_batch

router = APIRouter(prefix="/api/verify", tags=["Verification & Sufficiency Gateway"], dependencies=[Depends(require_service_key)])


@router.post("/nli", response_model=NLIPairResponse)
def check_nli_pair(payload: NLIPairRequest):
    """Run Natural Language Inference on a single (evidence, claim) pair."""
    try:
        res = predict_nli_batch([(payload.evidence, payload.claim)])[0]
        return NLIPairResponse(
            label=str(res["label"]),
            entailment=float(res["entailment"]),
            contradiction=float(res["contradiction"]),
            neutral=float(res["neutral"]),
            model=NLI_MODEL,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail="NLI inference failed.")


@router.post("/compare", response_model=CompareResponse)
def compare_approaches_endpoint(payload: CompareRequest):
    """
    Compare Approach 1 (Ordinary LLM), Approach 2 (Basic RAG), and
    Approach 3 (Complete ClaimGuard with Evidence Sufficiency Gateway).
    """
    try:
        top_k = payload.top_k if payload.top_k is not None else DEFAULT_TOP_K
        return compare_all_approaches(
            complaint_text=payload.complaint_text,
            chunks=payload.chunks,
            top_k=top_k,
            run_llm=payload.run_llm,
            workflow_mode=payload.workflow_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid or oversized verification input.") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Verification comparison failed.")
