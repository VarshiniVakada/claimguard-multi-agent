from fastapi import APIRouter
from app.config import EMBEDDING_MODEL, NLI_MODEL, OLLAMA_BASE_URL, OLLAMA_MODEL
from app.models.schemas import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        embedding_model=EMBEDDING_MODEL,
        nli_model=NLI_MODEL,
        ollama_model=OLLAMA_MODEL,
        ollama_base_url=OLLAMA_BASE_URL,
    )
