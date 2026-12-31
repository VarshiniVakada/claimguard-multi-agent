from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import CORS_ORIGINS
from app.routes.extraction import router as extraction_router
from app.routes.health import router as health_router
from app.routes.retrieval import router as retrieval_router
from app.routes.verify import router as verify_router

app = FastAPI(
    title="ClaimGuard AI Service",
    description=(
        "AI/NLP microservice for document extraction (PyMuPDF & python-docx), "
        "semantic retrieval (Sentence Transformers + FAISS), NLI contradiction detection, "
        "and the Evidence Sufficiency Gateway."
    ),
    version="0.7.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
def root():
    return {
        "success": True,
        "service": "ClaimGuard AI Service",
        "docs": "/docs",
        "health": "/health",
    }


app.include_router(health_router)
app.include_router(extraction_router)
app.include_router(retrieval_router)
app.include_router(verify_router)
