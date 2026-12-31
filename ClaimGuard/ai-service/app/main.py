from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.config import CORS_ORIGINS, MAX_HTTP_BODY_BYTES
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
    version="0.8.0",
)

class BodyLimitMiddleware:
    """ASGI body budget for both fixed-length and chunked HTTP input."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH"}:
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        try:
            declared = int(headers.get(b"content-length", b"0"))
            if declared < 0:
                raise ValueError("negative size")
        except ValueError:
            return await JSONResponse({"detail": "Invalid Content-Length."}, status_code=400)(scope, receive, send)
        if declared > MAX_HTTP_BODY_BYTES:
            return await JSONResponse({"detail": "Request body too large."}, status_code=413)(scope, receive, send)
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            piece = message.get("body", b"")
            if len(body) + len(piece) > MAX_HTTP_BODY_BYTES:
                return await JSONResponse({"detail": "Request body too large."}, status_code=413)(scope, receive, send)
            body.extend(piece)
            if not message.get("more_body", False):
                break
        delivered = False
        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()
        await self.app(scope, replay, send)


app.add_middleware(BodyLimitMiddleware)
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
