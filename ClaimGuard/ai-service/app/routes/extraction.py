from typing import Optional
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, Depends

from app.config import MAX_FILE_BYTES
from app.models.schemas import ExtractionResponse
from app.security import require_service_key
from app.services.document_extractor import extract_from_bytes

router = APIRouter(prefix="/api", tags=["Document Extraction"], dependencies=[Depends(require_service_key)])

DOCUMENT_TYPES = {"invoice", "warranty", "bank_statement", "delivery_log", "service_report", "official_email", "chat_log", "other"}


@router.post("/extract", response_model=ExtractionResponse)
async def extract_uploaded_document(
    file: UploadFile = File(...),
    document_type: str = Form(default="other"),
    document_id: Optional[str] = Form(default=None),
    chunk_size: Optional[int] = Form(default=None),
    chunk_overlap: Optional[int] = Form(default=None),
):
    """Receive file bytes from the authenticated backend; never interpret a client path."""
    try:
        if document_type not in DOCUMENT_TYPES:
            raise HTTPException(status_code=400, detail="Invalid evidence document type.")
        data = await file.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail="File exceeds 10 MB.")
        return extract_from_bytes(
            filename=file.filename or "document.txt",
            data=data, document_type=document_type, document_id=document_id,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Document extraction failed.") from exc
    finally:
        await file.close()


@router.post("/extract-path", deprecated=True)
def retired_path_endpoint():
    # Intentionally does not accept or read a filesystem path.
    raise HTTPException(status_code=410, detail="Path extraction retired. Use authenticated multipart /api/extract.")
