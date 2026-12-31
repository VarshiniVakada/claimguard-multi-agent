from typing import Optional
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.models.schemas import ExtractPathRequest, ExtractionResponse
from app.services.document_extractor import extract_from_bytes, extract_from_path

router = APIRouter(prefix="/api", tags=["Document Extraction"])


@router.post("/extract", response_model=ExtractionResponse)
async def extract_uploaded_document(
    file: UploadFile = File(..., description="PDF, DOCX, or TXT evidence file"),
    document_type: str = Form(default="other"),
    chunk_size: Optional[int] = Form(default=None),
    chunk_overlap: Optional[int] = Form(default=None),
):
    """Extract cleaned text and overlapping chunks from an uploaded document."""
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        return extract_from_bytes(
            filename=file.filename or "document.txt",
            data=data,
            document_type=document_type,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Document extraction failed: {exc}")


@router.post("/extract-path", response_model=ExtractionResponse)
def extract_document_by_path(payload: ExtractPathRequest):
    """Extract text from a file already saved on disk (used by Node.js backend)."""
    try:
        return extract_from_path(
            file_path=payload.file_path,
            document_type=payload.document_type,
            source_name=payload.source_name,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Document extraction failed: {exc}")
