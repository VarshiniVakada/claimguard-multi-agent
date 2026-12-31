from io import BytesIO
from pathlib import Path
from typing import List, Optional, Tuple

import pymupdf  # PyMuPDF
from docx import Document as DocxDocument

from app.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from app.models.schemas import ExtractionResponse, TextChunk
from app.utils.text_utils import chunk_text, clean_text

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def _extract_pdf_pages(data: bytes) -> Tuple[List[Tuple[int, str]], dict]:
    """Extract text page-by-page from a PDF using PyMuPDF."""
    pages: List[Tuple[int, str]] = []
    meta = {}

    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        meta = {
            "pdf_title": (pdf.metadata or {}).get("title") or "",
            "pdf_author": (pdf.metadata or {}).get("author") or "",
        }
        for page_index in range(len(pdf)):
            page = pdf[page_index]
            page_text = clean_text(page.get_text("text"))
            pages.append((page_index + 1, page_text))

    return pages, meta


def _extract_docx_text(data: bytes) -> Tuple[List[Tuple[int, str]], dict]:
    """Extract paragraphs AND table rows from a DOCX file using python-docx."""
    doc = DocxDocument(BytesIO(data))
    blocks: List[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            blocks.append(text)

    # Consumer invoices and warranty sheets frequently store key facts inside tables
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            row_line = " | ".join(c for c in cells if c)
            if row_line:
                blocks.append(row_line)

    combined = clean_text("\n".join(blocks))
    meta = {
        "paragraphs_found": len(doc.paragraphs),
        "tables_found": len(doc.tables),
    }
    return [(1, combined)], meta


def _extract_txt_text(data: bytes) -> Tuple[List[Tuple[int, str]], dict]:
    """Extract plain text with UTF-8 default and Latin-1 fallback."""
    try:
        decoded = data.decode("utf-8-sig")
        encoding = "utf-8"
    except UnicodeDecodeError:
        decoded = data.decode("latin-1", errors="replace")
        encoding = "latin-1"

    return [(1, clean_text(decoded))], {"encoding": encoding}


def extract_from_bytes(
    filename: str,
    data: bytes,
    document_type: str = "other",
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> ExtractionResponse:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext or 'unknown'}'. Allowed formats: PDF, DOCX, TXT."
        )

    eff_chunk_size = chunk_size if chunk_size is not None else DEFAULT_CHUNK_SIZE
    eff_chunk_overlap = chunk_overlap if chunk_overlap is not None else DEFAULT_CHUNK_OVERLAP

    if ext == ".pdf":
        pages, meta = _extract_pdf_pages(data)
    elif ext == ".docx":
        pages, meta = _extract_docx_text(data)
    else:
        pages, meta = _extract_txt_text(data)

    all_chunks: List[TextChunk] = []
    full_text_parts: List[str] = []
    warnings: List[str] = []

    safe_prefix = Path(filename).stem.lower().replace(" ", "_")[:24] or "doc"

    for page_num, page_text in pages:
        if not page_text:
            continue
        full_text_parts.append(page_text)
        page_chunks = chunk_text(
            text=page_text,
            chunk_size=eff_chunk_size,
            chunk_overlap=eff_chunk_overlap,
            source_name=filename,
            document_type=document_type,
            page_number=page_num,
            id_prefix=f"{safe_prefix}_p{page_num}",
        )
        all_chunks.extend(page_chunks)

    full_text = "\n\n".join(full_text_parts).strip()

    if not full_text:
        warnings.append(
            "No readable text was extracted. If this is a scanned image PDF, OCR is required."
        )

    return ExtractionResponse(
        success=True,
        filename=filename,
        file_type=ext.lstrip("."),
        document_type=document_type,
        page_count=len(pages),
        char_count=len(full_text),
        word_count=len(full_text.split()) if full_text else 0,
        chunk_count=len(all_chunks),
        full_text=full_text,
        chunks=all_chunks,
        warnings=warnings,
        metadata={
            **meta,
            "chunk_size": eff_chunk_size,
            "chunk_overlap": eff_chunk_overlap,
        },
    )


def extract_from_path(
    file_path: str,
    document_type: str = "other",
    source_name: Optional[str] = None,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> ExtractionResponse:
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    display_name = source_name or path.name
    data = path.read_bytes()
    return extract_from_bytes(
        filename=display_name,
        data=data,
        document_type=document_type,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
