from io import BytesIO
import hashlib
import re
from zipfile import BadZipFile, ZipFile
from pathlib import Path
from typing import List, Optional, Tuple

import pymupdf  # PyMuPDF
from docx import Document as DocxDocument

from app.config import (DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, MAX_FILE_BYTES,
    MAX_EXPANDED_DOCX_BYTES, MAX_DOCUMENT_PAGES, MAX_DOCUMENT_TEXT_CHARS, MAX_CHUNKS)
from app.models.schemas import ExtractionResponse, TextChunk
from app.utils.text_utils import chunk_text, clean_text

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}




def validate_document_bytes(filename: str, data: bytes) -> str:
    """Reject mislabeled files, unsafe OOXML containers, empty/oversized or binary text."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported file format. Allowed formats: PDF, DOCX, TXT.")
    if not data or len(data) > MAX_FILE_BYTES:
        raise ValueError("File must contain 1 byte to 10 MB.")
    if ext == ".pdf":
        if not data.startswith(b"%PDF-") or b"%%EOF" not in data[-2048:]:
            raise ValueError("Invalid PDF content.")
    elif ext == ".docx":
        if not data.startswith(b"PK\x03\x04"):
            raise ValueError("Invalid DOCX content.")
        try:
            with ZipFile(BytesIO(data)) as archive:
                entries = archive.infolist()
                names = {entry.filename for entry in entries}
                required = {"[Content_Types].xml", "_rels/.rels", "word/document.xml"}
                if not required <= names or len(names) != len(entries):
                    raise ValueError("Invalid DOCX structure.")
                if len(entries) > 1000 or sum(e.file_size for e in entries) > MAX_EXPANDED_DOCX_BYTES:
                    raise ValueError("DOCX expanded size or entry count exceeds limits.")
                for entry in entries:
                    name = entry.filename.replace("\\", "/")
                    if (entry.flag_bits & 1 or name.startswith("/") or ".." in name.split("/")
                            or re.match(r"^[A-Za-z]:", name)
                            or name.lower().endswith("vbaproject.bin")):
                        raise ValueError("Unsupported or unsafe DOCX entry.")
        except BadZipFile as exc:
            raise ValueError("Invalid DOCX archive.") from exc
    elif ext == ".txt":
        # UTF-8 (including BOM) and printable Latin-1 remain supported.
        # Reject embedded controls/binary data instead of decoding arbitrary bytes.
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
        if not text.strip() or any((ord(c) < 32 and c not in "\t\r\n") or 127 <= ord(c) < 160 for c in text):
            raise ValueError("Invalid or empty text document.")
    return ext


def _check_text_budget(pages: List[Tuple[int, str]]) -> None:
    if sum(len(text) for _, text in pages) > MAX_DOCUMENT_TEXT_CHARS:
        raise ValueError("Document exceeds the extracted-text limit.")


def _extract_pdf_pages(data: bytes) -> Tuple[List[Tuple[int, str]], dict]:
    """Extract text page-by-page from a PDF using PyMuPDF."""
    pages: List[Tuple[int, str]] = []
    meta = {}

    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        if pdf.is_encrypted or not pdf.is_pdf or len(pdf) > MAX_DOCUMENT_PAGES:
            raise ValueError("Encrypted, invalid or oversized PDF.")
        meta = {
            "pdf_title": (pdf.metadata or {}).get("title") or "",
            "pdf_author": (pdf.metadata or {}).get("author") or "",
        }
        for page_index in range(len(pdf)):
            page = pdf[page_index]
            page_text = clean_text(page.get_text("text"))
            pages.append((page_index + 1, page_text))
            _check_text_budget(pages)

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
    document_id: Optional[str] = None,
) -> ExtractionResponse:
    ext = validate_document_bytes(filename, data)
    eff_chunk_size = chunk_size if chunk_size is not None else DEFAULT_CHUNK_SIZE
    eff_chunk_overlap = chunk_overlap if chunk_overlap is not None else DEFAULT_CHUNK_OVERLAP

    if not (100 <= eff_chunk_size <= 2000 and 0 <= eff_chunk_overlap < eff_chunk_size):
        raise ValueError("Invalid chunk size/overlap.")
    try:
        if ext == ".pdf":
            pages, meta = _extract_pdf_pages(data)
        elif ext == ".docx":
            pages, meta = _extract_docx_text(data)
        else:
            pages, meta = _extract_txt_text(data)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Document is unreadable or malformed.") from exc
    _check_text_budget(pages)

    all_chunks: List[TextChunk] = []
    full_text_parts: List[str] = []
    warnings: List[str] = []

    if document_id is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", document_id):
        raise ValueError("Invalid document identifier.")
    # Backend supplies an immutable evidence ID. Direct extraction gets a
    # content-based namespace rather than relying on the display filename.
    stable_id = document_id or hashlib.sha256(filename.encode("utf-8") + b"\0" + data).hexdigest()[:32]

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
            page_number=page_num if ext == ".pdf" else None,
            id_prefix=f"{stable_id}_p{page_num}",
            document_id=stable_id,
        )
        all_chunks.extend(page_chunks)
        if len(all_chunks) > MAX_CHUNKS:
            raise ValueError("Document produces too many chunks.")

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
