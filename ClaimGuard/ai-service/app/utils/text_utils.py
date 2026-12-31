import re
from typing import List, Optional
from app.models.schemas import TextChunk


def clean_text(raw: str) -> str:
    """Normalize extracted document text while keeping paragraph breaks intact."""
    if not raw:
        return ""

    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_sentences(text: str) -> List[str]:
    """Split sentences while preserving currency abbreviations."""
    if not text:
        return []

    segments: List[str] = []
    for paragraph in text.split("\n"):
        line = paragraph.strip()
        if not line:
            continue

        start = 0
        for match in re.finditer(r"(?<=[.!?])\s+", line):
            before = line[:match.start()]
            after = line[match.end():]

            # Preserve amounts such as Rs. 35000.
            if (
                re.search(r"\b(?:Rs|INR|No|Ref|Inv)\.$", before, re.IGNORECASE)
                and re.match(r"\d", after)
            ):
                continue

            sentence = line[start:match.start()].strip()
            if sentence:
                segments.append(sentence)
            start = match.end()

        remaining = line[start:].strip()
        if remaining:
            segments.append(remaining)

    return segments


def chunk_text(
    text: str,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
    source_name: str = "document",
    document_type: str = "other",
    page_number: Optional[int] = None,
    id_prefix: str = "chunk",
    document_id: Optional[str] = None,
) -> List[TextChunk]:
    """Group sentences into overlapping chunks so evidence context is never cut abruptly."""
    cleaned = clean_text(text)
    if not cleaned:
        return []

    sentences = split_into_sentences(cleaned)
    chunks: List[TextChunk] = []
    current_parts: List[str] = []
    current_len = 0

    def emit_chunk(parts: List[str]) -> None:
        # Keep normalized line/sentence boundaries for invoice fields and citations.
        chunk_body = "\n".join(parts).strip()
        if not chunk_body:
            return
        chunks.append(
            TextChunk(
                chunk_id=f"{id_prefix}_{len(chunks) + 1}",
                text=chunk_body,
                document_id=document_id,
                char_count=len(chunk_body),
                word_count=len(chunk_body.split()),
                source_name=source_name,
                document_type=document_type,
                page_number=page_number,
            )
        )

    for sentence in sentences:
        sent_len = len(sentence)

        if sent_len > chunk_size:
            if current_parts:
                emit_chunk(current_parts)
                current_parts = []
                current_len = 0
            step = max(chunk_size - chunk_overlap, 1)
            for start in range(0, sent_len, step):
                piece = sentence[start : start + chunk_size].strip()
                if piece:
                    emit_chunk([piece])
            continue

        projected = current_len + sent_len + (1 if current_parts else 0)
        if projected > chunk_size and current_parts:
            emit_chunk(current_parts)

            overlap_parts: List[str] = []
            overlap_len = 0
            for prev in reversed(current_parts):
                if overlap_len + len(prev) > chunk_overlap:
                    break
                overlap_parts.insert(0, prev)
                overlap_len += len(prev) + 1

            current_parts = overlap_parts
            current_len = sum(len(p) for p in current_parts) + max(len(current_parts) - 1, 0)

        current_parts.append(sentence)
        current_len += sent_len + (1 if len(current_parts) > 1 else 0)

    if current_parts:
        emit_chunk(current_parts)

    return chunks
