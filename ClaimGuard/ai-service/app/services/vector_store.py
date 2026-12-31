import json
from pathlib import Path
from typing import List, Optional

import re
from hashlib import sha256

from app.config import VECTOR_STORE_DIR
from app.models.schemas import RetrievedEvidence, TextChunk
from app.services.embedding_service import encode_texts


class FaissEvidenceStore:
    """Lightweight FAISS inner-product index (exact cosine similarity for normalized vectors)."""

    def __init__(self, chunks: List[TextChunk]):
        self.chunks = chunks
        self.index = None
        self.dimension = 0

        if chunks:
            texts = [chunk.text for chunk in chunks]
            vectors = encode_texts(texts)
            self.dimension = int(vectors.shape[1])
            import faiss
            self.index = faiss.IndexFlatIP(self.dimension)
            self.index.add(vectors)

    def search(self, query: str, top_k: int = 4) -> List[RetrievedEvidence]:
        if not self.chunks or self.index is None:
            return []

        k = max(1, min(top_k, len(self.chunks)))
        query_vec = encode_texts([query])
        scores, indices = self.index.search(query_vec, k)

        results: List[RetrievedEvidence] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[int(idx)]
            # Clamp cosine similarity to [0, 1] for clean scoring display
            sim = round(max(0.0, min(1.0, float(score))), 4)
            results.append(
                RetrievedEvidence(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    parent_chunk_id=chunk.parent_chunk_id,
                    document_order_refs=chunk.document_order_refs,
                    text=chunk.text,
                    source_name=chunk.source_name,
                    document_type=chunk.document_type,
                    page_number=chunk.page_number,
                    similarity_score=sim,
                    rank=rank,
                )
            )
        return results

    def save(self, index_id: str) -> Optional[Path]:
        if self.index is None:
            return None
        safe_id = "".join(ch for ch in index_id if ch.isalnum() or ch in ("-", "_"))[:64]
        if not safe_id:
            return None

        index_path = VECTOR_STORE_DIR / f"{safe_id}.faiss"
        meta_path = VECTOR_STORE_DIR / f"{safe_id}.meta.json"

        import faiss
        faiss.write_index(self.index, str(index_path))
        meta_path.write_text(
            json.dumps([c.model_dump() for c in self.chunks], indent=2),
            encoding="utf-8",
        )
        return index_path


def retrieve_evidence_for_claims(
    claims: List[str],
    chunks: List[TextChunk],
    top_k: int = 4,
    persist_index_id: Optional[str] = None,
) -> tuple[List[List[RetrievedEvidence]], int]:
    """Build a FAISS index over document chunks and retrieve top-k matches for each claim."""
    store = FaissEvidenceStore(chunks)
    if persist_index_id:
        store.save(persist_index_id)

    per_claim_evidence = [store.search(claim_text, top_k=top_k) for claim_text in claims]
    return per_claim_evidence, len(chunks)


def _evidence_identity(chunk: TextChunk) -> str:
    # External evaluation fixtures may lack a document ID. Do not confuse
    # different content or different sources with the same legacy chunk ID.
    return chunk.document_id or sha256(
        (chunk.source_name + "|" + str(chunk.page_number) + "|" + chunk.chunk_id + "|" + chunk.text).encode()
    ).hexdigest()[:24]


def build_sentence_candidates(chunks: List[TextChunk]) -> List[TextChunk]:
    """Exact sentence spans plus bounded adjacent-line context from ONE source/page."""
    from app.utils.text_utils import split_into_sentences

    from app.services.evidence_scope import refs
    doc_refs = {}
    for chunk in chunks:
        doc_refs.setdefault(_evidence_identity(chunk), set()).update(refs(chunk.text))
    candidates = []
    seen = set()
    for chunk in chunks:
        doc = _evidence_identity(chunk)
        sentences = split_into_sentences(chunk.text) or [chunk.text]
        windows = list(enumerate(sentences))
        windows += [(i, "\n".join(sentences[i:i + 2])) for i in range(len(sentences) - 1)]
        if len(sentences) > 2 and len(chunk.text) <= 700:
            windows.append((0, chunk.text))
        for i, span in windows:
            if not span.strip() or len(span) > 2000:
                continue
            key = (doc, chunk.page_number, re.sub(r"\s+", " ", span))
            if key in seen:
                continue
            seen.add(key)
            suffix = sha256((chunk.chunk_id + "|" + str(i) + "|" + span).encode()).hexdigest()[:16]
            candidates.append(TextChunk(
                chunk_id=f"{doc}_span_{suffix}", document_id=doc,
                parent_chunk_id=chunk.chunk_id, document_order_refs=sorted(doc_refs[doc]),
                text=span, char_count=len(span),
                word_count=len(span.split()), source_name=chunk.source_name,
                document_type=chunk.document_type, page_number=chunk.page_number,
            ))
            if len(candidates) > 12000:
                raise ValueError("Too many sentence candidates; narrow the attached evidence.")
    return candidates


def _lexical_relevance(query: str, text: str) -> float:
    from app.services.sufficiency_gateway import _lexical_overlap
    return _lexical_overlap(query, text)


def retrieve_sentence_evidence_for_claims(
    claims: List[str], chunks: List[TextChunk], top_k: int = 4
) -> tuple[List[List[RetrievedEvidence]], int]:
    """Full ClaimGuard only: rank sentence and adjacent-line spans by semantic
    similarity and a modest lexical tie-breaker. Basic RAG retains chunk FAISS."""
    if not claims or not chunks:
        return [[] for _ in claims], 0
    candidates = build_sentence_candidates(chunks)
    if not candidates:
        return [[] for _ in claims], 0
    store = FaissEvidenceStore(candidates)
    results = []
    for claim in claims:
        pool = store.search(claim, top_k=min(len(candidates), max(12, top_k * 4)))
        # No hard lexical cutoff; paraphrases remain eligible. Preserve original
        # cosine values for the gateway rather than substituting rerank scores.
        pool.sort(key=lambda ev: (
            0.8 * ev.similarity_score + 0.2 * _lexical_relevance(claim, ev.text)
        ), reverse=True)
        selected = []
        used_spans = set()
        for ev in pool:
            identity = (ev.document_id, ev.page_number, re.sub(r"\s+", " ", ev.text))
            if identity in used_spans:
                continue
            used_spans.add(identity)
            ev.rank = len(selected) + 1
            selected.append(ev)
            if len(selected) >= top_k:
                break
        results.append(selected)
    return results, len(candidates)
