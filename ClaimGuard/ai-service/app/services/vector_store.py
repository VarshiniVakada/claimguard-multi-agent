import json
from pathlib import Path
from typing import List, Optional

import faiss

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
