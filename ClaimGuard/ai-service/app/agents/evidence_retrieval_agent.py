from app.agents.base_agent import AgentInputError, BaseAgent
from app.orchestration.contracts import (
    ClaimEvidence, EvidenceRetrievalInput, EvidenceRetrievalOutput,
)
from app.services.vector_store import (
    retrieve_evidence_for_claims, retrieve_sentence_evidence_for_claims,
)


class EvidenceRetrievalAgent(BaseAgent[EvidenceRetrievalInput, EvidenceRetrievalOutput]):
    name = "evidence_retrieval"
    objective = "Retrieve and align precise evidence spans, preserving source identity."
    tools = ("FAISS_chunk_retrieval", "FAISS_sentence_retrieval")
    input_model = EvidenceRetrievalInput
    output_model = EvidenceRetrievalOutput

    def __init__(self, basic_retrieve=retrieve_evidence_for_claims,
                 sentence_retrieve=retrieve_sentence_evidence_for_claims):
        self.basic_retrieve = basic_retrieve
        self.sentence_retrieve = sentence_retrieve

    def execute(self, request: EvidenceRetrievalInput) -> EvidenceRetrievalOutput:
        texts = [c.text for c in request.claims]
        if not texts:
            return EvidenceRetrievalOutput(per_claim=[], basic_unique=[], total_indexed_chunks=0)
        try:
            # Retry is full ClaimGuard only. The initial Basic RAG input
            # and its original top-k remain frozen for comparison.
            basic = [[] for _ in texts]
            if request.mode == "initial":
                basic, _ = self.basic_retrieve(
                    claims=texts, chunks=request.chunks, top_k=request.top_k,
                )
            full, total = self.sentence_retrieve(
                claims=texts, chunks=request.chunks, top_k=request.top_k,
            )
        except ValueError as exc:
            if str(exc) == "Too many sentence candidates; narrow the attached evidence.":
                raise AgentInputError("Too many sentence candidates.") from None
            raise
        if len(full) != len(texts) or len(basic) != len(texts):
            raise RuntimeError("Retrieval returned a misaligned result.")
        seen = set()
        unique = []
        for row in basic:
            for ev in row:
                identity = (ev.document_id, ev.source_name, ev.page_number, ev.chunk_id, ev.text)
                if identity not in seen:
                    seen.add(identity)
                    unique.append(ev)
        return EvidenceRetrievalOutput(
            per_claim=[ClaimEvidence(claim_id=c.claim_id, evidence=row)
                       for c, row in zip(request.claims, full)],
            basic_unique=unique,
            total_indexed_chunks=total,
        )
