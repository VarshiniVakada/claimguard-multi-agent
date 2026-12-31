import time
import json
from typing import List

from app.config import DEFAULT_TOP_K, OLLAMA_MODEL
from app.models.schemas import (
    ApproachResult,
    ClaimAssessment,
    EvidenceCitation,
    CompareResponse,
    GatewaySummary,
    TextChunk,
)
from app.services.claim_extractor import extract_claims
from app.services.evidence_conflict_service import apply_evidence_conflict_review
from app.services.ollama_service import generate_with_ollama
from app.services.sufficiency_gateway import evaluate_evidence_sufficiency
from app.services.vector_store import retrieve_evidence_for_claims, retrieve_sentence_evidence_for_claims


def _format_evidence_snippets(chunks_with_meta: List[dict], max_items: int = 6) -> str:
    if not chunks_with_meta:
        return "NO SUPPORTING DOCUMENTS PROVIDED."
    lines = []
    for idx, item in enumerate(chunks_with_meta[:max_items], start=1):
        loc = f"{item['source_name']}"
        if item.get("page_number"):
            loc += f" p.{item['page_number']}"
        lines.append(f"[{idx}] ({item['document_type']} | {loc}): {item['text']}")
    return "\n".join(lines)


def _fallback_narrative(mode: str, gateway: GatewaySummary | None = None) -> str:
    if mode == "ordinary_llm":
        return "Ollama could not be reached. Please ensure Ollama is running (`ollama serve`)."
    if mode == "basic_rag":
        return "Ollama could not be reached for Basic RAG generation."
    if gateway:
        if gateway.decision == "CONTRADICTORY":
            return (
                f"Gateway Decision: CONTRADICTORY (score={gateway.sufficiency_score:.2f}). "
                f"Conflicts detected: {'; '.join(gateway.detected_conflicts[:3])}. "
                "Recommend manual review before any resolution."
            )
        if gateway.decision == "INSUFFICIENT":
            return (
                f"Gateway Decision: INSUFFICIENT (score={gateway.sufficiency_score:.2f}). "
                "ClaimGuard abstains from approving or rejecting this claim. "
                f"Please upload: {'; '.join(gateway.missing_evidence[:3])}."
            )
        return (
            f"Gateway Decision: {gateway.decision} (score={gateway.sufficiency_score:.2f}). "
            f"{gateway.rationale}"
        )
    return "Ollama could not be reached."


def run_ordinary_llm_approach(complaint_text: str) -> ApproachResult:
    """Approach 1: Ordinary LLM with NO document retrieval or verification."""
    t0 = time.perf_counter()
    system = (
        "You are a consumer complaint assistant. Assess the consumer complaint and suggest "
        "a possible resolution in 3-5 concise sentences."
    )
    prompt = f"Consumer complaint:\n{complaint_text}\n\nProvide an assessment and recommended resolution:"
    text, _, used_ollama, err = generate_with_ollama(prompt, system_prompt=system)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    return ApproachResult(
        approach="ordinary_llm",
        label="Approach 1: Ordinary LLM (No Retrieval)",
        assessment=text if used_ollama else _fallback_narrative("ordinary_llm"),
        verdict="UNVERIFIED_LLM_OPINION",
        used_retrieval=False,
        used_reliability_scoring=False,
        used_nli=False,
        used_sufficiency_gateway=False,
        citations=[],
        warnings=["No evidence documents retrieved; output may assume unverified facts."]
        + (["Ollama unavailable."] if err else []),
        latency_ms=latency_ms,
        model=OLLAMA_MODEL,
        used_ollama=used_ollama,
    )


def run_basic_rag_approach(
    complaint_text: str,
    retrieved_unique: List[dict],
) -> ApproachResult:
    """Approach 2: Basic RAG (FAISS retrieval -> LLM, NO reliability, NO NLI, NO gateway)."""
    t0 = time.perf_counter()
    evidence_block = _format_evidence_snippets(retrieved_unique)
    system = (
        "You are a consumer complaint assistant. Read the complaint and the retrieved document "
        "snippets, then give an assessment and recommended resolution in 3-5 concise sentences."
    )
    prompt = (
        f"Consumer complaint:\n{complaint_text}\n\n"
        f"Retrieved document snippets:\n{evidence_block}\n\n"
        "Provide an assessment and recommended resolution:"
    )
    text, _, used_ollama, err = generate_with_ollama(prompt, system_prompt=system)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    citations = [
        f"{item['source_name']}" + (f" p.{item['page_number']}" if item.get("page_number") else "")
        for item in retrieved_unique[:6]
    ]
    warnings = [
        "No source reliability weighting, NLI contradiction check, or sufficiency abstention gate applied."
    ]
    if not retrieved_unique:
        warnings.append("No document chunks provided; Basic RAG effectively degraded to raw LLM.")
    if err:
        warnings.append("Ollama unavailable.")

    return ApproachResult(
        approach="basic_rag",
        label="Approach 2: Basic RAG Pipeline",
        assessment=text if used_ollama else _fallback_narrative("basic_rag"),
        verdict="RAG_UNFILTERED",
        used_retrieval=True,
        used_reliability_scoring=False,
        used_nli=False,
        used_sufficiency_gateway=False,
        citations=list(dict.fromkeys(citations)),
        warnings=warnings,
        latency_ms=latency_ms,
        model=OLLAMA_MODEL,
        used_ollama=used_ollama,
    )


# Ollama may choose ONLY a gateway-compatible next step, never supply factual prose.
_SAFE_ACTIONS = {
    "SUFFICIENT": {
        "documented_request": "Request a fair resolution in writing using the corroborated facts; a human reviewer should confirm the documents and applicable terms.",
        "review_first": "Have a reviewer confirm the original records before making a documented resolution request.",
    },
    "PARTIAL": {
        "collect_evidence": "Provide the outstanding evidence and rerun verification before drawing a final conclusion.",
        "conditional_contact": "Contact the seller with the supported facts and ask for written clarification of the unresolved allegations.",
    },
    "INSUFFICIENT": {
        "collect_evidence": "ClaimGuard abstains. Upload the requested corroborating records before rerunning verification.",
    },
    "CONTRADICTORY": {
        "manual_review": "Do not automatically approve or reject this complaint. Reconcile the original records and escalate to manual review.",
    },
}


def _verified_citations(assessments: List[ClaimAssessment]) -> List[EvidenceCitation]:
    citations = []
    for assessment in assessments:
        evidence = assessment.evidence
        if assessment.verdict in {"SUPPORTED", "PARTIALLY_SUPPORTED", "CONTRADICTED"}:
            support = sorted((e for e in evidence if e.supporting_text),
                             key=lambda e: e.reliability_score * (0.4 * e.similarity_score + 0.35 * e.entailment_score + 0.25 * e.entity_match_score), reverse=True)
            conflict = sorted((e for e in evidence if e.contradicting_text),
                              key=lambda e: e.reliability_score * e.contradiction_score, reverse=True)
            for role, pool in (("support", support[:1]), ("conflict", conflict[:1])):
                if role == "conflict" and assessment.verdict != "CONTRADICTED":
                    continue
                for item in pool:
                    citations.append(EvidenceCitation(
                        citation_id=f"C{len(citations)+1}", claim_id=assessment.claim.claim_id,
                        role=role, source_name=item.source_name, document_id=item.document_id,
                        page_number=item.page_number, chunk_id=item.chunk_id, parent_chunk_id=item.parent_chunk_id,
                        matched_text=item.supporting_text if role == "support" else item.contradicting_text,
                    ))
    return citations


def _citation_label(citation: EvidenceCitation) -> str:
    location = f" p.{citation.page_number}" if citation.page_number is not None else ""
    identity = f" · {citation.document_id}" if citation.document_id else ""
    return f"[{citation.citation_id}] {citation.source_name}{location}{identity} ({citation.role})"


def run_claimguard_approach(
    complaint_text: str, assessments: List[ClaimAssessment], gateway: GatewaySummary, run_llm: bool = True,
) -> ApproachResult:
    """Deterministic facts/citations from the gateway. The optional model can select
    a safe action ID, not write or override facts, verdicts, policies or citations."""
    t0 = time.perf_counter()
    citation_details = _verified_citations(assessments)
    actions = _SAFE_ACTIONS.get(gateway.decision, _SAFE_ACTIONS["INSUFFICIENT"])
    chosen = next(iter(actions))
    used_ollama = False
    warnings = ["Evidence support is not external authentication of documents."]
    if run_llm:
        prompt = json.dumps({
            "gateway_decision": gateway.decision,
            "allowed_recommendations": actions,
            "instruction": "Choose exactly one listed recommendation_id. Return JSON with only that key.",
        })
        response, _, called, error = generate_with_ollama(
            prompt, system_prompt="Return only a JSON object with a recommendation_id from the supplied allowlist.", temperature=0.1
        )
        if called:
            try:
                choice = json.loads(response)
                if not isinstance(choice, dict) or set(choice) != {"recommendation_id"} or not isinstance(choice["recommendation_id"], str) or choice["recommendation_id"] not in actions:
                    raise ValueError("Invalid recommendation")
                chosen = choice["recommendation_id"]
                used_ollama = True
            except (ValueError, TypeError):
                warnings.append("Ollama response rejected; deterministic gateway recommendation used.")
        elif error:
            warnings.append("Ollama unavailable; deterministic gateway recommendation used.")
    else:
        warnings.append("Ollama skipped; deterministic gateway recommendation used.")

    lines = [f"Gateway decision: {gateway.decision} (score {gateway.sufficiency_score:.2f}). {gateway.rationale}"]
    lines.append(
        f"Factual claims: {gateway.supported_claims} supported, {gateway.partially_supported_claims} partially supported, "
        f"{gateway.unsupported_claims} unsupported, {gateway.contradicted_claims} contradicted."
    )
    if citation_details:
        for citation in citation_details[:4]:
            quote = citation.matched_text or ""
            lines.append(f"{citation.claim_id} · {citation.role}: evidence states “{quote}” [{citation.citation_id}].")
    if gateway.review_notes:
        lines.append("Document review: " + "; ".join(gateway.review_notes[:2]))
    if gateway.missing_evidence:
        lines.append("Outstanding evidence: " + "; ".join(gateway.missing_evidence[:3]) + ".")
    lines.append(actions[chosen])
    return ApproachResult(
        approach="claimguard",
        label="Approach 3: Complete ClaimGuard (with Evidence Sufficiency Gateway)",
        assessment="\n".join(lines), verdict=gateway.decision,
        used_retrieval=True, used_reliability_scoring=True, used_nli=True,
        used_sufficiency_gateway=True,
        citations=[_citation_label(c) for c in citation_details],
        citation_details=citation_details,
        warnings=warnings, latency_ms=int((time.perf_counter() - t0) * 1000),
        model=OLLAMA_MODEL, used_ollama=used_ollama,
    )


def compare_all_approaches(
    complaint_text: str,
    chunks: List[TextChunk],
    top_k: int = DEFAULT_TOP_K,
    run_llm: bool = True,
) -> CompareResponse:
    """Run all three approaches on the same complaint and evidence."""
    all_claims = extract_claims(complaint_text)

    # Only factual claims should undergo verification.
    claims = [
        claim for claim in all_claims
        if claim.claim_type not in {"refund_request", "context"}
    ]
    if len(claims) > 100:
        raise ValueError("Complaint contains too many factual clauses; split into separate cases.")
    claim_texts = [claim.text for claim in claims]

    if claim_texts:
        basic_evidence, _ = retrieve_evidence_for_claims(
            claims=claim_texts,
            chunks=chunks,
            top_k=top_k,
        )
        per_claim_evidence, total_indexed = retrieve_sentence_evidence_for_claims(
            claims=claim_texts, chunks=chunks, top_k=top_k,
        )
    else:
        basic_evidence = []
        per_claim_evidence = []
        total_indexed = 0

    # Deduplicate retrieved chunks for Approach 2 (Basic RAG)
    seen_ids = set()
    unique_retrieved: List[dict] = []
    for ev_list in basic_evidence:
        for ev in ev_list:
            identity = (ev.document_id, ev.source_name, ev.page_number, ev.chunk_id, ev.text)
            if identity not in seen_ids:
                seen_ids.add(identity)
                unique_retrieved.append(ev.model_dump())

    all_doc_types = [c.document_type for c in chunks]
    assessments, gateway = evaluate_evidence_sufficiency(
        claims=claims,
        per_claim_evidence=per_claim_evidence,
        all_doc_types=all_doc_types,
    )

    # Independent consistency review checks all attached evidence, even
    # when a relevant discrepancy did not appear in the top-k NLI results.
    review_sources = []
    if claims:
        gateway, review_sources = apply_evidence_conflict_review(
            complaint_text, chunks, gateway
        )

    if run_llm:
        approach_1 = run_ordinary_llm_approach(complaint_text)
        approach_2 = run_basic_rag_approach(complaint_text, unique_retrieved)
        approach_3 = run_claimguard_approach(complaint_text, assessments, gateway)
    else:
        approach_1 = ApproachResult(
            approach="ordinary_llm",
            label="Approach 1: Ordinary LLM (No Retrieval)",
            assessment="Skipped (run_llm=false).",
            verdict="SKIPPED",
            used_retrieval=False,
            used_reliability_scoring=False,
            used_nli=False,
            used_sufficiency_gateway=False,
            model=OLLAMA_MODEL,
            used_ollama=False,
        )
        approach_2 = ApproachResult(
            approach="basic_rag",
            label="Approach 2: Basic RAG Pipeline",
            assessment="Skipped (run_llm=false).",
            verdict="SKIPPED",
            used_retrieval=True,
            used_reliability_scoring=False,
            used_nli=False,
            used_sufficiency_gateway=False,
            citations=[f"{item['source_name']}" for item in unique_retrieved[:6]],
            model=OLLAMA_MODEL,
            used_ollama=False,
        )
        approach_3 = run_claimguard_approach(complaint_text, assessments, gateway, run_llm=False)

    if review_sources:
        # Independent review groups complete documents; do not falsely
        # attach an arbitrary sentence/page to a document-level discrepancy.
        for source in review_sources:
            item = next((c for c in chunks if (f"{c.source_name} [{c.document_id}]" if c.document_id else c.source_name) == source), None)
            citation = EvidenceCitation(
                citation_id=f"C{len(approach_3.citation_details)+1}", role="document_review",
                source_name=item.source_name if item else source,
                document_id=item.document_id if item else None,
            )
            approach_3.citation_details.append(citation)
            approach_3.citations.append(_citation_label(citation))
        approach_3.warnings.append(
            "Independent evidence consistency review: reported discrepancies require "
            "manual reconciliation; claim-level scores and counts are unchanged."
        )

    return CompareResponse(
        total_indexed_chunks=total_indexed,
        claim_count=len(claims),
        gateway=gateway,
        claim_assessments=assessments,
        approaches={
            "ordinary_llm": approach_1,
            "basic_rag": approach_2,
            "claimguard": approach_3,
        },
    )
