import time
from typing import List

from app.config import DEFAULT_TOP_K, OLLAMA_MODEL
from app.models.schemas import (
    ApproachResult,
    ClaimAssessment,
    CompareResponse,
    GatewaySummary,
    TextChunk,
)
from app.services.claim_extractor import extract_claims
from app.services.evidence_conflict_service import apply_evidence_conflict_review
from app.services.ollama_service import generate_with_ollama
from app.services.sufficiency_gateway import evaluate_evidence_sufficiency
from app.services.vector_store import retrieve_evidence_for_claims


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
        + ([err] if err else []),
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
        warnings.append(err)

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


def run_claimguard_approach(
    complaint_text: str,
    assessments: List[ClaimAssessment],
    gateway: GatewaySummary,
) -> ApproachResult:
    """Approach 3: Complete ClaimGuard (reliability + NLI + Evidence Sufficiency Gateway -> grounded LLM)."""
    t0 = time.perf_counter()

    claim_lines = []
    citations = []
    for c in assessments:
        top_ev = c.evidence[0] if c.evidence else None
        ev_desc = (
            f"top evidence [{top_ev.document_type}, rel={top_ev.reliability_score:.2f}, "
            f"nli={top_ev.nli_label} ent={top_ev.entailment_score:.2f} con={top_ev.contradiction_score:.2f}] "
            f"{top_ev.source_name}" + (f" p.{top_ev.page_number}" if top_ev.page_number else "")
            if top_ev
            else "NO MATCHING EVIDENCE"
        )
        claim_lines.append(
            f"- [{c.claim.claim_id}] {c.verdict} (support={c.support_score:.2f}, "
            f"conflict_risk={c.contradiction_risk:.2f}): {c.claim.text} | {ev_desc}"
        )
        for ev in c.evidence[:2]:
            citations.append(
                f"{ev.source_name}" + (f" p.{ev.page_number}" if ev.page_number else "")
            )

    conflicts_block = (
        "\n".join(f"- {m}" for m in gateway.detected_conflicts)
        if gateway.detected_conflicts
        else "None detected."
    )
    missing_block = (
        "\n".join(f"- {m}" for m in gateway.missing_evidence)
        if gateway.missing_evidence
        else "None."
    )

    system = (
        "You are ClaimGuard, a strict evidence-grounded consumer claim verification assistant. "
        "You MUST obey the Evidence Sufficiency Gateway decision. "
        "If the decision is INSUFFICIENT, abstain from judging the claim as valid and clearly ask for the missing documents. "
        "If the decision is CONTRADICTORY, describe reported or detected conflicts and recommend manual review; do not infer fraud or claim that a record is authentic. "
        "If PARTIAL, give cautious guidance noting what is supported and what is missing. "
        "If SUFFICIENT, recommend a fair resolution grounded only in the cited verified facts. "
        "Keep the answer concise (4-6 sentences) and never invent missing dates, amounts, or policies."
    )
    prompt = (
        f"Consumer complaint:\n{complaint_text}\n\n"
        f"GATEWAY DECISION: {gateway.decision}\n"
        f"RECOMMENDED ACTION: {gateway.recommended_action}\n"
        f"Sufficiency Score: {gateway.sufficiency_score:.2f} | Avg Support: {gateway.avg_support_score:.2f} | "
        f"Avg Reliability: {gateway.avg_reliability_score:.2f} | Max Contradiction Risk: {gateway.max_contradiction_risk:.2f}\n\n"
        f"Claim-by-claim verification:\n" + "\n".join(claim_lines) + "\n\n"
        f"Detected Conflicts:\n{conflicts_block}\n\n"
        f"Missing Evidence Checklist:\n{missing_block}\n\n"
        "Write ClaimGuard's grounded assessment and recommended resolution:"
    )

    text, _, used_ollama, err = generate_with_ollama(prompt, system_prompt=system, temperature=0.1)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    warnings = [err] if err else []
    return ApproachResult(
        approach="claimguard",
        label="Approach 3: Complete ClaimGuard (with Evidence Sufficiency Gateway)",
        assessment=text if used_ollama else _fallback_narrative("claimguard", gateway),
        verdict=gateway.decision,
        used_retrieval=True,
        used_reliability_scoring=True,
        used_nli=True,
        used_sufficiency_gateway=True,
        citations=list(dict.fromkeys(citations)),
        warnings=warnings,
        latency_ms=latency_ms,
        model=OLLAMA_MODEL,
        used_ollama=used_ollama,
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
    claim_texts = [claim.text for claim in claims]

    if claim_texts:
        per_claim_evidence, total_indexed = retrieve_evidence_for_claims(
            claims=claim_texts,
            chunks=chunks,
            top_k=top_k,
        )
    else:
        per_claim_evidence = []
        total_indexed = 0

    # Deduplicate retrieved chunks for Approach 2 (Basic RAG)
    seen_ids = set()
    unique_retrieved: List[dict] = []
    for ev_list in per_claim_evidence:
        for ev in ev_list:
            if ev.chunk_id not in seen_ids:
                seen_ids.add(ev.chunk_id)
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
        approach_3 = ApproachResult(
            approach="claimguard",
            label="Approach 3: Complete ClaimGuard (with Evidence Sufficiency Gateway)",
            assessment=_fallback_narrative("claimguard", gateway),
            verdict=gateway.decision,
            used_retrieval=True,
            used_reliability_scoring=True,
            used_nli=True,
            used_sufficiency_gateway=True,
            citations=list(
                dict.fromkeys(ev.source_name for c in assessments for ev in c.evidence[:2])
            ),
            model=OLLAMA_MODEL,
            used_ollama=False,
        )

    if review_sources:
        approach_3.citations = list(dict.fromkeys(approach_3.citations + review_sources))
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
