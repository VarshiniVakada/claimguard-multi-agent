import math
import re
from typing import Dict, List, Set, Tuple

from app.config import (
    GATEWAY_CONTRADICTION_THRESHOLD,
    GATEWAY_HIGH_THRESHOLD,
    GATEWAY_LOW_THRESHOLD,
)
from app.models.schemas import (
    AssessedEvidence,
    ClaimAssessment,
    ExtractedClaim,
    GatewaySummary,
    RetrievedEvidence,
)
from app.services.evidence_conflict_service import contradiction_in_scope
from app.services.nli_service import predict_nli_batch
"""from app.services.reliability_service import (
    compute_entity_match_and_conflict,
    score_source_reliability,
)"""
from app.services.reliability_service import (
    compute_entity_match_and_conflict,
    score_source_reliability,
    detect_authenticity_status,
)
from app.utils.text_utils import split_into_sentences

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "was", "were", "are", "is",
    "have", "has", "had", "not", "but", "they", "their", "them", "been", "into", "over",
    "about", "under", "after", "before", "across", "only", "will", "would", "can", "may",
    "all", "any", "its", "our", "you", "your", "came", "come", "also", "per",
}

NEGATION_OR_CONFLICT_CUES = {
    "no", "not", "never", "excluded", "void", "refused", "denied", "rejected",
    "final", "as-is", "without", "expired", "invalid", "lapsed", "none",
}


def _clamp(val: float, low: float = 0.0, high: float = 1.0) -> float:
    return round(max(low, min(high, val)), 4)


def _content_tokens(text: str) -> Set[str]:
    words = re.findall(r"[a-z0-9]{2,}", text.lower())
    return {w for w in words if w not in STOPWORDS}


def _lexical_overlap(a: str, b: str) -> float:
    ta = _content_tokens(a)
    tb = _content_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def _has_negation_cue(text: str) -> bool:
    tokens = set(re.findall(r"[a-z-]+", text.lower()))
    return bool(tokens & NEGATION_OR_CONFLICT_CUES)


def _build_missing_evidence_checklist(
    claims: List[ClaimAssessment],
    present_doc_types: Set[str],
    gate_decision: str,
) -> List[str]:
    missing: List[str] = []

    if "invoice" not in present_doc_types and "bank_statement" not in present_doc_types:
        missing.append("Official tax invoice, purchase receipt, or UPI/bank payment proof")

    has_warranty_claim = any(c.claim.claim_type == "warranty" for c in claims)
    if has_warranty_claim and "warranty" not in present_doc_types:
        missing.append("Manufacturer warranty card or warranty terms document")

    has_defect_or_rejection = any(
        c.claim.claim_type in ("defect", "rejection") for c in claims
    )
    if has_defect_or_rejection and "service_report" not in present_doc_types:
        missing.append("Authorized service center inspection report or timestamped defect photos")

    has_delivery_claim = any(c.claim.claim_type == "delivery" for c in claims)
    if has_delivery_claim and "delivery_log" not in present_doc_types:
        missing.append("Courier tracking history or delivery confirmation log")
    has_rejection_claim = any(
        c.claim.claim_type == "rejection"
        for c in claims
    )
    has_correspondence = bool(
        {"official_email", "chat_log"} & present_doc_types
    )
    if has_rejection_claim and not has_correspondence:
        missing.append(
            "Written email/ticket correspondence showing "
            "seller response or rejection reason"
        )

    if gate_decision == "CONTRADICTORY":
        missing.append("Clarification or original unedited receipt to resolve conflicting figures/terms")

    if not missing and gate_decision != "SUFFICIENT":
        missing.append("Additional independent supporting documents corroborating the disputed claim")

    return missing


def _aggregate_chunk_nli(
    claim_text: str,
    sentences: List[str],
    sentence_nli: List[Dict[str, float | str]],
) -> Dict[str, float | str]:
    """
    Aggregate sentence-level NLI scores against a claim so unrelated policy lines
    inside a long chunk don't cause false contradictions.
    """
    if not sentences or not sentence_nli:
        return {"label": "neutral", "entailment": 0.0, "contradiction": 0.0, "neutral": 1.0}

    best_ent = 0.0
    best_con = 0.0
    best_neu = 0.0

    for sent, nli in zip(sentences, sentence_nli):
        overlap = _lexical_overlap(claim_text, sent)
        ent = float(nli["entailment"])
        con = float(nli["contradiction"])
        neu = float(nli["neutral"])

        if overlap >= 0.20:
            best_ent = max(best_ent, ent)

        # Only treat a sentence as a true contradiction if it discusses the same topic
        # AND either expresses an explicit negation/exclusion cue or very strong NLI contradiction
        # ClaimGuard review v4: an NLI contradiction must address the same event.
        if (
            overlap >= 0.25
            and (_has_negation_cue(sent) or con >= 0.90)
            and contradiction_in_scope(claim_text, sent)
        ):
            best_con = max(best_con, con)

        best_neu = max(best_neu, neu)

    # Clear entailment on one sentence overrides weaker unrelated contradiction noise
    if best_ent >= 0.65 and best_con < 0.70:
        best_con = min(best_con, 0.25)

    # Normalize label choice cleanly
    if best_con >= GATEWAY_CONTRADICTION_THRESHOLD and best_con >= best_ent:
        label = "contradiction"
    elif best_ent >= 0.45 and best_ent > best_con:
        label = "entailment"
    else:
        label = "neutral"

    return {
        "label": label,
        "entailment": round(best_ent, 4),
        "contradiction": round(best_con, 4),
        "neutral": round(best_neu if (best_ent < 0.45 and best_con < 0.45) else max(0.0, 1.0 - max(best_ent, best_con)), 4),
    }


def evaluate_evidence_sufficiency(
    claims: List[ExtractedClaim],
    per_claim_evidence: List[List[RetrievedEvidence]],
    all_doc_types: List[str],
) -> Tuple[List[ClaimAssessment], GatewaySummary]:
    """
    Core ClaimGuard research contribution:
    Ranks evidence with reliability weights, runs sentence-level NLI contradiction detection
    plus deterministic numeric/entity checks, and routes the case through the Evidence Sufficiency Gateway.
    """
    present_doc_types = {dt.lower() for dt in all_doc_types if dt}

    # Build sentence-level (premise, hypothesis) pairs for ONE fast batched NLI inference
    nli_pairs: List[Tuple[str, str]] = []
    pair_meta: List[Tuple[int, int, List[str]]] = []  # (start, end, sentences)
    chunk_slices: List[List[Tuple[int, int, List[str]]]] = []

    for claim, ev_list in zip(claims, per_claim_evidence):
        ev_slices = []
        for ev in ev_list:
            # Keep line-item chunks intact if sentence splitting yields >6 sentences; cap to top relevant ones
            sents = split_into_sentences(ev.text)
            if not sents:
                sents = [ev.text]
            if len(sents) > 6:
                sents = sorted(sents, key=lambda s: _lexical_overlap(claim.text, s), reverse=True)[:6]

            start = len(nli_pairs)
            for sent in sents:
                nli_pairs.append((sent, claim.text))
            end = len(nli_pairs)
            ev_slices.append((start, end, sents))
        chunk_slices.append(ev_slices)

    nli_outputs = predict_nli_batch(nli_pairs) if nli_pairs else []

    claim_assessments: List[ClaimAssessment] = []
    all_conflicts: List[str] = []

    for claim, ev_list, ev_slices in zip(claims, per_claim_evidence, chunk_slices):
        assessed_items: List[AssessedEvidence] = []
        claim_conflicts: List[str] = []

        for ev, (start, end, sents) in zip(ev_list, ev_slices):
            nli = _aggregate_chunk_nli(claim.text, sents, nli_outputs[start:end])
            reliability, tier = score_source_reliability(ev)
            entity_match, numeric_conflict, conflict_reasons = compute_entity_match_and_conflict(
                claim.entities, ev.text
            )

            p_ent = float(nli["entailment"])
            p_con = float(nli["contradiction"])
            p_neu = float(nli["neutral"])

            effective_con = max(p_con, numeric_conflict)
            if p_con >= GATEWAY_CONTRADICTION_THRESHOLD:
                msg = (
                    f"NLI contradiction (p={p_con:.2f}) in {ev.source_name}"
                    + (f" p.{ev.page_number}" if ev.page_number else "")
                )
                claim_conflicts.append(msg)
                all_conflicts.append(f"[{claim.claim_id}] {msg}")
            for reason in conflict_reasons:
                full_reason = f"{reason} ({ev.source_name})"
                claim_conflicts.append(full_reason)
                all_conflicts.append(f"[{claim.claim_id}] {full_reason}")

            combined_score = _clamp(
                0.35 * ev.similarity_score + 0.35 * reliability + 0.30 * p_ent - 0.35 * effective_con
            )

            assessed_items.append(
                AssessedEvidence(
                    chunk_id=ev.chunk_id,
                    text=ev.text,
                    source_name=ev.source_name,
                    document_type=ev.document_type,
                    page_number=ev.page_number,
                    similarity_score=ev.similarity_score,
                  reliability_score=reliability,
reliability_tier=tier,
authenticity_status=detect_authenticity_status(ev.text),
entity_match_score=entity_match,
                    

                    nli_label=str(nli["label"]),
                    entailment_score=p_ent,
                    contradiction_score=round(effective_con, 4),
                    neutral_score=p_neu,
                    combined_score=combined_score,
                    conflict_notes=conflict_reasons,
                )
            )

        assessed_items.sort(key=lambda item: item.combined_score, reverse=True)

        if assessed_items:
            top_support = max(
                item.reliability_score
                * (
                    0.40 * item.similarity_score
                    + 0.35 * item.entailment_score
                    + 0.25 * item.entity_match_score
                )
                for item in assessed_items
            )
            support_score = _clamp(top_support)
            contradiction_risk = _clamp(
                max(item.reliability_score * item.contradiction_score for item in assessed_items)
            )
            best_reliability = _clamp(max(item.reliability_score for item in assessed_items))
        else:
            support_score = 0.0
            contradiction_risk = 0.0
            best_reliability = 0.0

        if contradiction_risk >= GATEWAY_CONTRADICTION_THRESHOLD:
            verdict = "CONTRADICTED"
        elif support_score >= 0.45:
            verdict = "SUPPORTED"
        elif support_score >= 0.25:
            verdict = "PARTIALLY_SUPPORTED"
        else:
            verdict = "UNSUPPORTED"

        claim_assessments.append(
            ClaimAssessment(
                claim=claim,
                verdict=verdict,
                support_score=support_score,
                contradiction_risk=contradiction_risk,
                best_reliability=best_reliability,
                conflict_notes=list(dict.fromkeys(claim_conflicts)),
                evidence=assessed_items,
            )
        )

    total = len(claim_assessments)
    supported_count = sum(1 for c in claim_assessments if c.verdict == "SUPPORTED")
    partial_count = sum(1 for c in claim_assessments if c.verdict == "PARTIALLY_SUPPORTED")
    contradicted_count = sum(1 for c in claim_assessments if c.verdict == "CONTRADICTED")
    unsupported_count = sum(1 for c in claim_assessments if c.verdict == "UNSUPPORTED")

    avg_support = _clamp(sum(c.support_score for c in claim_assessments) / total) if total else 0.0
    avg_reliability = (
        _clamp(sum(c.best_reliability for c in claim_assessments) / total) if total else 0.0
    )
    max_contradiction = (
        _clamp(max(c.contradiction_risk for c in claim_assessments)) if total else 0.0
    )

    claims_with_evidence = sum(1 for c in claim_assessments if c.evidence)
    evidence_presence = claims_with_evidence / total if total else 0.0
    doc_diversity = min(1.0, len(present_doc_types) / 2.0) if present_doc_types else 0.0
    coverage_score = _clamp(0.6 * evidence_presence + 0.4 * doc_diversity)

    sufficiency_score = _clamp(
        0.45 * avg_support
        + 0.30 * avg_reliability
        + 0.25 * coverage_score
        - 0.60 * max_contradiction
    )

    has_any_evidence = any(c.evidence for c in claim_assessments)
    if contradicted_count > 0 or max_contradiction >= GATEWAY_CONTRADICTION_THRESHOLD:
        decision = "CONTRADICTORY"
        action = "ESCALATE_MANUAL_REVIEW"
        rationale = (
            "Reliable evidence contradicts one or more key claims. Auto-resolution is blocked "
            "and manual reviewer verification is required."
        )
    elif not has_any_evidence or sufficiency_score < GATEWAY_LOW_THRESHOLD or avg_support < 0.25:
        decision = "INSUFFICIENT"
        action = "ABSTAIN_REQUEST_EVIDENCE"
        rationale = (
            "Available evidence is too weak or missing to verify the complaint safely. "
            "The gateway abstains from a verdict and requests missing proof."
        )
    elif (
        sufficiency_score >= GATEWAY_HIGH_THRESHOLD
        and unsupported_count <= max(0, math.floor(total * 0.25))
    ):
        decision = "SUFFICIENT"
        action = "PROCEED_WITH_CLAIM"
        rationale = (
            "High-reliability, non-contradictory evidence corroborates the core claims. "
            "ClaimGuard allows a grounded resolution recommendation with citations."
        )
    else:
        decision = "PARTIAL"
        action = "CONDITIONAL_RESOLUTION"
        rationale = (
            "Some claims are corroborated, but supporting evidence is incomplete. "
            "Provide cautious guidance and request the remaining documents."
        )

    missing_checklist = _build_missing_evidence_checklist(
        claim_assessments, present_doc_types, decision
    )

    summary = GatewaySummary(
        decision=decision,
        sufficiency_score=sufficiency_score,
        avg_support_score=avg_support,
        avg_reliability_score=avg_reliability,
        coverage_score=coverage_score,
        max_contradiction_risk=max_contradiction,
        total_claims=total,
        supported_claims=supported_count,
        partially_supported_claims=partial_count,
        contradicted_claims=contradicted_count,
        unsupported_claims=unsupported_count,
        recommended_action=action,
        rationale=rationale,
        detected_conflicts=list(dict.fromkeys(all_conflicts)),
        missing_evidence=missing_checklist,
        thresholds={
            "high_sufficiency": GATEWAY_HIGH_THRESHOLD,
            "low_sufficiency": GATEWAY_LOW_THRESHOLD,
            "contradiction_risk": GATEWAY_CONTRADICTION_THRESHOLD,
        },
    )

    return claim_assessments, summary
