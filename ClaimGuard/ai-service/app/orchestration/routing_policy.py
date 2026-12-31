"""Deterministic Phase 9C routing, not a fifth agent or a new decision model.

The fixed resource budgets below limit additional work, not gateway scores.
Only attached evidence is searched; findings from the first pass are retained.
"""
from dataclasses import dataclass

from app.models.schemas import ClaimAssessment, ExtractedClaim, RetrievedEvidence
from app.orchestration.contracts import ClaimEvidence, EvidenceRetrievalOutput, EvidenceVerificationOutput
from app.services.sufficiency_gateway import claim_verdict

MAX_RETRIES = 1
MAX_TARGET_CLAIMS = 10
MAX_EXTRA_SPANS_PER_CLAIM = 8
MAX_PER_CLAIM = 20
SUPPORT_GAPS = {"UNSUPPORTED", "PARTIALLY_SUPPORTED"}


@dataclass(frozen=True)
class RetryPlan:
    targets: tuple[ExtractedClaim, ...] = ()
    top_k: int = 0
    stop_reason: str | None = None


def gap_count(verified: EvidenceVerificationOutput) -> int:
    return sum(a.verdict in SUPPORT_GAPS for a in verified.assessments)


def has_conflict(verified: EvidenceVerificationOutput) -> bool:
    # Review reasons are the existing independent hard-conflict findings.
    # Review notes alone are not hard contradictions.
    return bool(verified.review.reasons) or any(
        a.verdict == "CONTRADICTED" for a in verified.assessments
    )


def plan_retry(claims: list[ExtractedClaim], retrieved: EvidenceRetrievalOutput,
               verified: EvidenceVerificationOutput, has_chunks: bool, top_k: int) -> RetryPlan:
    ids = [claim.claim_id for claim in claims]
    if ids != [r.claim_id for r in retrieved.per_claim] or ids != [
        a.claim.claim_id for a in verified.assessments
    ]:
        raise RuntimeError("Verification rows do not match the original claims.")
    if not claims:
        return RetryPlan(stop_reason="no_factual_claims")
    if has_conflict(verified):
        return RetryPlan(stop_reason="conflict_detected")
    if verified.review.notes:
        return RetryPlan(stop_reason="record_review_required")
    if not gap_count(verified):
        return RetryPlan(stop_reason="all_claims_supported")
    if not has_chunks or not retrieved.total_indexed_chunks:
        return RetryPlan(stop_reason="no_evidence")
    widened = min(MAX_PER_CLAIM, top_k + MAX_EXTRA_SPANS_PER_CLAIM)
    targets = tuple(
        claim for claim, row, assessment in zip(claims, retrieved.per_claim, verified.assessments)
        if assessment.verdict in SUPPORT_GAPS
        and len(row.evidence) < min(retrieved.total_indexed_chunks, widened)
    )[:MAX_TARGET_CLAIMS]
    if not targets or widened <= top_k:
        return RetryPlan(stop_reason="search_exhausted")
    return RetryPlan(targets=targets, top_k=widened)


def span_identity(ev: RetrievedEvidence) -> tuple:
    # Keep distinct source identities; duplicate exact spans from the same
    # document/page must not trigger another NLI call.
    return (ev.document_id or (ev.source_name, ev.parent_chunk_id or ev.chunk_id),
            ev.page_number, " ".join(ev.text.split()))


def novel_rows(initial: EvidenceRetrievalOutput, retry: EvidenceRetrievalOutput,
               targets: tuple[ExtractedClaim, ...]) -> list[ClaimEvidence]:
    if retry.basic_unique or retry.total_indexed_chunks != initial.total_indexed_chunks:
        raise RuntimeError("Retry changed the original retrieval corpus or baseline.")
    if [r.claim_id for r in retry.per_claim] != [c.claim_id for c in targets]:
        raise RuntimeError("Retry rows do not match targeted claims.")
    prior = {r.claim_id: r for r in initial.per_claim}
    rows = []
    for row in retry.per_claim:
        first = prior[row.claim_id].evidence
        seen = {span_identity(e) for e in first}
        cap = min(MAX_EXTRA_SPANS_PER_CLAIM, MAX_PER_CLAIM - len(first))
        novel = []
        for ev in row.evidence:
            identity = span_identity(ev)
            if identity in seen or len(novel) >= cap:
                continue
            seen.add(identity)
            novel.append(ev)
        if novel:
            rows.append(ClaimEvidence(claim_id=row.claim_id, evidence=novel))
    return rows


def merge_retrieval(initial: EvidenceRetrievalOutput, rows: list[ClaimEvidence]) -> EvidenceRetrievalOutput:
    additions = {r.claim_id: r.evidence for r in rows}
    return EvidenceRetrievalOutput(
        per_claim=[ClaimEvidence(claim_id=r.claim_id,
                                 evidence=r.evidence + additions.get(r.claim_id, []))
                   for r in initial.per_claim],
        basic_unique=initial.basic_unique,
        total_indexed_chunks=initial.total_indexed_chunks,
    )


def merge_verification(initial: EvidenceVerificationOutput, extra: EvidenceVerificationOutput,
                       new_rows: list[ClaimEvidence]) -> EvidenceVerificationOutput:
    """Union exact assessments. Max-based aggregation is equivalent to Phase 9A
    evaluating the union of individually assessed evidence; never cherry-pick
    the most favorable verdict, discard initial conflicts or count evidence twice.
    """
    if extra.review.reasons or extra.review.notes or extra.review.sources:
        raise RuntimeError("Document-level review must run only on the first pass.")
    if [a.claim.claim_id for a in extra.assessments] != [r.claim_id for r in new_rows]:
        raise RuntimeError("Retry verification did not assess the targeted rows.")
    additions = {a.claim.claim_id: a for a in extra.assessments}
    merged: list[ClaimAssessment] = []
    for first in initial.assessments:
        second = additions.get(first.claim.claim_id)
        if second is None:
            merged.append(first)
            continue
        if first.claim != second.claim:
            raise RuntimeError("Retry changed a factual claim.")
        support = max(first.support_score, second.support_score)
        risk = max(first.contradiction_risk, second.contradiction_risk)
        merged.append(ClaimAssessment(
            claim=first.claim,
            verdict=claim_verdict(support, risk),
            support_score=support,
            contradiction_risk=risk,
            best_reliability=max(first.best_reliability, second.best_reliability),
            conflict_notes=list(dict.fromkeys(first.conflict_notes + second.conflict_notes)),
            evidence=sorted(first.evidence + second.evidence, key=lambda item: item.combined_score, reverse=True),
        ))
    return EvidenceVerificationOutput(
        assessments=merged,
        conflicts=list(dict.fromkeys(initial.conflicts + extra.conflicts)),
        review=initial.review,
    )
