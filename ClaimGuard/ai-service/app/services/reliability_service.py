import re
from typing import Dict, List, Tuple

from app.models.schemas import ExtractedEntities, RetrievedEvidence

# Domain-informed reliability priors for consumer evidence types
DOCUMENT_RELIABILITY_PRIORS: Dict[str, float] = {
    "invoice": 0.95,
    "bank_statement": 0.92,
    "warranty": 0.90,
    "service_report": 0.88,
    "delivery_log": 0.85,
    "official_email": 0.72,
    "chat_log": 0.58,
    "other": 0.35,
}

AMOUNT_DIGITS_PATTERN = re.compile(
    r"(?:INR|Rs\.?|₹|\$|USD)\s?(\d{1,3}(?:[,\d]*)(?:\.\d{1,2})?)",
    re.IGNORECASE,
)


def _normalize_amount_numbers(text: str) -> List[float]:
    values: List[float] = []
    for raw in AMOUNT_DIGITS_PATTERN.findall(text):
        cleaned = raw.replace(",", "")
        try:
            values.append(float(cleaned))
        except ValueError:
            continue
    return values


def _normalize_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def compute_entity_match_and_conflict(
    claim_entities: ExtractedEntities,
    evidence_text: str,
) -> Tuple[float, float, List[str]]:
    """
    Compare structured entities (order IDs, amounts, dates) between claim and evidence.
    Returns (entity_match_score, numeric_conflict_risk, conflict_reasons).
    """
    ev_lower = evidence_text.lower()
    ev_norm = _normalize_token(evidence_text)
    matches = 0
    checks = 0
    conflict_risk = 0.0
    conflict_reasons: List[str] = []

    for oid in claim_entities.order_ids:
        checks += 1
        if _normalize_token(oid) in ev_norm:
            matches += 1

    for date_str in claim_entities.dates:
        checks += 1
        if date_str.lower() in ev_lower:
            matches += 1

    claim_amounts = []
    for amt in claim_entities.amounts:
        claim_amounts.extend(_normalize_amount_numbers(amt))
    ev_amounts = _normalize_amount_numbers(evidence_text)

    if claim_amounts:
        checks += 1
        matched_amt = False
        for c_val in claim_amounts:
            if any(abs(c_val - e_val) <= 1.0 for e_val in ev_amounts):
                matched_amt = True
                break
        if matched_amt:
            matches += 1
        elif ev_amounts:
            # Evidence mentions a different monetary amount than the claim
            conflict_risk = max(conflict_risk, 0.85)
            conflict_reasons.append(
                f"Amount mismatch: claim states {claim_entities.amounts[0]}, evidence states {ev_amounts[0]:.2f}."
            )

    match_score = round(matches / checks, 4) if checks > 0 else 0.0
    return match_score, conflict_risk, conflict_reasons

def detect_authenticity_status(text: str) -> str:
    """Identify explicit synthetic evidence markers."""

    lower = (text or "").lower()

    synthetic_markers = (
        "synthetic sample",
        "synthetic test fixture",
        "testing only",
        "not a real invoice",
        "not a real warranty",
        "not a real service report",
        "not real correspondence",
        "fabricated solely for software evaluation",
    )

    if any(marker in lower for marker in synthetic_markers):
        return "SYNTHETIC_TEST_DATA"

    return "UNVERIFIED"


def score_source_reliability(evidence: RetrievedEvidence) -> Tuple[float, str]:
    """
    Estimate reliability of an evidence passage based on document type prior,
    text specificity (length & factual markers), and structural cues.
    """
    doc_type = (evidence.document_type or "other").lower()
    base = DOCUMENT_RELIABILITY_PRIORS.get(doc_type, 0.35)

    text = evidence.text or ""
    word_count = len(text.split())
    lower = text.lower()

    # Specificity adjustment: very short notes are less reliable; factual markers boost confidence
    adjustment = 0.0
    if word_count < 8:
        adjustment -= 0.12
    elif word_count >= 25:
        adjustment += 0.03

    factual_markers = ("invoice", "order id", "warranty", "total paid", "receipt", "transaction", "date", "model", "serial")
    marker_hits = sum(1 for m in factual_markers if m in lower)
    if marker_hits >= 2:
        adjustment += 0.04
    elif marker_hits == 0 and doc_type == "other":
        adjustment -= 0.05

    score = round(max(0.1, min(1.0, base + adjustment)), 4)

    if score >= 0.85:
        tier = "high"
    elif score >= 0.60:
        tier = "medium"
    else:
        tier = "low"

    return score, tier
