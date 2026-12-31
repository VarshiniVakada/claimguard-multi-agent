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

from decimal import Decimal
from datetime import datetime
from app.services.evidence_scope import same_explicit_order, incompatible_refs

_AMOUNT = re.compile(r"(INR|Rs\.?|₹|USD|\$)\s*(\d[\d,]*(?:\.\d{1,2})?)", re.I)
# Compare monetary values only when their role is explicitly indicated.
_ROLE = {
    "repair_estimate": r"\b(?:repair|service|replacement)\s+(?:estimate|cost|charge|fee|price)\b|\bestimated\s+repair\b",
    "subtotal": r"\b(?:sub\s*total|taxable value)\b",
    "tax": r"\b(?:gst|tax|vat)\b",
    "discount": r"\b(?:discount|coupon)\b",
    "refund": r"\b(?:refund(?:ed)?|reimburse(?:ment|d)?|compensation)\b",
    "purchase_price": r"\b(?:purchased|purchase price|bought|product cost|price|cost)\b",
    "invoice_total": r"\b(?:grand total|invoice total|total amount)\b",
    "paid": r"\b(?:amount paid|total paid|paid|payment amount)\b",
    "charged": r"\b(?:charged|debited|billed|billing amount)\b",
}


def _money_records(text: str) -> list[tuple[str, Decimal, str | None]]:
    records = []
    for match in _AMOUNT.finditer(text):
        # Limit role assignment to the preceding clause; do not let a different
        # amount on another line set the role. Nearest explicit role wins.
        before = text[:match.start()]
        before = re.split(r"[;\n]|(?<=[.!?])\s+", before)[-1][-180:]
        matches = [(m.end(), len(m.group()), role) for role, pattern in _ROLE.items()
                   for m in re.finditer(pattern, before, re.I)]
        role = max(matches)[2] if matches else None

        currency = "USD" if match.group(1).upper() in {"USD", "$"} else "INR"
        try:
            records.append((currency, Decimal(match.group(2).replace(",", "")), role))
        except Exception:
            continue
    return records


def _normalize_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _date_key(value: str) -> str:
    for fmt in ("%Y-%m-%d", "%d %B %Y", "%d %b %Y", "%d-%b-%Y", "%d-%B-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            pass
    return value.lower()


def compute_entity_match_and_conflict(
    claim_entities: ExtractedEntities, evidence_text: str, *, claim_text: str = "",
) -> Tuple[float, float, List[str]]:
    """Role/currency-aware comparison; incompatible or missing fields are NOT contradictions.
    A numeric conflict requires an unambiguous shared order and same money role.
    """
    from app.services.claim_extractor import extract_entities
    ev_entities = extract_entities(evidence_text)
    if claim_text and incompatible_refs(claim_text, evidence_text):
        return 0.0, 0.0, []
    matches = checks = 0
    risk = 0.0
    reasons = []
    ev_ids = {_normalize_token(x) for x in ev_entities.order_ids}
    for oid in claim_entities.order_ids:
        checks += 1
        matches += _normalize_token(oid) in ev_ids
    ev_dates = {_date_key(x) for x in ev_entities.dates}
    for date in claim_entities.dates:
        checks += 1
        matches += _date_key(date) in ev_dates

    # No original assertion text means role cannot be inferred reliably.
    # Keep the public legacy function signature, but do not invent a mismatch.
    claim_money = _money_records(claim_text)
    ev_money = _money_records(evidence_text)
    for currency, value, role in claim_money:
        checks += 1
        candidates = {amount for cur, amount, ev_role in ev_money
                      if role is not None and cur == currency and role == ev_role}
        if any(abs(value - amount) <= Decimal("1") for amount in candidates):
            matches += 1
        elif len(candidates) == 1 and same_explicit_order(claim_text, evidence_text):
            actual = next(iter(candidates))
            risk = max(risk, 0.85)
            reasons.append(f"Same-order {role.replace('_', ' ')} differs: {currency} {value} vs {currency} {actual}. Reconcile original records.")
    return (round(matches / checks, 4) if checks else 0.0, risk, reasons)

def money_can_support(claim: str, evidence: str) -> bool:
    """Do not credit a monetary assertion if the amount/currency/role is absent."""
    claims = _money_records(claim)
    if not claims:
        return True
    actual = _money_records(evidence)
    return all(any(cur == ecur and role is not None and (role == erole or (role == "purchase_price" and erole in {"invoice_total", "paid"})) and abs(val - eval_) <= Decimal("1")
                   for ecur, eval_, erole in actual) for cur, val, role in claims)


def dates_can_support(claim: str, evidence: str) -> bool:
    from app.services.claim_extractor import extract_entities
    requested = {_date_key(x) for x in extract_entities(claim).dates}
    observed = {_date_key(x) for x in extract_entities(evidence).dates}
    return requested <= observed


def money_conflict_in_scope(claim: str, evidence: str) -> bool:
    """A semantic contradiction cannot manufacture a cross-role/currency discrepancy."""
    claims, actual = _money_records(claim), _money_records(evidence)
    if not claims:
        return True
    if not actual:
        # A bare refusal can be explicit, but cannot contradict a specific paid amount.
        return False
    return any(cur == ecur and role is not None and role == erole
               for cur, _, role in claims for ecur, _, erole in actual)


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
