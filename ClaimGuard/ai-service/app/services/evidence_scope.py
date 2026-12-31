"""Conservative event/transaction alignment for consumer evidence."""
import re
# Compare order references to order references, not invoice/ticket IDs.
_ORDER_PREFIX = re.compile(r"\b(?:CGORD[A-Z0-9]+|(?:ORDER|ORD)[-_#][A-Z0-9_-]+|ORD\d[A-Z0-9_-]*)\b", re.I)
_ORDER_LABEL = re.compile(r"\border\s+(?:id|number|reference|ref)\s*[:#]?\s*([A-Z0-9][A-Z0-9_-]*\d[A-Z0-9_-]*)\b", re.I)

EVENT_PATTERNS = {
    "warranty": r"\b(?:warranty|guarantee|coverage|expired|expiry)\b",
    "defect": r"\b(?:defect\w*|fault\w*|malfunction\w*|failed|failure|damage\w*|stopped working|does not power on|not working|works normally|working normally|operating normally|functional|no fault|green lines|vertical lines|dead pixel)\b",
    "report": r"\b(?:reported|reports|reporting|contact(?:ed)?|notified|complained|called|emailed|submitted photos|ticket|no report)\b",
    "rejection": r"\b(?:rejected|refused|declined|denied|approved|accepted|authorized|authorised|granted)\b",
    "purchase": r"\b(?:purchased|bought|order(?:ed)?|invoice|purchase|amount paid|total paid|paid)\b",
    "repair": r"\b(?:repair|replacement|service|inspection|technician)\b",
    "refund": r"\b(?:refund\w*|reimburse\w*|credit\w*)\b",
    "delivery": r"\b(?:deliver\w*|receiv\w*|shipment|courier)\b",
    "payment": r"\b(?:payment|paid|debit\w*|charg\w*|transaction)\b",
}


def events(text: str) -> set[str]:
    return {event for event, pattern in EVENT_PATTERNS.items() if re.search(pattern, text, re.I)}


def normalize_ref(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def refs(text: str) -> set[str]:
    return {normalize_ref(x) for x in _ORDER_PREFIX.findall(text) + _ORDER_LABEL.findall(text) if any(c.isdigit() for c in x)}


def incompatible_refs(claim: str, evidence: str) -> bool:
    left, right = refs(claim), refs(evidence)
    return bool(left and right and (not left & right or len(right) > 1))


def same_explicit_order(claim: str, evidence: str) -> bool:
    left, right = refs(claim), refs(evidence)
    return bool(len(left) == len(right) == 1 and left == right)


def topic_aligns(claim: str, evidence: str) -> bool:
    if incompatible_refs(claim, evidence):
        return False
    left, right = events(claim), events(evidence)
    # A report allegation concerns whether it was reported, not whether the
    # reported malfunction actually happened.
    if re.match(r"^(?:i|we|the consumer|the customer)\s+(?:reported|contacted|notified|called|emailed|complained)\b", claim, re.I):
        return "report" in right
    # A decision/refusal is not established by a repair/defect observation.
    if "rejection" in left and re.search(r"\b(?:seller|merchant|retailer|support|warranty)\b", claim, re.I):
        return "rejection" in right
    return not (left and right and not left & right)
