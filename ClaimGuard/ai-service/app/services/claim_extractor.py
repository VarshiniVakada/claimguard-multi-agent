import re
from typing import List
from app.models.schemas import ExtractedClaim, ExtractedEntities
from app.utils.text_utils import clean_text, split_into_sentences

ORDER_ID_PATTERN = re.compile(
    r"\b(?:ORDER|INVOICE|TICKET|CASE|ORD|INV|TXN|REF)"
    r"(?:(?:[-_#])|\s+(?!(?:ORDER|INVOICE|TICKET|CASE|ORD|INV|TXN|REF)[-_#]))?"
    r"(?=[A-Z0-9_-]*\d)"
    r"[A-Z0-9]+(?:[-_][A-Z0-9]+)*\b",
    re.IGNORECASE,
)

LABELED_ORDER_PATTERN = re.compile(r"\border\s+(?:id|number|reference|ref)\s*[:#]?\s+([A-Z0-9][A-Z0-9_-]*\d[A-Z0-9_-]*)\b", re.I)

AMOUNT_PATTERN = re.compile(
    r"(?:INR|Rs\.?|\u20B9|\$|USD)\s*"
    r"\d[\d,]*(?:\.\d{1,2})?",
    re.IGNORECASE,
)

DATE_PATTERN = re.compile(
    r"\b(?:\d{1,2}[-\s]+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)[-\s]+\d{4}"
    r"|\d{4}-\d{2}-\d{2}"
    r"|\d{1,2}/\d{1,2}/\d{2,4})\b",
    re.IGNORECASE,
)

CLAIM_TYPE_KEYWORDS = {
    "warranty": ["warranty", "guarantee", "coverage", "manufacturer", "valid until"],
    "defect": ["defect", "defective", "broken", "damaged", "green lines", "dead pixel", "faulty", "malfunction", "stopped working", "stopped powering on", "does not power on", "did not match", "wrong product", "issue"],
    "rejection": ["rejected", "denied", "refused", "declined", "without sending", "no response", "ignored"],
    "refund_request": ["refund", "replacement", "reimburse", "money back", "compensation", "return"],
    "delivery": ["delivered", "delivery", "shipping", "courier", "missing item", "late"],
    "payment": ["paid", "charged", "debited", "upi", "card", "billing", "invoice", "receipt"],
    "purchase": ["purchased", "purchase", "bought", "ordered", "order id", "placed an order", "cost"],
}

DEFECT_TERMS = [
    "green lines", "vertical lines", "dead pixel", "screen damage",
    "physical damage", "liquid damage", "overheating", "battery",
    "power failure", "missing", "defective", "not delivered",
    "wrong item", "unauthorized charge", "stopped powering on",
    "does not power on", "did not match", "stopped working",
]

# ClaimGuard review v4: explicit present-tense requests are not factual claims.
REQUEST_PATTERN = re.compile(
    r"^(?:(?:i|we)\s+(?:(?:am|are)\s+(?:requesting|seeking|asking for)"
    r"|(?:request|want|seek|demand|would like|ask for))\b"
    r"|please\s+(?:provide|arrange|issue|refund|replace|repair|consider|review|investigate|help)\b)",
    re.IGNORECASE,
)

RESOLUTION_KEYWORDS = [
    "refund", "replacement", "repair", "reimburse", "money back",
    "compensation", "return", "review", "investigation", "investigate",
    "assistance", "resolution", "help",
]

# Procedural introductions are context, not factual allegations.
COMPLAINT_INTRO_PATTERN = re.compile(
    r"^(?:i|we)\s+(?:am|are)\s+(?:raising|submitting|filing|lodging)\s+"
    r"(?:a|my|our)\s+complaint\s+(?:about|regarding|for)\s+"
    r"(?:order|invoice|reference|ticket)\s+[a-z0-9_-]+\s*[.!?]?$",
    re.IGNORECASE,
)

# Preserve factual contact statements that precede a resolution request.
MIXED_REQUEST_PATTERN = re.compile(
    r"^(?P<subject>i|we)\s+(?P<fact>contacted|called|emailed|messaged|reported to)"
    r"(?P<rest>.+?)\s+and\s+(?P<request>want|request|seek|would like|ask for)\s+"
    r"(?P<resolution>.+?)\s*[.!?]?$",
    re.IGNORECASE,
)

ORDER_LABEL_PATTERN = re.compile(
    r"^(?:order|invoice|ticket|case|ref|txn)\s+"
    r"(?P<identifier>[a-z][a-z0-9_-]*\d[a-z0-9_-]*)$",
    re.IGNORECASE,
)

# Narrow, deterministic decomposition of explicit warranty-related
# concessive phrases. Do not split arbitrary occurrences of "and".
WARRANTY_CONCESSION_PATTERN = re.compile(
    r"^(?P<main>.+?)\s+despite\s+"
    r"(?P<warranty>(?:a|an|the)\s+(?:[\w-]+\s+){0,6}warranty)"
    r"\s*[.!?]?$",
    re.IGNORECASE,
)


def extract_entities(text: str) -> ExtractedEntities:
    """Extract structured consumer entities."""
    cleaned = clean_text(text)
    order_ids = []
    for raw_id in ORDER_ID_PATTERN.findall(cleaned):
        value = raw_id.strip()
        match = ORDER_LABEL_PATTERN.fullmatch(value)
        if match:
            value = match.group("identifier")
        if value not in order_ids:
            order_ids.append(value)
    for raw_id in LABELED_ORDER_PATTERN.findall(cleaned):
        if raw_id not in order_ids:
            order_ids.append(raw_id)
    amounts = list(dict.fromkeys(m.strip() for m in AMOUNT_PATTERN.findall(cleaned)))
    dates = list(dict.fromkeys(m.strip() for m in DATE_PATTERN.findall(cleaned)))
    lower = cleaned.lower()
    defect_terms = [term for term in DEFECT_TERMS if term in lower]

    return ExtractedEntities(
        order_ids=order_ids,
        amounts=amounts,
        dates=dates,
        defect_terms=defect_terms,
    )


def _classify_claim(sentence: str) -> str:
    lower = sentence.lower()

    if COMPLAINT_INTRO_PATTERN.fullmatch(sentence.strip()):
        return "context"

    if REQUEST_PATTERN.search(lower) and any(
        keyword in lower for keyword in RESOLUTION_KEYWORDS
    ):
        return "refund_request"

    if any(keyword in lower for keyword in CLAIM_TYPE_KEYWORDS["rejection"]):
        return "rejection"

    best_type = "general"
    best_hits = 0
    for claim_type, keywords in CLAIM_TYPE_KEYWORDS.items():
        if claim_type == "refund_request":
            continue
        hits = sum(1 for kw in keywords if kw in lower)
        if hits > best_hits:
            best_hits = hits
            best_type = claim_type
    return best_type



# Deliberately conservative coordinated-clause decomposition. Preserve attributed
# allegations ("seller said ...") and conditional clauses rather than inventing facts.
_COORDINATE = re.compile(r"\s*[,]?\s+\b(?:and|but|while|however)\b\s*[,]?\s+", re.I)
_PREDICATE = re.compile(
    r"^(?:(?:had|has|have|came with|was|were|is|are|stopped|failed|malfunctioned|"
    r"broke|became|developed|showed|appeared|did not|does not|has not|"
    r"contacted|called|emailed|messaged|reported|submitted|sent|requested|"
    r"refused|rejected|denied|paid|purchased|bought|delivered|received|was charged)\b)", re.I
)
# Subject can include a specific product/model or a named seller, but not a
# complete prior predicate. Exclude quotations and attribution to avoid changing scope.
_SUBJECT_PREDICATE = re.compile(
    r"^(?P<subject>[^.!?;,]+?)\s+(?P<predicate>"
    r"had\b|has\b|have\b|came with\b|was\b|were\b|is\b|are\b|stopped\b|failed\b|"
    r"malfunctioned\b|broke\b|became\b|developed\b|showed\b|appeared\b|did not\b|"
    r"does not\b|contacted\b|called\b|emailed\b|messaged\b|reported\b|submitted\b|"
    r"sent\b|requested\b|refused\b|rejected\b|denied\b|paid\b|purchased\b|bought\b|"
    r"delivered\b|received\b)(?=\s|[.!?]|$)", re.I
)
_ATTRIBUTED = re.compile(r"\b(?:said|stated|claimed|alleged|told|according to|if|unless|whether)\b", re.I)
_INITIAL_DATE = re.compile(r"^on\s+(?:" + DATE_PATTERN.pattern.replace(r"\b", "") + r")\s*,?\s+", re.I)


def _standalone_clause(text: str) -> bool:
    match = _SUBJECT_PREDICATE.match(text)
    return bool(match and len(match.group("subject").split()) <= 14)


def _subject_of(text: str) -> str | None:
    # A leading event date is owned by that event, not necessarily by a later clause.
    text = _INITIAL_DATE.sub("", text)
    match = _SUBJECT_PREDICATE.match(text)
    if not match or len(match.group("subject").split()) > 14:
        return None
    return match.group("subject").strip()


def _split_coordinate(sentence: str) -> list[str]:
    for boundary in _COORDINATE.finditer(sentence):
        left = sentence[:boundary.start()].strip().rstrip(".!?")
        right = sentence[boundary.end():].strip().rstrip(".!?")
        if not left or not right or _ATTRIBUTED.search(left):
            continue
        subject = _subject_of(left)
        if not subject:
            continue
        if _PREDICATE.match(right):
            right = f"{subject} {right}"
        elif not _standalone_clause(right):
            continue  # Lists, product names, date ranges, and noun phrases.
        elif re.match(r"^it\s+", right, re.I) and subject.lower() not in {"i", "we", "you", "they", "he", "she", "it"}:
            right = re.sub(r"^it\b", lambda _: subject, right, count=1, flags=re.I)
        # Keep scope of explicit negation/attribution. A shared subject is
        # copied, but dates/amounts in a prior predicate are never invented.
        if _ATTRIBUTED.search(right) and not re.search(r"\b(?:rejected|refused|denied)\b", right, re.I):
            continue
        return _split_coordinate(left + ".") + _split_coordinate(right + ".")
    return [sentence]

def _decompose_claim(sentence: str) -> List[str]:
    """Split clear compound statements without treating requests as facts."""
    # Semicolons are explicit clause boundaries. Keep the original when
    # a fragment is too short to verify independently.
    parts = [part.strip() for part in sentence.split(";")]
    if len(parts) > 1 and all(len(part.split()) >= 4 for part in parts):
        return [
            atomic
            for part in parts
            for atomic in _decompose_claim(
                part if part.endswith((".", "!", "?")) else part + "."
            )
        ]

    mixed = MIXED_REQUEST_PATTERN.fullmatch(sentence.strip())
    if mixed:
        subject = mixed.group("subject").capitalize()
        fact = mixed.group("fact") + mixed.group("rest")
        request = mixed.group("request") + " " + mixed.group("resolution")
        requested = f"{subject} {request.rstrip('.!?')}."
        if _classify_claim(requested) == "refund_request":
            return [f"{subject} {fact.rstrip('.!?')}.", requested]

    match = WARRANTY_CONCESSION_PATTERN.fullmatch(sentence.strip())
    if not match:
        return _split_coordinate(sentence)

    main = match.group("main").strip().rstrip(".!?")
    warranty = match.group("warranty").strip()

    # Only split if the main clause is a seller-rejection claim.
    if _classify_claim(main) != "rejection":
        return [sentence]

    # Preserve the original warranty qualifier (valid, expired, etc.).
    # Rejection subjects often identify the seller, not the product.
    # Preserve the exact warranty phrase without assigning it to that seller.
    return _split_coordinate(f"{main}.") + [f"The product had {warranty}."]


def extract_claims(complaint_text: str) -> List[ExtractedClaim]:
    """Break a complaint into factual claims and requested resolutions."""
    cleaned = clean_text(complaint_text)
    sentences = split_into_sentences(cleaned)
    claims: List[ExtractedClaim] = []

    for sentence in sentences:
        for atomic_sentence in _decompose_claim(sentence):
            if len(atomic_sentence.split()) < 2:
                continue

            claims.append(
                ExtractedClaim(
                    claim_id=f"claim_{len(claims) + 1}",
                    text=atomic_sentence,
                    claim_type=_classify_claim(atomic_sentence),
                    entities=extract_entities(atomic_sentence),
                    source_text=sentence,
                )
            )

    if not claims and cleaned:
        claims.append(
            ExtractedClaim(
                claim_id="claim_1",
                text=cleaned,
                claim_type=_classify_claim(cleaned),
                entities=extract_entities(cleaned),
                source_text=cleaned,
            )
        )

    return claims
