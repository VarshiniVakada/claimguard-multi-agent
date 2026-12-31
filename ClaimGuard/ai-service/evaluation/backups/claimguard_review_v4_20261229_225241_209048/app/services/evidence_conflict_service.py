"""Independent document consistency check for manual review.

This checks evidence content, not dataset labels or file names as signals.
It does not authenticate documents or decide which source is true.
"""
import re
from collections import defaultdict
from decimal import Decimal
from typing import Iterable

from app.models.schemas import GatewaySummary, TextChunk


# A transaction reference must contain digits. Do not treat "order record"
# or an isolated date as a transaction identifier.
_REF = re.compile(
    r"\b(?:CGORD[A-Z0-9]+(?:[-_][A-Z0-9]+)*"
    r"|(?:ORDER|ORD)(?:[-_#][A-Z0-9]+(?:[-_][A-Z0-9]+)*|\d[A-Z0-9]*| +\d{4,}))\b",
    re.I,
)
_LABEL_REF = re.compile(
    r"\border\s+(?:id|reference|number|ref)\s*[:#]\s*([A-Z0-9][A-Z0-9_-]{3,})\b",
    re.I,
)
_GAP = r"[^.!?;\n]{0,100}"
_ORDER_RECORD = r"\b(?:order|purchase|invoice)\s+(?:record|summary|document)\b"
_SERVICE_RECORD = r"\b(?:service|inspection|delivery)\s+(?:note|record|report)\b"
_PRODUCT_DIFFERENCE = (
    _SERVICE_RECORD + _GAP
    + r"\b(?:identifies|lists|records|describes)\s+(?:a\s+)?"
    + r"(?:different|mismatched)\s+(?:product\s+)?(?:model|item|product|serial(?:\s+number)?)\b"
)
_REFUND_DONE = (
    r"\b(?:seller|merchant|retailer)\s+(?:message|record|email|statement|response)\b"
    + _GAP + r"\b(?:says|states|reports|confirms|shows)\s+(?:the\s+)?refund\s+"
    + r"(?:(?:was|is|has\s+been)\s+)?(?:completed|processed|issued)\b"
)
_REFUND_ABSENT = (
    r"\b(?:payment|bank|transaction)\s+(?:record|statement|ledger)\b"
    + _GAP + r"\b(?:shows|states|records|reports)\s+"
    + r"(?:no\s+(?:corresponding\s+)?(?:credit|refund)|(?:the\s+)?refund\s+(?:was\s+)?not\s+(?:credited|received))\b"
)
_DELIVERED = (
    r"\b(?:seller|merchant|courier|delivery)\s+(?:record|message|log|status)\b"
    + _GAP + r"\b(?:marks|lists|reports|shows|states)\s+(?:the\s+)?"
    + r"(?:(?:order|parcel|item)\s+)?(?:as\s+)?delivered\b"
)
_NOT_RECEIVED = (
    r"\b(?:consumer(?:'s)?\s+(?:signed\s+)?receiving\s+note|courier\s+record|delivery\s+record)\b"
    + _GAP + r"\b(?:says|states|shows|reports|marks)\s+(?:the\s+)?"
    + r"(?:(?:order|parcel|item)\s+(?:as\s+)?)?(?:not\s+received|not\s+delivered|undelivered)\b"
)
_MONEY = r"(INR|Rs\.?|₹|USD|\$)\s*([0-9][0-9,]*(?:\.\d{1,2})?)\b"
_PAID_AMOUNT = re.compile(
    r"\b(?:amount\s+paid|total\s+paid|payment\s+amount)\s*[:=]\s*" + _MONEY,
    re.I,
)


def _normalize_ref(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def _order_refs(text: str) -> set[str]:
    raw = [m.group(0) for m in _REF.finditer(text)]
    raw.extend(m.group(1) for m in _LABEL_REF.finditer(text))
    refs = set()
    for value in raw:
        # Prefix-based matches may have a space before the identifier.
        # Label-based matches may be numeric; exclude ISO dates.
        if not any(c.isdigit() for c in value) or re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            continue
        normalized = _normalize_ref(value)
        if len(normalized) >= 4:
            refs.add(normalized)
    return refs


def _sources_matching(records: dict[str, str], pattern: str) -> list[str]:
    return [source for source, text in records.items() if re.search(pattern, text, re.I)]


def _currency(value: str) -> str:
    return "USD" if value.upper() in {"USD", "$"} else "INR"


def _paid_amounts(text: str) -> set[tuple[str, Decimal]]:
    return {
        (_currency(m.group(1)), Decimal(m.group(2).replace(",", "")))
        for m in _PAID_AMOUNT.finditer(text)
    }


def _linked_records(complaint_text: str, chunks: Iterable[TextChunk]) -> dict[str, dict[str, str]]:
    # Chunks from a document can carry an order reference on only one page.
    # Never combine documents that name multiple distinct orders.
    by_source: dict[str, list[str]] = defaultdict(list)
    for chunk in chunks:
        if chunk.text and chunk.source_name:
            by_source[chunk.source_name].append(chunk.text.strip())

    by_order: dict[str, dict[str, str]] = defaultdict(dict)
    all_refs: set[str] = set()
    for source, parts in by_source.items():
        body = "\n".join(dict.fromkeys(parts))
        refs = _order_refs(body)
        all_refs.update(refs)
        if len(refs) == 1:
            by_order[next(iter(refs))][source] = body

    complaint_refs = _order_refs(complaint_text)
    if complaint_refs:
        return {ref: records for ref, records in by_order.items() if ref in complaint_refs}
    # If the complaint itself omits an order ID, review only when all
    # identifiable order references agree. This is provisional linkage.
    if len(all_refs) == 1 and len(by_order) == 1:
        return dict(by_order)
    return {}


def find_evidence_conflicts(
    complaint_text: str, chunks: Iterable[TextChunk]
) -> tuple[list[str], list[str]]:
    """Return review reasons and sources; never infer fraud or truth."""
    reasons: list[str] = []
    sources: list[str] = []
    for ref, records in _linked_records(complaint_text, chunks).items():
        def add(message: str, involved: list[str]) -> None:
            names = list(dict.fromkeys(involved))
            reasons.append(
                f"[Evidence review] Order {ref}: {message} Sources: {', '.join(names)}."
            )
            sources.extend(names)

        # Explicit reports of records disagreeing on the product identity.
        # A generic complaint that the product was wrong is not sufficient.
        order_records = _sources_matching(records, _ORDER_RECORD)
        different_model = _sources_matching(records, _PRODUCT_DIFFERENCE)
        if order_records and different_model:
            add(
                "A service or inspection record reportedly identifies a different product "
                "model/item from the order record. Confirm model or serial identifiers.",
                order_records + different_model,
            )

        refund_done = _sources_matching(records, _REFUND_DONE)
        refund_absent = _sources_matching(records, _REFUND_ABSENT)
        if refund_done and refund_absent:
            add(
                "A seller record reports a completed refund, but a payment record reports "
                "no corresponding credit. Reconcile transaction references and statement dates; "
                "a processing delay may account for the difference.",
                refund_done + refund_absent,
            )

        delivered = _sources_matching(records, _DELIVERED)
        not_received = _sources_matching(records, _NOT_RECEIVED)
        if delivered and not_received:
            add(
                "A record reports delivery while a receiving or delivery record reports "
                "non-receipt. Check the delivery event and proof of receipt.",
                delivered + not_received,
            )

        # Compare only explicitly labelled paid amounts of the same currency
        # from distinct documents. Do not compare taxes, prices or refund amounts.
        amount_docs = [(source, _paid_amounts(body)) for source, body in records.items()]
        for i, (source_a, amounts_a) in enumerate(amount_docs):
            for source_b, amounts_b in amount_docs[i + 1:]:
                if len(amounts_a) != 1 or len(amounts_b) != 1:
                    continue
                currency_a, value_a = next(iter(amounts_a))
                currency_b, value_b = next(iter(amounts_b))
                if currency_a == currency_b and abs(value_a - value_b) > Decimal("1"):
                    add(
                        f"Two records label different paid amounts ({currency_a} {value_a} "
                        f"and {currency_b} {value_b}). Check for instalments, fees or adjustments.",
                        [source_a, source_b],
                    )

    return list(dict.fromkeys(reasons)), list(dict.fromkeys(sources))


def apply_evidence_conflict_review(
    complaint_text: str, chunks: Iterable[TextChunk], gateway: GatewaySummary
) -> tuple[GatewaySummary, list[str]]:
    """Add a separate review rule, preserving the claim/NLI scores and counts."""
    reasons, sources = find_evidence_conflicts(complaint_text, chunks)
    if not reasons:
        return gateway, []

    clarification = (
        "Obtain the original linked records and reconcile the reported discrepancies "
        "before deciding which evidence is correct."
    )
    rationale = (
        gateway.rationale + " Independent document consistency review found a reported "
        "or observed discrepancy for the linked order. Manual review is required; "
        "the numerical claim-level NLI and sufficiency scores are unchanged. "
        "This does not establish fraud or prove that either record is true."
    )
    updated = gateway.model_copy(update={
        "decision": "CONTRADICTORY",
        "recommended_action": "ESCALATE_MANUAL_REVIEW",
        "rationale": rationale,
        "detected_conflicts": list(dict.fromkeys(gateway.detected_conflicts + reasons)),
        "missing_evidence": list(dict.fromkeys(gateway.missing_evidence + [clarification])),
    })
    return updated, sources
