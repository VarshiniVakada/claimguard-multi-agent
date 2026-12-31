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


# ClaimGuard review v4: explicit document-to-document discrepancies.
# Only review records already linked to the same transaction.
_INVOICE_STATED_AMOUNT = re.compile(
    r"\binvoice(?:\s+(?:summary|record|document))?\s+"
    r"(?:states|lists|shows|records)\s+(?:an?\s+)?(?:amount\s+of\s+)?" + _MONEY, re.I
)
_LEDGER_STATED_AMOUNT = re.compile(
    r"\b(?:payment|bank|transaction)\s+(?:ledger(?:\s+extract)?|record|statement)\s+"
    r"(?:states|lists|shows|records)\s+(?:an?\s+)?(?:amount\s+of\s+)?" + _MONEY, re.I
)
_REPORTED_RECORD_DATE = re.compile(
    r"\b(?:record|document)\s+([A-Z]|\d{1,3})\s+(?:states|lists|shows|records)\s+"
    r"(\d{4}-\d{2}-\d{2})\b", re.I
)
_SAME_EVENT_DATE_CONTEXT = re.compile(
    r"\b(?:correct\s+event\s+date|same\s+(?:event|delivery|purchase|transaction)\s+date|"
    r"date\s+of\s+the\s+same\s+(?:event|delivery|purchase|transaction))\b", re.I
)

# NLI must compare the same proposition, not merely overlapping product words.
# A statement that the consumer *reported* an issue is about the reporting event.
_REPORT_CLAIM = re.compile(
    r"^(?:i|we|the\s+consumer|the\s+customer)\s+"
    r"(?:reported|notified|informed|told|complained)\b", re.I
)
_REPORT_PREMISE = re.compile(
    r"\b(?:reported|reports|reporting|complained|complaints?|notified|notification|"
    r"informed|told|contacted|tickets?|(?:no|received|recorded|logged)\s+report|"
    r"report\s+(?:was|has been|is)\s+(?:received|recorded|logged|filed))\b", re.I
)


def contradiction_in_scope(claim_text: str, premise: str) -> bool:
    """A bare invoice item field cannot deny that somebody reported an issue.

    Genuine report-related denials remain eligible for NLI verification.
    Direct factual allegations keep the existing NLI and numeric checks.
    """
    from app.services.evidence_scope import topic_aligns
    if _REPORT_CLAIM.match(claim_text.strip()) and not _REPORT_PREMISE.search(premise):
        return False
    return topic_aligns(claim_text, premise)


def _stated_amounts(pattern: re.Pattern, text: str) -> set[tuple[str, Decimal]]:
    return {
        (_currency(m.group(1)), Decimal(m.group(2).replace(",", "")))
        for m in pattern.finditer(text)
    }


def _valid_iso_date(value: str) -> bool:
    from datetime import date
    try:
        date.fromisoformat(value)
        return True
    except ValueError:
        return False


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
            label = f"{chunk.source_name} [{chunk.document_id}]" if chunk.document_id else chunk.source_name
            by_source[label].append(chunk.text.strip())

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


def find_review_findings(
    complaint_text: str, chunks: Iterable[TextChunk]
) -> tuple[list[str], list[str], list[str]]:
    """Return review reasons and sources; never infer fraud or truth."""
    reasons: list[str] = []
    sources: list[str] = []
    notes: list[str] = []
    for ref, records in _linked_records(complaint_text, chunks).items():
        def add(message: str, involved: list[str], *, review_only: bool = False) -> None:
            names = list(dict.fromkeys(involved))
            (notes if review_only else reasons).append(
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
                refund_done + refund_absent, review_only=True,
            )

        delivered = _sources_matching(records, _DELIVERED)
        not_received = _sources_matching(records, _NOT_RECEIVED)
        if delivered and not_received:
            add(
                "A record reports delivery while a receiving or delivery record reports "
                "non-receipt. Check the delivery event and proof of receipt.",
                delivered + not_received, review_only=True,
            )


        # Reported invoice total vs. payment ledger amount. This may indicate
        # adjustments or fees, so require reconciliation rather than infer fraud.
        # Keep each comparison in its own source; never pair unrelated amounts.
        for source, body in records.items():
            invoice_values = _stated_amounts(_INVOICE_STATED_AMOUNT, body)
            ledger_values = _stated_amounts(_LEDGER_STATED_AMOUNT, body)
            if len(invoice_values) == 1 and len(ledger_values) == 1:
                curr_a, value_a = next(iter(invoice_values))
                curr_b, value_b = next(iter(ledger_values))
                if curr_a == curr_b and abs(value_a - value_b) > Decimal("1"):
                    add(
                        f"The document reports different invoice and payment-ledger "
                        f"amounts ({curr_a} {value_a} vs {curr_b} {value_b}). "
                        "Reconcile the amounts, including any fees or adjustments.",
                        [source], review_only=True,
                    )

            # A difference between invoice date and delivery date is normal.
            # Only flag an explicitly reported disagreement about ONE event,
            # with two distinct attributed record identifiers and valid dates.
            if _SAME_EVENT_DATE_CONTEXT.search(body):
                reported_dates: dict[str, set[str]] = defaultdict(set)
                for match in _REPORTED_RECORD_DATE.finditer(body):
                    if _valid_iso_date(match.group(2)):
                        reported_dates[match.group(1).upper()].add(match.group(2))
                unambiguous = [(label, next(iter(values))) for label, values in
                               reported_dates.items() if len(values) == 1]
                for index, (label_a, date_a) in enumerate(unambiguous):
                    for label_b, date_b in unambiguous[index + 1:]:
                        if date_a != date_b:
                            add(
                                f"Two attributed records ({label_a} and {label_b}) "
                                f"report different dates ({date_a} vs {date_b}) for "
                                "an event whose correct date requires verification. "
                                "Confirm the event type and original timestamps.",
                                [source],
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

    return list(dict.fromkeys(reasons)), list(dict.fromkeys(notes)), list(dict.fromkeys(sources))


def find_evidence_conflicts(complaint_text: str, chunks: Iterable[TextChunk]) -> tuple[list[str], list[str]]:
    """Retained helper interface; return explicit conflicts plus reconciliation notes."""
    conflicts, notes, sources = find_review_findings(complaint_text, chunks)
    return conflicts + notes, sources


def apply_evidence_conflict_review(
    complaint_text: str, chunks: Iterable[TextChunk], gateway: GatewaySummary
) -> tuple[GatewaySummary, list[str]]:
    """Escalate explicit same-record discrepancies; ambiguous event/role
    differences are review notes, not automatic contradictions."""
    reasons, notes, sources = find_review_findings(complaint_text, chunks)
    return apply_review_findings(gateway, reasons, notes, sources)


def apply_review_findings(
    gateway: GatewaySummary, reasons: list[str], notes: list[str], sources: list[str]
) -> tuple[GatewaySummary, list[str]]:
    """Apply precomputed findings without running document verification again."""
    if not reasons and not notes:
        return gateway, []
    clarification = "Obtain the original linked records and reconcile the reported discrepancies before deciding which evidence is correct."
    decision = gateway.decision
    action = gateway.recommended_action
    if reasons:
        decision, action = "CONTRADICTORY", "ESCALATE_MANUAL_REVIEW"
    elif gateway.decision == "SUFFICIENT":
        decision, action = "PARTIAL", "CONDITIONAL_RESOLUTION"
    rationale = (
        gateway.rationale + " Independent document consistency review requires clarification. "
        "Numerical claim-level NLI and sufficiency scores are unchanged. "
        "A review note is not a contradiction; neither finding establishes fraud or document authenticity."
    )
    updated = gateway.model_copy(update={
        "decision": decision, "recommended_action": action, "rationale": rationale,
        "detected_conflicts": list(dict.fromkeys(gateway.detected_conflicts + reasons)),
        "review_notes": list(dict.fromkeys(gateway.review_notes + notes)),
        "missing_evidence": list(dict.fromkeys(gateway.missing_evidence + [clarification])),
    })
    return updated, sources
