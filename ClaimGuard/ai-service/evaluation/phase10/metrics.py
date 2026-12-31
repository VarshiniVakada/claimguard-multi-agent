"""Failure-inclusive case-level metrics with explicit annotation denominators."""
from collections import Counter
from statistics import mean, median

from .config import LABELS

FAILURES = ("ERROR", "INVALID", "NOT_RUN")


def ratio(n, d):
    return round(n / d, 6) if d else None


def count_ratio(n, d):
    return {"numerator": n, "denominator": d, "rate": ratio(n, d)}


def avg(values):
    return round(mean(values), 6) if values else None


def prediction(row):
    if row is None:
        return "NOT_RUN"
    if row["status"] == "ok" and row["verdict"] in LABELS:
        return row["verdict"]
    return "INVALID" if row["status"] == "invalid" else "ERROR"


def summarize_method(cases, rows):
    gold = {c.case_id: c.label for c in cases}
    by_id = {r["case_id"]: r for r in rows}
    if len(by_id) != len(rows) or not set(by_id) <= set(gold):
        raise ValueError("Duplicate or unexpected prediction row")
    pred = {cid: prediction(by_id.get(cid)) for cid in gold}
    valid = [cid for cid in gold if pred[cid] in LABELS]
    correct = sum(pred[cid] == label for cid, label in gold.items())
    matrix = {g: {p: sum(label == g and pred[cid] == p for cid, label in gold.items())
                  for p in LABELS + FAILURES} for g in LABELS}
    per_class = {}
    for g in LABELS:
        tp = matrix[g][g]
        actual = sum(matrix[g].values())
        predicted = sum(matrix[other][g] for other in LABELS)
        # Zero when denominator is absent, but absent gold classes are excluded from primary macro.
        precision = tp / predicted if predicted else 0
        recall = tp / actual if actual else 0
        f1 = 2 * tp / (actual + predicted) if actual + predicted else 0
        per_class[g] = {"gold_count": actual, "predicted_count": predicted, "tp": tp,
                        "fp": predicted - tp, "fn": actual - tp, "precision": round(precision, 6),
                        "recall": round(recall, 6), "f1": round(f1, 6)}
    valid_rows = [by_id[cid] for cid in valid]
    citations = [c for row in valid_rows for c in row.get("citations", [])]
    quotes = [c for c in citations if c.get("quote_exact") is not None]
    recalls, precisions = [], []
    annotated = 0
    for case in cases:
        if case.relevant_ids is None:
            continue
        annotated += 1
        if case.case_id not in valid:
            continue
        relevant = set(case.relevant_ids)
        retrieved = set(by_id[case.case_id].get("retrieved_document_ids", []))
        if relevant:
            recalls.append(len(retrieved & relevant) / len(relevant))
        if retrieved:
            precisions.append(len(retrieved & relevant) / len(retrieved))
    times = [r["latency_ms"] for r in valid_rows]
    routes = [r["trace"]["routing"] for r in valid_rows if r.get("trace") and r["trace"].get("routing")]
    retried = [r for r in routes if r["retry_attempts"]]
    conflict_gold = [cid for cid, label in gold.items() if label != "CONTRADICTORY"]
    unsafe_gold = [cid for cid, label in gold.items() if label != "SUFFICIENT"]
    return {
        "selected_cases": len(cases), "attempted_cases": len(rows),
        "valid_verdicts": len(valid), "invalid_verdicts": list(pred.values()).count("INVALID"),
        "errors": list(pred.values()).count("ERROR"), "not_run": list(pred.values()).count("NOT_RUN"),
        "correct": correct, "accuracy_all_selected": ratio(correct, len(cases)),
        "accuracy_valid_only": ratio(correct, len(valid)), "verdict_coverage": ratio(len(valid), len(cases)),
        "macro_f1_gold_classes": avg([m["f1"] for m in per_class.values() if m["gold_count"]]),
        "macro_f1_all_four_classes": avg([m["f1"] for m in per_class.values()]),
        "macro_precision_gold_classes": avg([m["precision"] for m in per_class.values() if m["gold_count"]]),
        "macro_recall_gold_classes": avg([m["recall"] for m in per_class.values() if m["gold_count"]]),
        "per_class": per_class, "confusion_matrix": matrix,
        "false_contradiction_all_selected": count_ratio(sum(pred[c] == "CONTRADICTORY" for c in conflict_gold), len(conflict_gold)),
        "false_contradiction_valid_only": count_ratio(sum(pred[c] == "CONTRADICTORY" for c in conflict_gold), sum(c in valid for c in conflict_gold)),
        "unsafe_sufficient_all_selected": count_ratio(sum(pred[c] == "SUFFICIENT" for c in unsafe_gold), len(unsafe_gold)),
        "unsafe_sufficient_valid_only": count_ratio(sum(pred[c] == "SUFFICIENT" for c in unsafe_gold), sum(c in valid for c in unsafe_gold)),
        "non_sufficient_rate_valid_only": ratio(sum(pred[c] != "SUFFICIENT" for c in valid), len(valid)),
        "citation_source_validity": count_ratio(sum(c["source_valid"] for c in citations), len(citations)),
        "citation_quote_exactness": count_ratio(sum(c["quote_exact"] for c in quotes), len(quotes)),
        "citation_case_coverage_valid_only": count_ratio(sum(bool(r.get("citations")) for r in valid_rows), len(valid_rows)),
        "semantic_citation_accuracy": None, "hallucination_rate": None,
        "retrieval": {"annotated_cases": annotated, "valid_nonempty_gold_recall_cases": len(recalls),
                      "macro_document_recall": avg(recalls), "valid_nonempty_retrieval_precision_cases": len(precisions),
                      "macro_document_precision": avg(precisions)},
        "valid_latency_ms": {"count": len(times), "mean": avg(times),
                             "median": round(median(times), 3) if times else None,
                             "p95_nearest_rank": sorted(times)[max(0, (95 * len(times) + 99)//100 - 1)] if times else None},
        "retry": ({"eligible_trace_cases": len(routes), "attempt_rate": ratio(len(retried), len(routes)),
                   "retried_cases": len(retried),
                   "gaps_before": sum(r["initial_support_gaps"] for r in retried),
                   "gaps_after": sum(r["remaining_support_gaps"] for r in retried),
                   "new_spans": sum(r["new_spans"] for r in retried),
                   "stop_reasons": dict(Counter(r["stop_reason"] for r in routes))}
                  if routes else None),
    }, pred


def summarize(cases, rows, methods):
    if any(row["method"] not in methods for row in rows):
        raise ValueError("Unexpected method")
    results, predictions = {}, {}
    for method in methods:
        results[method], predictions[method] = summarize_method(
            cases, [r for r in rows if r["method"] == method])
    pairs = {}
    for i, a in enumerate(methods):
        for b in methods[i+1:]:
            joint = [case for case in cases if predictions[a][case.case_id] in LABELS
                     and predictions[b][case.case_id] in LABELS]
            gain = sum(predictions[a][c.case_id] != c.label and predictions[b][c.case_id] == c.label for c in joint)
            loss = sum(predictions[a][c.case_id] == c.label and predictions[b][c.case_id] != c.label for c in joint)
            pairs[f"{a}_vs_{b}"] = {
                "joint_valid_cases": len(joint), "second_correct_only": gain, "first_correct_only": loss,
                "joint_valid_accuracy_delta_second_minus_first": ratio(gain-loss, len(joint)),
                "all_selected_accuracy_delta_second_minus_first": ratio(results[b]["correct"]-results[a]["correct"], len(cases)),
            }
    return {"methods": results, "paired_comparisons": pairs}
