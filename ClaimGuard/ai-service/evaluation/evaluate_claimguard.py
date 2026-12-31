"""Evaluate the ClaimGuard Gateway against the synthetic consumer dataset.

Run from ai-service with its virtual environment active and FastAPI on port 8000.
This script intentionally evaluates Gateway-only mode (run_llm=False).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from urllib import error, request

SCRIPT_DIR = Path(__file__).resolve().parent
AI_SERVICE = SCRIPT_DIR.parent
PROJECT_DIR = AI_SERVICE.parent
sys.path.insert(0, str(AI_SERVICE))

LABEL_MAP = {
    "SUFFICIENT": "SUFFICIENT",
    "INSUFFICIENT": "INSUFFICIENT",
    "CONFLICTED": "CONTRADICTORY",
}
PREDICTION_LABELS = {"SUFFICIENT", "PARTIAL", "INSUFFICIENT", "CONTRADICTORY"}

# Coarse document categories based on source type, not outcome labels.
# A support case is treated as correspondence, not an independent inspection.
DOCUMENT_TYPE_MAP = {
    "purchase invoice": "invoice",
    "transaction or delivery record": "delivery_log",
    "issue or service record": "chat_log",
    "support message": "chat_log",
    "consumer statement": "other",
    "purchase or order record": "other",
    "order summary": "other",
    "payment screenshot transcription": "other",
}

RESULT_COLUMNS = [
    "case_id", "split", "expected_label", "predicted_label", "correct",
    "evidence_count", "indexed_chunks", "claim_count", "sufficiency_score",
    "contradiction_risk", "supported_claims", "partially_supported_claims",
    "contradicted_claims", "unsupported_claims", "latency_ms", "error",
]


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        return list(reader)


def load_data(cases_path: Path, evidence_path: Path):
    cases = read_csv(cases_path, {
        "case_id", "complaint_text", "ground_truth_sufficiency_label",
        "split", "evidence_count",
    })
    evidence = read_csv(evidence_path, {
        "case_id", "evidence_id", "file_name", "evidence_type",
        "evidence_text", "split",
    })
    by_case = defaultdict(list)
    case_map = {row["case_id"]: row for row in cases}
    if len(case_map) != len(cases):
        raise ValueError("Duplicate case IDs in cases CSV.")
    seen = set()
    for row in evidence:
        cid = row["case_id"]
        if cid not in case_map:
            raise ValueError(f"Evidence belongs to unknown case {cid}")
        if row["evidence_id"] in seen:
            raise ValueError(f"Duplicate evidence ID: {row['evidence_id']}")
        seen.add(row["evidence_id"])
        if row["split"] != case_map[cid]["split"]:
            raise ValueError(f"Split mismatch for evidence of {cid}")
        by_case[cid].append(row)

    for row in cases:
        cid = row["case_id"]
        if len(by_case[cid]) != int(row["evidence_count"]):
            raise ValueError(f"Evidence count mismatch for {cid}")
        if row["ground_truth_sufficiency_label"] not in LABEL_MAP:
            raise ValueError(f"Unknown gold label for {cid}")
    return cases, by_case, len(evidence)


def balanced_sample(cases: list[dict], split: str, limit: int, seed: int):
    selected = [c for c in cases if c["split"] == split]
    if not selected:
        raise ValueError(f"No cases for split {split!r}")
    if limit < 0:
        raise ValueError("--limit must be 0 or positive.")
    if limit == 0:
        return selected
    rng = random.Random(seed)
    groups = defaultdict(list)
    for case in selected:
        groups[case["ground_truth_sufficiency_label"]].append(case)
    for group in groups.values():
        rng.shuffle(group)
    balanced = []
    labels = sorted(groups)
    while len(balanced) < min(limit, len(selected)):
        for label in labels:
            if groups[label] and len(balanced) < limit:
                balanced.append(groups[label].pop())
    return balanced


def build_chunks(evidence_rows: list[dict]):
    # Use the same production chunker as the AI service.
    from app.utils.text_utils import chunk_text

    chunks = []
    for row in evidence_rows:
        text = row["evidence_text"].strip()
        if not text:
            continue
        file_name = row["file_name"] or "evidence.txt"
        evidence_id = row["evidence_id"]
        doc_type = DOCUMENT_TYPE_MAP.get(
            row["evidence_type"].strip().lower(), "other"
        )
        result = chunk_text(
            text,
            source_name=f"{evidence_id}_{file_name}",
            document_type=doc_type,
            page_number=1,
            id_prefix=f"dataset_{evidence_id}",
        )
        chunks.extend(chunk.model_dump() for chunk in result)
    return chunks


def post_compare(url: str, complaint_text: str, chunks, timeout: float, top_k: int):
    # Never send ground-truth labels, annotation notes, split, or expected action.
    payload = {
        "complaint_text": complaint_text,
        "chunks": chunks,
        "top_k": top_k,
        "run_llm": False,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with request.urlopen(req, timeout=timeout) as response:
        data = json.load(response)
    elapsed = round((time.perf_counter() - started) * 1000, 2)
    if not data.get("success", True):
        raise ValueError("FastAPI returned success=false")
    gateway = data["gateway"]
    if gateway["decision"] not in PREDICTION_LABELS:
        raise ValueError(f"Unexpected Gateway decision: {gateway['decision']}")
    return data, elapsed


def compute_metrics(rows: list[dict]) -> dict:
    valid = [r for r in rows if not r["error"]]
    pred = [r["predicted_label"] for r in valid]
    classes = sorted(set(LABEL_MAP.values()))
    correct = sum(r["expected_label"] == r["predicted_label"] for r in valid)
    per_class = {}
    for label in classes:
        tp = sum(r["expected_label"] == label and r["predicted_label"] == label for r in valid)
        fp = sum(r["expected_label"] != label and r["predicted_label"] == label for r in valid)
        fn = sum(r["expected_label"] == label and r["predicted_label"] != label for r in valid)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "gold_count": tp + fn,
        }
    unsafe_cases = [r for r in valid if r["expected_label"] in {"INSUFFICIENT", "CONTRADICTORY"}]
    confusion = {
        gold: {p: sum(r["expected_label"] == gold and r["predicted_label"] == p for r in valid)
               for p in sorted(PREDICTION_LABELS)}
        for gold in classes
    }
    return {
        "attempted_cases": len(rows),
        "completed_cases": len(valid),
        "failed_cases": len(rows) - len(valid),
        "accuracy_on_completed": round(correct / len(valid), 4) if valid else None,
        "accuracy_counting_failures_as_incorrect": round(correct / len(rows), 4) if rows else None,
        "macro_f1_gold_classes": round(mean(v["f1"] for v in per_class.values()), 4) if valid else None,
        "unsafe_acceptance_rate": round(sum(r["predicted_label"] == "SUFFICIENT" for r in unsafe_cases) / len(unsafe_cases), 4) if unsafe_cases else None,
        "abstention_rate": round(sum(p in {"INSUFFICIENT", "CONTRADICTORY"} for p in pred) / len(valid), 4) if valid else None,
        "partial_rate": round(pred.count("PARTIAL") / len(valid), 4) if valid else None,
        "average_api_latency_ms": round(mean(float(r["latency_ms"]) for r in valid), 2) if valid else None,
        "prediction_counts": dict(Counter(pred)),
        "per_class": per_class,
        "confusion": confusion,
        "notes": [
            "Synthetic seed labels require human review; results are not proof of real-world performance.",
            "Dataset has no PARTIAL gold class; PARTIAL predictions count as strict mismatches.",
            "CONFLICTED gold labels are mapped to CONTRADICTORY for evaluation.",
            "Latency is client-observed FastAPI request duration, not end-to-end frontend or Express latency.",
            "No Ollama comparisons are run in this gateway-only evaluation.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=PROJECT_DIR / "datasets" / "claimguard" / "ClaimGuard_cases_450.csv")
    parser.add_argument("--evidence", type=Path, default=PROJECT_DIR / "datasets" / "claimguard" / "ClaimGuard_evidence_1350.csv")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="train")
    parser.add_argument("--limit", type=int, default=6, help="0 means all cases in the selected split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--url", default="http://localhost:8000/api/verify/compare")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not 1 <= args.top_k <= 20:
        parser.error("--top-k must be between 1 and 20")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    cases, by_case, evidence_count = load_data(args.cases, args.evidence)
    selected = balanced_sample(cases, args.split, args.limit, args.seed)
    print(f"Loaded {len(cases)} cases and {evidence_count} evidence rows.")
    print(f"Selected {len(selected)} {args.split} cases: {dict(Counter(c['ground_truth_sufficiency_label'] for c in selected))}", flush=True)
    if args.dry_run:
        print("Dry run complete. No API calls sent.")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    pred_path = args.output_dir / f"predictions_{args.split}_{stamp}.csv"
    metrics_path = args.output_dir / f"metrics_{args.split}_{stamp}.json"
    rows = []
    with pred_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        for i, case in enumerate(selected, start=1):
            cid = case["case_id"]
            expected = LABEL_MAP[case["ground_truth_sufficiency_label"]]
            row = {
                "case_id": cid, "split": args.split, "expected_label": expected,
                "predicted_label": "", "correct": False, "evidence_count": len(by_case[cid]),
                "error": "",
            }
            try:
                chunks = build_chunks(by_case[cid])
                data, latency = post_compare(args.url, case["complaint_text"], chunks, args.timeout, args.top_k)
                gateway = data["gateway"]
                row.update({
                    "predicted_label": gateway["decision"],
                    "correct": gateway["decision"] == expected,
                    "indexed_chunks": data.get("total_indexed_chunks", len(chunks)),
                    "claim_count": data.get("claim_count", gateway.get("total_claims")),
                    "sufficiency_score": gateway.get("sufficiency_score"),
                    "contradiction_risk": gateway.get("max_contradiction_risk"),
                    "supported_claims": gateway.get("supported_claims"),
                    "partially_supported_claims": gateway.get("partially_supported_claims"),
                    "contradicted_claims": gateway.get("contradicted_claims"),
                    "unsupported_claims": gateway.get("unsupported_claims"),
                    "latency_ms": latency,
                })
                print(f"[{i}/{len(selected)}] {cid}: expected={expected}, predicted={gateway['decision']}; {latency/1000:.2f}s", flush=True)
            except error.HTTPError as exc:
                row["error"] = f"HTTP {exc.code}: {exc.read(500).decode('utf-8', errors='replace')}"
                print(f"[{i}/{len(selected)}] {cid}: {row['error']}", flush=True)
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                print(f"[{i}/{len(selected)}] {cid}: {row['error']}", flush=True)
            writer.writerow(row)
            file.flush()
            rows.append(row)

    metrics = compute_metrics(rows)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Predictions saved: {pred_path}")
    print(f"Metrics saved: {metrics_path}")


if __name__ == "__main__":
    main()
