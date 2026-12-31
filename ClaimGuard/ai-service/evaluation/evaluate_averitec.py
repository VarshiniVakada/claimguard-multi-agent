"""External ClaimGuard gateway evaluation using the labeled AVeriTeC dev split.

Source: https://fever.ai/dataset/averitec.html (CC BY-NC 4.0).
This is a supplied-annotated-evidence experiment, NOT the official AVeriTeC
web-retrieval benchmark. It uses only the claim and annotated Q&A evidence,
never the gold verdict or fact-check justification, in the API request.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import textwrap
import time
from urllib.parse import urlparse
from urllib.request import Request, urlopen

LABELS = {
    "supported": "SUFFICIENT",
    "refuted": "CONTRADICTORY",
    "not enough evidence": "INSUFFICIENT",
    "conflicting evidence/cherry-picking": "CONTRADICTORY",
}
GOLD = ("SUFFICIENT", "INSUFFICIENT", "CONTRADICTORY")
PRED = (*GOLD, "PARTIAL")
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "datasets" / "averitec" / "dev.json"


def norm(value):
    return " ".join(str(value or "").split())


def make_chunks(case, case_id):
    chunks = []
    seen = set()
    for question in case.get("questions") or []:
        q = norm(question.get("question"))
        for ans in question.get("answers") or []:
            answer = norm(ans.get("answer"))
            kind = norm(ans.get("answer_type")).lower()
            # An unanswerable QA is not a piece of positive evidence.
            if not answer or kind == "unanswerable":
                continue
            explanation = norm(ans.get("boolean_explanation")) if kind == "boolean" else ""
            body = f"Question: {q}\nAnswer: {answer}" if q else f"Answer: {answer}"
            if explanation:
                body += f"\nExplanation: {explanation}"
            hostname = urlparse(norm(ans.get("source_url"))).hostname or "unattributed"
            key = (body, hostname)
            if key in seen:
                continue
            seen.add(key)
            # Preserve Q&A when possible. Long annotations get neutral text chunks.
            parts = textwrap.wrap(body, width=450, break_long_words=True,
                                  break_on_hyphens=False) or [body]
            for part in parts:
                chunks.append({
                    "chunk_id": f"{case_id}_e{len(chunks)+1}",
                    "text": part,
                    "char_count": len(part),
                    "word_count": len(part.split()),
                    "source_name": hostname,
                    # Web evidence is not an invoice, warranty or service report.
                    "document_type": "other",
                    "page_number": None,
                })
    return chunks


def request_json(url, payload=None, timeout=180):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def metrics(rows):
    completed = [r for r in rows if not r["error"]]
    correct = sum(r["expected"] == r["predicted"] for r in completed)
    confusion = {g: {p: 0 for p in (*PRED, "ERROR")} for g in GOLD}
    subgroups = {}
    per_class = {}
    for r in rows:
        confusion[r["expected"]][r["predicted"] if not r["error"] else "ERROR"] += 1
        sub = subgroups.setdefault(r["original_label"], {
            "attempted": 0, "correct": 0, "failed": 0,
            "predictions": {p: 0 for p in (*PRED, "ERROR")}})
        sub["attempted"] += 1
        sub["correct"] += int(not r["error"] and r["predicted"] == r["expected"])
        sub["failed"] += int(bool(r["error"]))
        sub["predictions"][r["predicted"] if not r["error"] else "ERROR"] += 1
    for g in GOLD:
        tp = confusion[g][g]
        expected_n = sum(confusion[g].values())
        predicted_n = sum(confusion[k][g] for k in GOLD)
        precision = tp / predicted_n if predicted_n else 0.0
        recall = tp / expected_n if expected_n else 0.0
        f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
        per_class[g] = dict(precision=round(precision, 4),
                            recall=round(recall, 4), f1=round(f1, 4),
                            gold_count=expected_n)
    risk = [r for r in completed if r["expected"] != "SUFFICIENT"]
    for sub in subgroups.values():
        sub["accuracy"] = round(sub["correct"]/sub["attempted"], 4)
    return {
        "attempted_cases": len(rows), "completed_cases": len(completed),
        "failed_cases": len(rows)-len(completed), "correct_cases": correct,
        "accuracy_on_completed": round(correct/len(completed), 4) if completed else None,
        "accuracy_counting_failures_as_incorrect": round(correct/len(rows), 4) if rows else None,
        "macro_f1_mapped_classes": round(statistics.mean(
            per_class[g]["f1"] for g in GOLD if per_class[g]["gold_count"]), 4) if rows else None,
        "unsafe_acceptance_count": sum(r["predicted"] == "SUFFICIENT" for r in risk),
        "unsafe_acceptance_denominator_completed": len(risk),
        "unsafe_acceptance_rate": round(sum(r["predicted"] == "SUFFICIENT" for r in risk)/len(risk),4) if risk else None,
        "partial_count": sum(r["predicted"] == "PARTIAL" for r in completed),
        "partial_rate": round(sum(r["predicted"] == "PARTIAL" for r in completed)/len(completed), 4) if completed else None,
        "average_api_latency_ms": round(statistics.mean(r["latency_ms"] for r in completed),2) if completed else None,
        "per_class": per_class, "per_original_label": subgroups, "confusion": confusion,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--per-label", type=int, default=1, help="Cases per original label; 0 evaluates all eligible rows")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent/"results"/"averitec")
    args = p.parse_args()
    if args.per_label < 0 or not 1 <= args.top_k <= 20 or args.timeout < 1:
        p.error("Invalid --per-label, --top-k or --timeout.")
    if not args.data.is_file():
        p.error(f"Dataset not found: {args.data}. Download the labeled dev.json first.")
    raw = args.data.read_bytes()
    records = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(records, list):
        p.error("Expected a JSON array of labeled AVeriTeC development cases.")
    groups = defaultdict(list)
    excluded = []
    counts = Counter()
    for i, case in enumerate(records):
        if not isinstance(case, dict):
            p.error(f"Invalid row {i}.")
        label = norm(case.get("label")).lower().replace("cherrypicking", "cherry-picking")
        counts[label] += 1
        if label not in LABELS:
            p.error(f"Unknown or missing gold label at row {i}: {label!r}. Use labeled dev.json, not blind test.json.")
        cid = f"AVD-{i+1:04d}"
        claim = norm(case.get("claim"))
        if len(claim) < 10:
            excluded.append({"case_id":cid,"label":label,"reason":"claim shorter than API minimum of 10"})
            continue
        groups[label].append({"case_id":cid, "original_label":label,
                              "expected":LABELS[label], "claim":claim,
                              "chunks":make_chunks(case,cid)})
    print(f"Loaded {len(records)} AVeriTeC cases.")
    print("Original labels:", dict(counts))
    print("Excluded cases:", len(excluded))
    rng = random.Random(args.seed)
    selected = []
    for label in LABELS:
        g = sorted(groups[label], key=lambda x: x["case_id"])
        if args.per_label and len(g) < args.per_label:
            p.error(f"Only {len(g)} eligible cases for {label}; reduce --per-label.")
        rng.shuffle(g)
        selected.extend(g[:args.per_label] if args.per_label else g)
    rng.shuffle(selected)
    if not selected:
        p.error("No eligible cases.")
    print(f"Selected {len(selected)} cases:", dict(Counter(s["original_label"] for s in selected)))
    print("Cases with no answerable evidence:", sum(not s["chunks"] for s in selected))
    print("Mode: gateway only, provided annotated Q&A, no Ollama, all evidence tagged other.")
    if args.dry_run:
        print("Dry run complete. No API calls sent.")
        return
    base = args.base_url.rstrip("/")
    try:
        health = request_json(base+"/health", timeout=15)
        if not health.get("success"):
            raise RuntimeError("Unsuccessful health response.")
    except Exception as e:
        p.exit(1, f"AI service unavailable: {e}\nStart FastAPI with python -m uvicorn app.main:app --port 8000.\n")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    prefix = args.output_dir/f"averitec_{stamp}"
    csv_path = prefix.with_name(prefix.name+"_predictions.csv")
    json_path = prefix.with_name(prefix.name+"_metrics.json")
    rows = []
    names = ["case_id","original_label","expected","predicted","evidence_chunks","sufficiency_score","latency_ms","error"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        for n, s in enumerate(selected, 1):
            # The expected label, original label and fact-check justification
            # are deliberately kept out of the evaluation request.
            payload = {"complaint_text":s["claim"], "chunks":s["chunks"],
                       "top_k":args.top_k, "run_llm":False}
            row = dict(case_id=s["case_id"],original_label=s["original_label"],
                       expected=s["expected"],predicted="",evidence_chunks=len(s["chunks"]),
                       sufficiency_score="",latency_ms=0,error="")
            start = time.perf_counter()
            try:
                response = request_json(base+"/api/verify/compare", payload, args.timeout)
                if not response.get("success"):
                    raise ValueError("Unsuccessful API response")
                gateway = response["gateway"]
                verdict = gateway["decision"]
                if verdict not in PRED:
                    raise ValueError(f"Unknown gateway decision {verdict!r}")
                row["predicted"] = verdict
                row["sufficiency_score"] = gateway.get("sufficiency_score", "")
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
            row["latency_ms"] = round((time.perf_counter()-start)*1000, 2)
            writer.writerow(row)
            f.flush()
            rows.append(row)
            print(f"[{n}/{len(selected)}] {s['case_id']} expected={s['expected']} predicted={row['predicted'] or 'ERROR'}; {row['latency_ms']/1000:.2f}s", flush=True)
            if row["error"]:
                print("  "+row["error"], flush=True)
    result = metrics(rows)
    result.update({
        "dataset":"AVeriTeC labeled development split",
        "source":"https://fever.ai/dataset/averitec.html",
        "dataset_sha256":hashlib.sha256(raw).hexdigest(),
        "dataset_original_label_counts":dict(counts),
        "excluded":excluded,
        "selected_case_ids":[s["case_id"] for s in selected],
        "seed":args.seed,"per_label":args.per_label,"top_k":args.top_k,
        "label_mapping":LABELS,"api_health":health,
        "notes":[
            "Real-world public textual claims, not Indian consumer complaints.",
            "Provided human-annotated Q&A evidence (including boolean explanations), not original web retrieval or raw document upload.",
            "Gold verdict and fact-check justification are excluded from the API input.",
            "Refuted and Conflicting Evidence/Cherry-picking are merged only for mapped ClaimGuard scoring; original-label results are also reported.",
            "PARTIAL has no corresponding reference label and counts as a strict mismatch.",
            "All evidence is tagged other; this does not calibrate document-type reliability.",
            "Gateway-only evaluation, not the full Ollama comparison or the official AVeriTeC score.",
            "Keep the model and thresholds frozen for an independent benchmark; no tuning on this evaluation set.",
        ],
    })
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("Predictions saved:", csv_path)
    print("Metrics saved:", json_path)
    if result["failed_cases"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
