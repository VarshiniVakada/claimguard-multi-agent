"""Experimental supplied-evidence general fact verification (not production ClaimGuard).

Uses the local application's FAISS retrieval and NLI model, with an alternative
semantic/traceability abstention gate. Does not modify or call the consumer API.
Not the official AVeriTeC task (gold Q&A evidence is supplied).
Requires evaluate_averitec.py in the same evaluation folder.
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
import sys
import time
from urllib.parse import urlsplit

from evaluate_averitec import LABELS, DEFAULT_DATA, metrics, norm

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

# All cases inspected in the prior 40-case consumer-Gateway development run.
# They must never be included in the new candidate's holdout.
DEVELOPMENT_IDS = frozenset("""
AVD-0301 AVD-0451 AVD-0145 AVD-0294 AVD-0481 AVD-0149 AVD-0362 AVD-0441
AVD-0364 AVD-0283 AVD-0267 AVD-0184 AVD-0062 AVD-0208 AVD-0480 AVD-0311
AVD-0224 AVD-0289 AVD-0193 AVD-0354 AVD-0143 AVD-0012 AVD-0370 AVD-0469
AVD-0230 AVD-0059 AVD-0284 AVD-0496 AVD-0016 AVD-0048 AVD-0327 AVD-0154
AVD-0405 AVD-0054 AVD-0210 AVD-0218 AVD-0443 AVD-0264 AVD-0458 AVD-0209
""".split())
PILOT_IDS = frozenset(("AVD-0054", "AVD-0496", "AVD-0354", "AVD-0224"))
# Predeclared heuristic, NOT a calibrated probability or validated reliability prior.
RELATION_THRESHOLD = 0.80
WORD_WINDOW = 130
WORD_OVERLAP = 20
EXPECTED_DATA_HASH = "499793726b4a5406780928a3d9dedc48d6dd53de778f22437d129cacdb08e300"


def normalize_label(raw):
    return norm(raw).lower().replace("cherrypicking", "cherry-picking")


def valid_source(raw):
    """Syntactic traceability only: does NOT verify access, source quality or truth."""
    try:
        u = urlsplit(norm(raw))
        return u.scheme in {"http", "https"} and bool(u.hostname) and "." in u.hostname
    except ValueError:
        return False


def evidence_passages(case, cid):
    """NLI/retrieval receive answer statements, not the question or gold verdict.
    For Boolean answers use the annotation's existing explanation when supplied.
    Bare Yes/No without explanation is excluded; it is not self-contained evidence.
    """
    passages, seen = [], set()
    for q in case.get("questions") or []:
        for a in q.get("answers") or []:
            kind = norm(a.get("answer_type")).lower()
            raw_answer = norm(a.get("answer"))
            if kind == "unanswerable" or not raw_answer:
                continue
            if kind == "boolean" or raw_answer.lower().strip(".") in {"yes", "no", "true", "false"}:
                answer = norm(a.get("boolean_explanation"))
                if not answer:
                    continue
            else:
                answer = raw_answer
            source = norm(a.get("source_url"))
            traceable = valid_source(source)
            if not traceable and valid_source(a.get("cached_source_url")):
                source = norm(a.get("cached_source_url"))
                traceable = True
            if not traceable:
                source = ""
            if (answer, source) in seen:
                continue
            seen.add((answer, source))
            words = answer.split()
            for start in range(0, len(words), WORD_WINDOW - WORD_OVERLAP):
                part = " ".join(words[start:start + WORD_WINDOW])
                if not part:
                    continue
                passages.append({
                    "chunk_id": f"{cid}_ans{len(passages)+1}",
                    "text": part,
                    "char_count": len(part),
                    "word_count": len(part.split()),
                    "source_name": source or "unattributed",
                    "document_type": "other",
                    "page_number": None,
                    "traceable": traceable,
                })
                if start + WORD_WINDOW >= len(words):
                    break
    return passages


def decide(scored):
    """Conditional relation verdict, not a consumer approval or document authentication."""
    traced_ent = any(e["traceable"] and e["entailment"] >= RELATION_THRESHOLD
                      and e["entailment"] > e["contradiction"] for e in scored)
    traced_con = any(e["traceable"] and e["contradiction"] >= RELATION_THRESHOLD
                      and e["contradiction"] > e["entailment"] for e in scored)
    untraced_con = any(not e["traceable"] and e["contradiction"] >= RELATION_THRESHOLD
                       and e["contradiction"] > e["entailment"] for e in scored)
    if traced_con:
        return "CONTRADICTORY", ("both supporting and opposing passages" if traced_ent
                                 else "strong opposing passage; manual review")
    if traced_ent and untraced_con:
        return "PARTIAL", "support found, but unattributed opposition requires clarification"
    if traced_ent:
        return "SUFFICIENT", "strong supporting passage with traceable attribution; conditional on supplied evidence"
    return "INSUFFICIENT", "no sufficiently strong, traceable supporting or opposing passage"


def score_case(claim, passages, top_k):
    # Lazy imports make --dry-run possible without loading the application models.
    from app.models.schemas import TextChunk
    from app.services.vector_store import retrieve_evidence_for_claims
    from app.services.nli_service import predict_nli_batch

    if not passages:
        return [], 0
    chunks = [TextChunk(**{k: v for k, v in a.items() if k != "traceable"})
              for a in passages]
    by_id = {a["chunk_id"]: a for a in passages}
    retrieved, indexed = retrieve_evidence_for_claims(
        claims=[claim], chunks=chunks, top_k=top_k
    )
    top = retrieved[0] if retrieved else []
    pairs = [(item.text, claim) for item in top]
    results = predict_nli_batch(pairs)
    if len(results) != len(top):
        raise RuntimeError("NLI output count did not match retrieval count")
    scored = []
    for item, raw in zip(top, results):
        scored.append({
            "chunk_id": item.chunk_id,
            "source": item.source_name,
            "traceable": by_id[item.chunk_id]["traceable"],
            "similarity": round(float(item.similarity_score), 4),
            "label": raw["label"],
            "entailment": float(raw["entailment"]),
            "contradiction": float(raw["contradiction"]),
            "neutral": float(raw["neutral"]),
            "text": item.text,
        })
    return scored, indexed


def select_cases(records, split, per_label, seed):
    groups = defaultdict(list)
    all_counts = Counter()
    exclusions = []
    for i, r in enumerate(records):
        if not isinstance(r, dict):
            raise ValueError(f"Invalid record {i}")
        cid = f"AVD-{i+1:04d}"
        label = normalize_label(r.get("label"))
        if label not in LABELS:
            raise ValueError(f"Unknown reference label at {cid}: {label!r}")
        all_counts[label] += 1
        in_scope = ((split == "pilot" and cid in PILOT_IDS)
                    or (split == "development" and cid in DEVELOPMENT_IDS)
                    or (split == "holdout" and cid not in DEVELOPMENT_IDS))
        if not in_scope:
            continue
        claim = norm(r.get("claim"))
        if not claim:
            exclusions.append(cid)
            continue
        groups[label].append({"case_id": cid, "claim": claim,
                              "original_label": label, "expected": LABELS[label],
                              "passages": evidence_passages(r, cid)})
    rng = random.Random(seed)
    selected = []
    for label in LABELS:
        items = groups[label][:]
        rng.shuffle(items)
        if per_label and len(items) < per_label:
            raise ValueError(f"{label}: only {len(items)} eligible cases; reduce --per-label")
        selected.extend(items if not per_label else items[:per_label])
    rng.shuffle(selected)
    return selected, dict(all_counts), exclusions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=("pilot", "development", "holdout"),
                        default="pilot")
    parser.add_argument("--per-label", type=int, default=0,
                        help="0 means all cases in the chosen split; otherwise sample per original label.")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent/"results"/"averitec_general")
    args = parser.parse_args()
    if args.per_label < 0 or not 1 <= args.top_k <= 20:
        parser.error("Invalid per-label or top-k")
    try:
        raw = args.data.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != EXPECTED_DATA_HASH:
            parser.error("Dataset hash differs from your original 500-case dev.json. "
                         "The AVD case IDs depend on its order; use the original downloaded file.")
        records = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(records, list) or len(records) != 500:
            parser.error("Expected the original 500-record development JSON.")
        if len(DEVELOPMENT_IDS) != 40:
            raise RuntimeError("Incorrect development ID exclusion count")
        selected, counts, exclusions = select_cases(records, args.split, args.per_label, args.seed)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    if not selected:
        parser.error("No eligible cases")
    print(f"Loaded {len(records)} cases; selected {len(selected)} in {args.split}.")
    print("Selected reference labels:", dict(Counter(a["original_label"] for a in selected)))
    print("Cases with no self-contained answer passages:", sum(not a["passages"] for a in selected))
    print("Relation threshold:", RELATION_THRESHOLD)
    print("General-domain alternative: answer-only retrieval + NLI + attribution-aware abstention.")
    print("Production consumer gateway is unchanged. No Ollama or HTTP API calls.")
    if args.dry_run:
        print("Dry run complete. No model inference.")
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    stem = args.output_dir / f"general_{args.split}_{stamp}"
    pred_path = stem.with_name(stem.name+"_predictions.csv")
    detail_path = stem.with_name(stem.name+"_details.jsonl")
    metrics_path = stem.with_name(stem.name+"_metrics.json")
    fields = ["case_id", "original_label", "expected", "predicted", "evidence_chunks",
              "retrieved_chunks", "best_entailment", "best_contradiction", "reason",
              "latency_ms", "error"]
    rows = []
    with pred_path.open("w", encoding="utf-8-sig", newline="") as f, detail_path.open("w", encoding="utf-8") as df:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for i, case in enumerate(selected, 1):
            row = dict(case_id=case["case_id"], original_label=case["original_label"],
                       expected=case["expected"], predicted="", evidence_chunks=len(case["passages"]),
                       retrieved_chunks=0, best_entailment=0.0, best_contradiction=0.0,
                       reason="", latency_ms=0, error="")
            scored = []
            started = time.perf_counter()
            try:
                # Gold labels never enter these functions.
                scored, _ = score_case(case["claim"], case["passages"], args.top_k)
                row["predicted"], row["reason"] = decide(scored)
                row["retrieved_chunks"] = len(scored)
                row["best_entailment"] = max((x["entailment"] for x in scored), default=0.0)
                row["best_contradiction"] = max((x["contradiction"] for x in scored), default=0.0)
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
            row["latency_ms"] = round((time.perf_counter()-started)*1000, 2)
            w.writerow(row); f.flush()
            df.write(json.dumps({"case_id":case["case_id"], "claim":case["claim"],
                                 "expected":case["expected"], "prediction":row,
                                 "retrieved_evidence":scored}, ensure_ascii=False)+"\n")
            df.flush()
            rows.append(row)
            print(f"[{i}/{len(selected)}] {row['case_id']} expected={row['expected']} "
                  f"predicted={row['predicted'] or 'ERROR'}; {row['latency_ms']/1000:.2f}s", flush=True)
            if row["error"]:
                print("  "+row["error"], flush=True)
    summary = metrics(rows)
    summary["average_local_latency_ms"] = summary.pop("average_api_latency_ms")
    summary.update({
        "variant":"experimental general semantic/traceability gate v1",
        "split":args.split, "dataset":"AVeriTeC original labeled development JSON",
        "dataset_sha256":digest, "original_label_counts":counts, "excluded_empty_claims":exclusions,
        "excluded_development_case_ids":sorted(DEVELOPMENT_IDS) if args.split=="holdout" else [],
        "selected_case_ids":[s["case_id"] for s in selected],
        "seed":args.seed, "per_label":args.per_label, "top_k":args.top_k,
        "nli_relation_threshold":RELATION_THRESHOLD, "label_mapping":LABELS,
        "notes":[
            "Experimental alternative, not the original ClaimGuard consumer Gateway or full three-approach comparison.",
            "Given annotated answers, not raw web retrieval or original consumer documents.",
            "Answer-only passages may lose context; bare Boolean answers without a supplied explanation are omitted.",
            "Source traceability is a syntactic URL check only, not verified authenticity or credibility.",
            "The threshold is heuristic and not calibrated; predictions are conditional on supplied evidence.",
            "Refuted and conflicting labels are merged only for mapped scoring; per-original-label counts retained.",
            "PARTIAL is a strict mismatch; no corresponding reference label.",
            "The 40 inspected cases are excluded from holdout. Holdout must not be tuned on; if changing after viewing it, use a new unseen benchmark.",
            "Latency is observed local computation, not HTTP, frontend, or Ollama latency.",
        ],
    })
    metrics_path.write_text(json.dumps(summary,indent=2,ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print("Predictions saved:", pred_path)
    print("Details saved:", detail_path)
    print("Metrics saved:", metrics_path)
    if summary["failed_cases"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
