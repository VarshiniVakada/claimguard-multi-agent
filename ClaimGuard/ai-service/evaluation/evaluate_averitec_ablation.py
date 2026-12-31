"""Development-only AVeriTeC component diagnosis. No production/API edits.

Compare answer-only vs Q&A context, top-4 vs top-12 retrieval, and two
NLI backbones on previously inspected cases. No gold verdict or justification
is sent to a model. This is supplied annotated evidence, not official AVeriTeC.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

# These are the existing evaluators already installed on the user's machine.
from evaluate_averitec import DEFAULT_DATA, LABELS, metrics, norm
from evaluate_averitec_general import (
    EXPECTED_DATA_HASH, DEVELOPMENT_IDS, PILOT_IDS, normalize_label,
    evidence_passages, select_cases,
)

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))
NLI_MODELS = {
    "minilm": "cross-encoder/nli-MiniLM2-L6-H768",
    "deberta": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
}
EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2"
THRESHOLD = 0.80
TOP_KS = (4, 12)
FORMATS = ("answer", "qa")


def traceable(raw):
    """Conservative syntactic URL test, NOT credibility/authenticity checking."""
    try:
        u = urlsplit(norm(raw))
        host = u.hostname or ""
        if u.scheme not in ("http", "https") or "." not in host:
            return False
        # Reject malformed hosts like web.archihttps in the observed pilot.
        if host.endswith(("http", "https")) or any(x in host for x in (" ", "/", "\\")):
            return False
        return True
    except ValueError:
        return False


def passages(case, cid, fmt):
    # Keep baseline answer-only segmentation as in the previous evaluator.
    if fmt == "answer":
        entries = evidence_passages(case, cid)
        for e in entries:
            e["traceable"] = traceable(e["source_name"])
        return entries
    entries, seen = [], set()
    for q in case.get("questions") or []:
        question = norm(q.get("question"))
        for a in q.get("answers") or []:
            kind = norm(a.get("answer_type")).lower()
            raw = norm(a.get("answer"))
            if kind == "unanswerable" or not raw:
                continue
            if kind == "boolean" or raw.lower().strip(".") in {"yes", "no", "true", "false"}:
                explanation = norm(a.get("boolean_explanation"))
                if not explanation:
                    continue  # avoid treating a bare annotated Yes/No as proof
                # Keep the underlying explanation and its question context.
                answer = explanation
            else:
                answer = raw
            sources = [norm(a.get("source_url")), norm(a.get("cached_source_url"))]
            source = next((s for s in sources if traceable(s)), "")
            key = (question, answer, source)
            if key in seen:
                continue
            seen.add(key)
            words = answer.split()
            for start in range(0, len(words), 110):
                fragment = " ".join(words[start:start + 130])
                if not fragment:
                    continue
                # The question is context, not an independent factual assertion.
                text = f"Question (context): {question}\nAnswer (evidence): {fragment}" if question else fragment
                entries.append({"chunk_id": f"{cid}_qa{len(entries)+1}",
                                "text": text, "source_name": source or "unattributed",
                                "traceable": bool(source)})
                if start + 130 >= len(words):
                    break
    return entries


def decision(scored, threshold=THRESHOLD):
    """Same broad rule as the experimental v1: traceable strong opposition wins."""
    support = any(x["traceable"] and x["entailment"] >= threshold and x["entailment"] > x["contradiction"] for x in scored)
    opposing = any(x["traceable"] and x["contradiction"] >= threshold and x["contradiction"] > x["entailment"] for x in scored)
    uncertain_opposition = any(not x["traceable"] and x["contradiction"] >= threshold and x["contradiction"] > x["entailment"] for x in scored)
    if opposing:
        return "CONTRADICTORY"
    if support and uncertain_opposition:
        return "PARTIAL"
    return "SUFFICIENT" if support else "INSUFFICIENT"


def load_evaluator(model_key, device):
    """Use explicit logits and actual model config label names, no label-index guessing."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    model_name = NLI_MODELS[model_key]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    label_map = {}
    for idx, value in model.config.id2label.items():
        value = str(value).lower()
        for label in ("entailment", "contradiction", "neutral"):
            if label in value:
                label_map[label] = int(idx)
    if set(label_map) != {"entailment", "contradiction", "neutral"}:
        raise RuntimeError(f"Unrecognized NLI label mapping: {model.config.id2label}")
    def infer(pairs):
        if not pairs:
            return []
        out = []
        for start in range(0, len(pairs), 4):
            batch = pairs[start:start+4]
            inputs = tokenizer([p[0] for p in batch], [p[1] for p in batch],
                               truncation=True, max_length=512, padding=True, return_tensors="pt").to(device)
            with torch.inference_mode():
                prob = torch.softmax(model(**inputs).logits, dim=-1).cpu()
            for row in prob:
                vals = {k: float(row[v]) for k, v in label_map.items()}
                out.append(vals)
        return out
    # Basic sanity check detects a reversed premise or incorrect configuration.
    sanity = infer([("A television was delivered.", "A television was delivered."),
                    ("A television was delivered.", "A television was not delivered."),
                    ("The television is black.", "The television has a one-year warranty.")])
    print("NLI label indices:",label_map)
    print("Sanity predictions:", [max(x,key=x.get) for x in sanity], flush=True)
    if max(sanity[0],key=sanity[0].get) != "entailment" or max(sanity[1],key=sanity[1].get) != "contradiction":
        raise RuntimeError("NLI sanity check failed; stop rather than report unreliable metrics.")
    return infer, dict(model_name=model_name, label_map=label_map,
                       revision=getattr(model.config,"_commit_hash",None),
                       sanity=sanity)


def rank_evidence(embedder, claim, entries, limit):
    if not entries:
        return []
    # Cosine ranking using the same embedding backbone as ClaimGuard.
    vectors = embedder.encode([claim] + [e["text"] for e in entries],
                              normalize_embeddings=True, convert_to_numpy=True,
                              show_progress_bar=False)
    similarities = vectors[1:] @ vectors[0]
    idx = sorted(range(len(entries)), key=lambda i: (-float(similarities[i]), i))[:limit]
    return [dict(entries[i], similarity=float(similarities[i])) for i in idx]


def variants(model_keys, formats):
    return [(m, f, k) for m in model_keys for f in formats for k in TOP_KS]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DEFAULT_DATA)
    p.add_argument("--split",choices=("pilot","development"),default="pilot")
    p.add_argument("--model",choices=("minilm","deberta","both"),default="both")
    p.add_argument("--format",choices=("answer","qa","both"),default="both")
    p.add_argument("--device",choices=("cpu","cuda","auto"),default="cpu")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--output-dir",type=Path,default=Path(__file__).resolve().parent/"results"/"averitec_ablation")
    args=p.parse_args()
    try:
        raw=args.data.read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        if digest != EXPECTED_DATA_HASH:
            p.error("Dataset hash differs from original dev.json. Case IDs require identical order.")
        records=json.loads(raw.decode("utf-8-sig"))
        if len(records)!=500:
            p.error("Expected 500 original development rows.")
        selected,_,exclusions=select_cases(records,args.split,0,2027)
    except (OSError,ValueError) as exc:
        p.error(str(exc))
    desired=PILOT_IDS if args.split=="pilot" else DEVELOPMENT_IDS
    if {x["case_id"] for x in selected} != desired or exclusions:
        p.error("Unexpected selection. Do not accidentally access the 460-case holdout.")
    models=list(NLI_MODELS) if args.model=="both" else [args.model]
    formats=list(FORMATS) if args.format=="both" else [args.format]
    for s in selected:
        original=records[int(s["case_id"].split("-")[1])-1]
        s["formats"]={f:passages(original,s["case_id"],f) for f in formats}
    print("Development-only experiment:",args.split)
    print(f"Selected {len(selected)} previously inspected cases:",dict(Counter(s["original_label"] for s in selected)))
    print(f"Model/format/top-k configurations: {len(variants(models,formats))}")
    print("Fixed NLI threshold:", THRESHOLD)
    print("No original claim labels or justifications go to the models.")
    for f in formats:
        print(f"{f}: {sum(len(s['formats'][f]) for s in selected)} passages, "
              f"{sum(not s['formats'][f] for s in selected)} empty cases")
    if args.dry_run:
        print("Dry run complete. No inference or model downloads.")
        return
    import torch
    from sentence_transformers import SentenceTransformer
    device=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    if device=="cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable; use --device cpu.")
    print("Embedding device:",device,flush=True)
    embedder=SentenceTransformer(EMBEDDING,device=device)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    prefix=args.output_dir/f"ablation_{args.split}_{stamp}"
    details_file=prefix.with_name(prefix.name+"_details.jsonl")
    predictions_file=prefix.with_name(prefix.name+"_predictions.csv")
    summary_file=prefix.with_name(prefix.name+"_metrics.json")
    rows={v:[] for v in variants(models,formats)}
    ranked={}
    for s in selected:
        for f in formats:
            start=time.perf_counter()
            ranked[s["case_id"],f]=(rank_evidence(embedder,s["claim"],s["formats"][f],max(TOP_KS)),
                                    (time.perf_counter()-start)*1000)
    meta={}
    # Models are loaded one by one to limit memory usage. Reuse the same ranking
    # across all NLI configurations and top-k values for a controlled comparison.
    del embedder
    if device=="cuda":
        torch.cuda.empty_cache()
    with details_file.open("w",encoding="utf-8") as df:
        for m in models:
            print("Loading",NLI_MODELS[m],flush=True)
            infer,meta[m]=load_evaluator(m,device)
            for i,s in enumerate(selected,1):
                for f in formats:
                    entries,retrieval_ms=ranked[s["case_id"],f]
                    start=time.perf_counter()
                    try:
                        probs=infer([(x["text"],s["claim"]) for x in entries])
                        if len(probs)!=len(entries):
                            raise RuntimeError("NLI output count mismatch")
                        scored=[dict(x,**v) for x,v in zip(entries,probs)]
                        error=""
                    except Exception as exc:
                        scored=[]
                        error=f"{type(exc).__name__}: {exc}"
                    latency=(time.perf_counter()-start)*1000+retrieval_ms
                    decisions={}
                    for k in TOP_KS:
                        subset=scored[:k]
                        predicted=decision(subset) if not error else ""
                        decisions[str(k)]=predicted or "ERROR"
                        rows[(m,f,k)].append(dict(case_id=s["case_id"], original_label=s["original_label"],
                                                 expected=s["expected"], predicted=predicted,
                                                 latency_ms=round(latency,2),error=error,
                                                 best_entailment=max((x["entailment"] for x in subset),default=0.0),
                                                 best_contradiction=max((x["contradiction"] for x in subset),default=0.0)))
                    df.write(json.dumps({"case_id":s["case_id"],"claim":s["claim"],"expected":s["expected"],
                                         "model":m,"format":f,"decisions":decisions,"evidence":scored,"error":error},ensure_ascii=False)+"\n")
                    df.flush()
                    print(f"[{i}/{len(selected)}] {s['case_id']} {m}/{f} expected={s['expected']} "
                          f"top4={decisions['4']} top12={decisions['12']}",flush=True)
            del infer
            if device=="cuda":
                torch.cuda.empty_cache()
    summaries={}
    with predictions_file.open("w",encoding="utf-8-sig",newline="") as handle:
        writer=None
        for (m,f,k), group in rows.items():
            key=f"{m}/{f}/top{k}"
            result=metrics(group)
            # Top-k variants share a cached top-12 inference run; this is not separately timed.
            result.pop("average_api_latency_ms",None)
            result["prediction_counts"]=dict(Counter(r["predicted"] or "ERROR" for r in group))
            summaries[key]=result
            for row in group:
                record=dict(variant=key,**row)
                if writer is None:
                    writer=csv.DictWriter(handle,fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
            print(key, json.dumps({q:result[q] for q in ("accuracy_counting_failures_as_incorrect","macro_f1_mapped_classes","unsafe_acceptance_rate","failed_cases")}),flush=True)
    summary={"experiment":"Development-only supplied-evidence NLI and retrieval ablation",
             "split":args.split,"dataset_sha256":digest,"selected_case_ids":[s["case_id"] for s in selected],
             "model_metadata":meta,"embedding_model":EMBEDDING,"threshold":THRESHOLD,
             "device":device,"label_mapping":LABELS,"variants":summaries,
             "notes":["Already inspected cases; not independent test results.",
                      "Original four labels mapped into three; PARTIAL strictly incorrect.",
                      "Q&A format uses annotated questions as context; questions can bias NLI, so compare carefully.",
                      "All variants use provided answers, not web retrieval or official AVeriTeC scoring.",
                      "URL validity is syntactic, not authentication.",
                      "Answer-only extraction is from v1; revised URL check and direct transformer scoring may differ from v1.",
                      "Top-4 and top-12 share a top-12 inference pass; do not compare their latency fields.",
                      "Do not select parameters using holdout cases. No holdout option in this diagnostic."]}
    summary_file.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print("Metrics saved:",summary_file)
    print("Predictions saved:",predictions_file)
    print("Details saved:",details_file)


if __name__=="__main__":
    main()
