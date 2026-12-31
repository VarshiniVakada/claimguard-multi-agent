"""Offline threshold development experiment on the 40 previously inspected cases.
Reads saved DeBERTa answer-only top-4 ablation evidence; never calls the models.
Does not change ClaimGuard production files or read the holdout.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random

DEV_IDS = frozenset('AVD-0301 AVD-0451 AVD-0145 AVD-0294 AVD-0481 AVD-0149 AVD-0362 AVD-0441 AVD-0364 AVD-0283 AVD-0267 AVD-0184 AVD-0062 AVD-0208 AVD-0480 AVD-0311 AVD-0224 AVD-0289 AVD-0193 AVD-0354 AVD-0143 AVD-0012 AVD-0370 AVD-0469 AVD-0230 AVD-0059 AVD-0284 AVD-0496 AVD-0016 AVD-0048 AVD-0327 AVD-0154 AVD-0405 AVD-0054 AVD-0210 AVD-0218 AVD-0443 AVD-0264 AVD-0458 AVD-0209'.split())
LABELS = ("SUFFICIENT", "INSUFFICIENT", "CONTRADICTORY")
PREDICTIONS = LABELS + ("PARTIAL",)
GRID = (0.55,0.65,0.75,0.80,0.90)
BASE = (0.80,0.80)
ROOT = Path(__file__).resolve().parent
DEFAULT_DIR = ROOT/"results"/"averitec_ablation"


def decide(evidence, support_threshold, contradiction_threshold):
    supp = any(e["traceable"] and e["entailment"] >= support_threshold
               and e["entailment"] > e["contradiction"] for e in evidence)
    opp = any(e["traceable"] and e["contradiction"] >= contradiction_threshold
              and e["contradiction"] > e["entailment"] for e in evidence)
    unattributed_opp = any(not e["traceable"] and e["contradiction"] >= contradiction_threshold
                           and e["contradiction"] > e["entailment"] for e in evidence)
    if opp:
        return "CONTRADICTORY"
    if supp and unattributed_opp:
        return "PARTIAL"
    return "SUFFICIENT" if supp else "INSUFFICIENT"


def score_pairs(pairs):
    confusion={g:{p:0 for p in PREDICTIONS} for g in LABELS}
    for gold,pred in pairs:
        confusion[gold][pred]+=1
    n=len(pairs)
    correct=sum(confusion[g][g] for g in LABELS)
    unsafe=sum(confusion[g]["SUFFICIENT"] for g in LABELS if g!="SUFFICIENT")
    negative=sum(sum(confusion[g].values()) for g in LABELS if g!="SUFFICIENT")
    per_class={}
    for g in LABELS:
        tp=confusion[g][g]
        actual=sum(confusion[g].values())
        predicted=sum(confusion[x][g] for x in LABELS)
        precision=tp/predicted if predicted else 0.0
        recall=tp/actual if actual else 0.0
        per_class[g]={"precision":precision,"recall":recall,
                      "f1":2*precision*recall/(precision+recall) if precision+recall else 0.0,
                      "gold_count":actual}
    return {"cases":n,"correct":correct,"accuracy":correct/n,
            "macro_f1":sum(x["f1"] for x in per_class.values())/3,
            "unsafe_count":unsafe,"unsafe_denominator":negative,
            "unsafe_acceptance_rate":unsafe/negative if negative else None,
            "prediction_counts":dict(Counter(pred for _,pred in pairs)),
            "per_class":per_class,"confusion":confusion}


def evaluate(rows, config):
    return score_pairs([(r["expected"],decide(r["evidence"],*config)) for r in rows])


def choose(rows):
    # Safety constraint: no unsafe acceptance on this small development subset.
    # Maximize macro F1, then accuracy, then favor the prior threshold pair.
    eligible=[]
    for s in GRID:
        for c in GRID:
            config=(s,c)
            res=evaluate(rows,config)
            if res["unsafe_count"]==0:
                key=(res["macro_f1"],res["accuracy"],-abs(s-.8)-abs(c-.8),s,c)
                eligible.append((key,config,res))
    if not eligible:
        raise RuntimeError("No threshold pair met the predefined zero observed unsafe acceptance constraint.")
    return max(eligible,key=lambda x:x[0])[1:]


def load(path):
    rows=[]
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r=json.loads(line)
        if r.get("model")!="deberta" or r.get("format")!="answer":
            continue
        if r.get("error"):
            raise ValueError(f"Invalid NLI result for {r['case_id']}: {r['error']}")
        if r["expected"] not in LABELS:
            raise ValueError("Unexpected expected label")
        ev=r["evidence"][:4]
        for e in ev:
            for k in ("entailment","contradiction","neutral"):
                if not math.isfinite(float(e[k])) or not 0<=float(e[k])<=1:
                    raise ValueError("Invalid NLI probability")
                e[k]=float(e[k])
            if not isinstance(e["traceable"],bool):
                raise ValueError("Invalid traceability flag")
        if decide(ev,*BASE)!=r["decisions"]["4"]:
            raise ValueError(f"Baseline reconstruction failed for {r['case_id']}")
        rows.append({"case_id":r["case_id"],"expected":r["expected"],"evidence":ev})
    if len(rows)!=40 or {r["case_id"] for r in rows}!=DEV_IDS:
        raise ValueError("Input must contain exactly the 40 known development IDs, NOT pilot or holdout cases.")
    if Counter(r["expected"] for r in rows)!=Counter({"SUFFICIENT":10,"INSUFFICIENT":10,"CONTRADICTORY":20}):
        raise ValueError("Unexpected development label distribution.")
    return sorted(rows,key=lambda r:r["case_id"])


def dev_cv(rows):
    # Stratified four-fold development check. The candidate family/model have
    # already been selected using these data, so this is not an independent test.
    folds=[[] for _ in range(4)]
    rng=random.Random(2027)
    by_label=defaultdict(list)
    for r in rows:
        by_label[r["expected"]].append(r)
    for label in LABELS:
        group=by_label[label]
        rng.shuffle(group)
        for i,r in enumerate(group):
            folds[i%4].append(r)
    pairs=[]
    fold_summaries=[]
    for i,test in enumerate(folds):
        train=[r for j,f in enumerate(folds) if j!=i for r in f]
        config,_=choose(train)
        fold_pairs=[(r["expected"],decide(r["evidence"],*config)) for r in test]
        pairs.extend(fold_pairs)
        fold_summaries.append({"fold":i+1,"support_threshold":config[0],
                               "contradiction_threshold":config[1],
                               "test_cases":len(test),"metrics":score_pairs(fold_pairs)})
    return {"folds":fold_summaries,"pooled":score_pairs(pairs)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--details",type=Path,help="ablation_development_*_details.jsonl; default newest")
    p.add_argument("--output-dir",type=Path,default=DEFAULT_DIR/"calibration")
    args=p.parse_args()
    candidates=sorted(DEFAULT_DIR.glob("ablation_development_*_details.jsonl"),key=lambda x:x.stat().st_mtime,reverse=True)
    source=args.details or (candidates[0] if candidates else None)
    if source is None:
        p.error("No saved development ablation details. Run the 40-case ablation first.")
    try:
        rows=load(source)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        p.error(str(exc))
    base=evaluate(rows,BASE)
    best,selected=choose(rows)
    cv=dev_cv(rows)
    majority=score_pairs([(r["expected"],"CONTRADICTORY") for r in rows])
    print("Loaded:",source)
    print("40 previously inspected development cases. No inference or holdout use.")
    print("Baseline support=0.80 contradiction=0.80")
    def show(label,res):
        print(f"{label}: accuracy={res['accuracy']:.2%}; macro F1={res['macro_f1']:.2%}; unsafe={res['unsafe_count']}/{res['unsafe_denominator']}")
    show("Majority-class baseline",majority)
    show("Fixed threshold baseline",base)
    show("Best development thresholds",selected)
    print(f"Selected support={best[0]:.2f} contradiction={best[1]:.2f}")
    show("Four-fold development estimate",cv["pooled"])
    print("Confusion before:",json.dumps(base["confusion"]))
    print("Confusion after:",json.dumps(selected["confusion"]))
    print("This is not a holdout result. Zero observed unsafe cases is not a safety guarantee.")
    args.output_dir.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest=args.output_dir/f"threshold_calibration_{stamp}.json"
    csv_path=args.output_dir/f"threshold_grid_{stamp}.csv"
    with csv_path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["support_threshold","contradiction_threshold","accuracy","macro_f1","unsafe_count","unsafe_denominator","unsafe_acceptance_rate"])
        w.writeheader()
        for s in GRID:
            for c in GRID:
                res=evaluate(rows,(s,c))
                w.writerow(dict(support_threshold=s,contradiction_threshold=c,
                                **{k:res[k] for k in ("accuracy","macro_f1","unsafe_count","unsafe_denominator","unsafe_acceptance_rate")}))
    out={"source_details":str(source),"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
         "model":"deberta","format":"answer","top_k":4,"development_ids":sorted(DEV_IDS),
         "threshold_grid":GRID,"selection_rule":"zero observed unsafe acceptance; maximize macro F1, then accuracy; tie toward prior thresholds",
         "baseline_thresholds":{"support":.8,"contradiction":.8},"baseline":base,"majority_baseline":majority,
         "selected_thresholds":{"support":best[0],"contradiction":best[1]},"selected_development_metrics":selected,
         "four_fold_development_check":cv,
         "notes":["All 40 cases previously inspected; the selected model was chosen on these cases.",
                  "The four-fold result is a stability check, not independent evidence.",
                  "No consumer Gateway changes, no holdout access, no actual model calls."]}
    dest.write_text(json.dumps(out,indent=2),encoding="utf-8")
    print("Calibration saved:",dest)
    print("Threshold grid saved:",csv_path)

if __name__=="__main__":
    main()
