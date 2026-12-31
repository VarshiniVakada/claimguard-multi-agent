"""Retrospective DEVELOPMENT-ONLY decision fusion using saved joint predictions.

No model calls, no API calls, no holdout access. The fusion rules were designed
after the 40 development cases were inspected. Treat these results as exploratory.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

from calibrate_averitec_gateway import DEV_IDS
from evaluate_averitec_joint import metrics, LABELS, PREDICTIONS

ROOT=Path(__file__).resolve().parent
DEFAULT_IN=ROOT/"results"/"averitec_joint"
DEFAULT_OUT=ROOT/"results"/"averitec_fusion"


def fusion(nli, grounded, strict=False):
    """Complementarity, with direct disagreement and partial-evidence review.

    Both candidate rules require a valid grounded-LLM result for fusion;
    execution errors count as errors, not improved abstentions.
    Strict: acceptance requires both models to support the claim.
    Complementary: accept one model's support if the other is insufficient.
    Both require manual review if one supports and the other contradicts.
    """
    if "ERROR" in (nli,grounded):
        return "ERROR"
    if (nli,grounded) in (("SUFFICIENT","CONTRADICTORY"),("CONTRADICTORY","SUFFICIENT")):
        return "PARTIAL"
    if "CONTRADICTORY" in (nli,grounded):
        return "CONTRADICTORY"
    if "PARTIAL" in (nli,grounded):
        return "PARTIAL"
    if nli==grounded=="SUFFICIENT":
        return "SUFFICIENT"
    if "SUFFICIENT" in (nli,grounded):
        return "PARTIAL" if strict else "SUFFICIENT"
    return "INSUFFICIENT"


def load_predictions(path):
    with path.open(encoding="utf-8-sig",newline="") as handle:
        rows=list(csv.DictReader(handle))
    if len(rows)!=40 or {r.get("case_id") for r in rows}!=DEV_IDS:
        raise ValueError("Expected the complete 40 previously inspected development cases.")
    for row in rows:
        if row.get("expected") not in LABELS:
            raise ValueError("Unexpected reference label.")
        for field in ("fixed_nli","calibrated_nli","joint_llm","quote_gate","disagreement_gate"):
            if row.get(field) not in PREDICTIONS:
                raise ValueError(f"Unrecognized {field} for {row['case_id']}")
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions",type=Path,help="joint_development_*_predictions.csv; defaults to newest")
    p.add_argument("--output-dir",type=Path,default=DEFAULT_OUT)
    args=p.parse_args()
    candidates=sorted(DEFAULT_IN.glob("joint_development_*_predictions.csv"),key=lambda x:x.stat().st_mtime,reverse=True)
    source=args.predictions or (candidates[0] if candidates else None)
    if source is None:
        p.error("No joint development predictions found. Run the full 40-case joint evaluation first.")
    try:
        rows=load_predictions(source)
    except (OSError,ValueError,KeyError) as exc:
        p.error(str(exc))
    for r in rows:
        r["complementary_fusion"]=fusion(r["calibrated_nli"],r["quote_gate"])
        r["strict_consensus_fusion"]=fusion(r["calibrated_nli"],r["quote_gate"],strict=True)
    variants=("fixed_nli","calibrated_nli","joint_llm","quote_gate","disagreement_gate",
              "complementary_fusion","strict_consensus_fusion")
    summaries={v:metrics(rows,v) for v in variants}
    print("Loaded:",source)
    print("40 development cases, retrospective fusion rules. No inference or holdout access.")
    for v,s in summaries.items():
        print(f"{v}: accuracy={s['accuracy']:.2%}; macro F1={s['macro_f1']:.2%}; unsafe={s['unsafe_count']}/{s['unsafe_denominator_completed']}; failed={s['failed']}")
    print("Complementary fusion confusion:",json.dumps(summaries["complementary_fusion"]["confusion"]))
    print("Strict consensus fusion confusion:",json.dumps(summaries["strict_consensus_fusion"]["confusion"]))
    args.output_dir.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    csv_path=args.output_dir/f"fusion_development_{stamp}_predictions.csv"
    json_path=args.output_dir/f"fusion_development_{stamp}_metrics.json"
    with csv_path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    summary={"experiment":"Retrospective decision fusion, supplied annotated evidence",
             "source_predictions":str(source),"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
             "development_ids":sorted(DEV_IDS),"variants":summaries,
             "notes":["All results use already inspected development cases, not unseen evaluation.",
                      "Complementary fusion allows unilateral support if the other model reports INSUFFICIENT; this can accept unsupported or contradictory claims.",
                      "Strict consensus requires both models to support a claim; it may increase abstention.",
                      "Both policies combine calibrated NLI and quote-validated LLM decisions; quote validation does not establish truth.",
                      "Record the selected primary policy before accessing holdout data.",
                      "No production ClaimGuard edits and no model/API calls."]}
    json_path.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("Metrics saved:",json_path)
    print("Predictions saved:",csv_path)

if __name__=="__main__":
    main()
