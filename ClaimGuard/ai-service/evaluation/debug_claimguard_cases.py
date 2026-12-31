"""Rerun selected ClaimGuard dataset cases and save full verification responses."""
import argparse
import json
from datetime import datetime
from pathlib import Path

from evaluate_claimguard import (
    PROJECT_DIR, SCRIPT_DIR, LABEL_MAP, load_data, build_chunks, post_compare
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case_ids", nargs="+", help="Case IDs to diagnose")
    p.add_argument("--cases", type=Path, default=PROJECT_DIR / "datasets" / "claimguard" / "ClaimGuard_cases_450.csv")
    p.add_argument("--evidence", type=Path, default=PROJECT_DIR / "datasets" / "claimguard" / "ClaimGuard_evidence_1350.csv")
    p.add_argument("--url", default="http://localhost:8000/api/verify/compare")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "results" / "diagnostics")
    args = p.parse_args()

    cases, by_case, _ = load_data(args.cases, args.evidence)
    lookup = {row["case_id"]: row for row in cases}
    missing = [cid for cid in args.case_ids if cid not in lookup]
    if missing:
        p.error(f"Unknown case IDs: {missing}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    for cid in args.case_ids:
        case = lookup[cid]
        expected = LABEL_MAP[case["ground_truth_sufficiency_label"]]
        record = {
            "case_id": cid,
            "expected_label": expected,
            "complaint_text": case["complaint_text"],
            "evidence": [
                {
                    "evidence_id": ev["evidence_id"],
                    "file_name": ev["file_name"],
                    "evidence_type": ev["evidence_type"],
                    "evidence_text": ev["evidence_text"],
                }
                for ev in by_case[cid]
            ],
        }
        try:
            data, latency = post_compare(
                args.url, case["complaint_text"],
                build_chunks(by_case[cid]), args.timeout, 4
            )
            record.update({"latency_ms": latency, "response": data})
            print(f"{cid}: expected={expected}, predicted={data['gateway']['decision']}")
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            print(f"{cid}: {record['error']}")
        path = args.output_dir / f"{cid}_{stamp}.json"
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
