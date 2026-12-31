"""Optional local model smoke test on a NEW illustrative development case.

Run from ai-service as: python tests/live_phase9a_smoke.py [--ollama]
No dataset, holdout or historical metrics are loaded or written.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.document_extractor import extract_from_bytes
from app.pipelines.comparison_pipelines import compare_all_approaches

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ollama", action="store_true")
    args = parser.parse_args()
    complaint = (
        "I bought a Nova 40-inch television for INR 23000 under Order ID ORD-DEV900. "
        "The Nova 40-inch television had a one-year manufacturer warranty and stopped working. "
        "The seller refused a warranty repair."
    )
    docs = [
        ("new-invoice.txt", "invoice", "dev-invoice", "Order ID ORD-DEV900. Nova 40-inch television. Total paid INR 23000."),
        ("new-warranty.txt", "warranty", "dev-warranty", "Order ID ORD-DEV900. Nova 40-inch television includes a 12-month manufacturer warranty."),
        ("new-report.txt", "service_report", "dev-service", "Order ID ORD-DEV900. Inspection of Nova 40-inch television confirms power failure. Repair estimate INR 2000."),
        ("new-reply.txt", "official_email", "dev-reply", "Order ID ORD-DEV900. Seller refused warranty repair for the Nova 40-inch television."),
    ]
    chunks = []
    for name, dtype, ident, text in docs:
        chunks.extend(extract_from_bytes(name, text.encode(), dtype, document_id=ident).chunks)
    result = compare_all_approaches(complaint, chunks, run_llm=args.ollama)
    print(json.dumps({
        "fixture": "new illustrative development smoke case; not an accuracy experiment",
        "pipeline_version": result.pipeline_version,
        "gateway": result.gateway.model_dump(),
        "claim_assessments": [{"claim": item.claim.text, "verdict": item.verdict,
                              "support_score": item.support_score, "conflict_risk": item.contradiction_risk}
                             for item in result.claim_assessments],
        "citation_details": [item.model_dump() for item in result.approaches["claimguard"].citation_details],
        "warnings": result.approaches["claimguard"].warnings,
    }, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
