"""Repeat the earlier NOVA illustrative case; requires local live models.

Run from ai-service: python tests/live_phase9b_smoke.py [--ollama]
Reports targets and observations without modifying any research data.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.document_extractor import extract_from_bytes
from app.pipelines.comparison_pipelines import compare_all_approaches

COMPLAINT = ("I bought a Nova 40-inch television for INR 23000 under Order ID ORD-DEV900. "
             "The Nova 40-inch television had a one-year manufacturer warranty and stopped working. "
             "The seller refused a warranty repair.")
RECORDS = [('01_invoice.txt',
  'invoice',
  'SYNTHETIC TEST FIXTURE - NOT A REAL INVOICE\n'
  'Merchant: Nova Demo Electronics\n'
  'Order ID ORD-DEV900.\n'
  'Purchase date: 1 December 2026.\n'
  'The customer bought a Nova 40-inch television for INR 23000 under Order ID ORD-DEV900.\n'
  'Total paid INR 23000.\n'
  'Payment status: Paid.\n'),
 ('02_warranty.txt',
  'warranty',
  'SYNTHETIC TEST FIXTURE - NOT A REAL WARRANTY\n'
  'Order ID ORD-DEV900.\n'
  'The Nova 40-inch television had a one-year manufacturer warranty.\n'
  'Warranty start date: 1 December 2026.\n'
  'Warranty duration: 12 months.\n'),
 ('03_service_report.txt',
  'service_report',
  'SYNTHETIC TEST FIXTURE - NOT A REAL SERVICE REPORT\n'
  'Order ID ORD-DEV900.\n'
  'Inspection date: 20 December 2026.\n'
  'The Nova 40-inch television stopped working.\n'
  'Inspection confirmed a power failure. The television does not turn on.\n'
  'Repair estimate INR 2000.\n'),
 ('04_seller_reply.txt',
  'official_email',
  'SYNTHETIC TEST FIXTURE - NOT A REAL SELLER EMAIL\n'
  'Merchant: Nova Demo Electronics\n'
  'Order ID ORD-DEV900.\n'
  'Reply date: 22 December 2026.\n'
  'The seller refused a warranty repair for the Nova 40-inch television.\n'
  'The repair request was denied.\n'),
 ('05_conflicting_warranty_optional.txt',
  'warranty',
  'SYNTHETIC TEST FIXTURE - INTENTIONAL NEGATIVE TEST ONLY\n'
  'Order ID ORD-DEV900.\n'
  'The Nova 40-inch television did not have a manufacturer warranty.\n'
  'The product did not include any manufacturer warranty at purchase.\n')]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama", action="store_true", help="Also run the three comparison generations")
    args = parser.parse_args()
    docs = []
    for i, (name, document_type, body) in enumerate(RECORDS):
        docs.append(extract_from_bytes(name, body.encode(), document_type,
                                       document_id=f"development-{i+1}").chunks)
    for count, target in [(0, "INSUFFICIENT"), (3, "PARTIAL"), (4, "SUFFICIENT"), (5, "CONTRADICTORY")]:
        result = compare_all_approaches(COMPLAINT, [c for doc in docs[:count] for c in doc],
                                        run_llm=args.ollama)
        stages = result.agent_trace.stages
        assert [s.agent for s in stages] == [
            "claim_analysis", "evidence_retrieval", "evidence_verification", "decision_recommendation",
        ]
        assert all(s.status == "completed" for s in stages)
        print(json.dumps({
            "development_fixture": "Nova television; fictional documents",
            "document_count": count, "target": target,
            "observed": result.gateway.decision, "score": result.gateway.sufficiency_score,
            "pipeline_version": result.pipeline_version,
            "architecture_version": result.architecture_version,
            "agent_trace": result.agent_trace.model_dump(),
            "claim_assessments": [{"claim": a.claim.text, "verdict": a.verdict,
                                   "support": a.support_score, "conflict": a.contradiction_risk}
                                  for a in result.claim_assessments],
            "warnings": result.approaches["claimguard"].warnings,
        }, indent=2))


if __name__ == "__main__":
    main()
