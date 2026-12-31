"""Phase 9C live development smoke test, using only the earlier fictional Nova case.

Run in ai-service: python tests/live_phase9c_smoke.py [--compare-sequential] [--ollama]
No held-out inputs are loaded or results written to disk.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.document_extractor import extract_from_bytes
from app.pipelines.comparison_pipelines import compare_all_approaches
from live_phase9b_smoke import COMPLAINT, RECORDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-sequential", action="store_true",
                        help="Run the same fixtures in sequential mode too.")
    parser.add_argument("--ollama", action="store_true",
                        help="Also run live LLM generations (slower).")
    args = parser.parse_args()
    docs = [
        extract_from_bytes(name, body.encode(), kind, document_id=f"development-{i+1}").chunks
        for i, (name, kind, body) in enumerate(RECORDS)
    ]
    for count, expected in [(0, "INSUFFICIENT"), (3, "PARTIAL"), (4, "SUFFICIENT"), (5, "CONTRADICTORY")]:
        chunks = [c for doc in docs[:count] for c in doc]
        modes = ["sequential", "adaptive"] if args.compare_sequential else ["adaptive"]
        for mode in modes:
            result = compare_all_approaches(COMPLAINT, chunks, run_llm=args.ollama, workflow_mode=mode)
            trace = result.agent_trace
            route = trace.routing
            expected_agents = ["claim_analysis", "evidence_retrieval", "evidence_verification"]
            if route and route.retry_attempts:
                expected_agents.append("evidence_retrieval")
                if route.reverified_claims:
                    expected_agents.append("evidence_verification")
            expected_agents.append("decision_recommendation")
            assert [s.agent for s in trace.stages] == expected_agents
            assert all(s.status == "completed" for s in trace.stages)
            assert (route is not None) == (mode == "adaptive")
            assert not route or route.retry_attempts <= 1
            print(json.dumps({
                "fixture": "Nova television; fictional development documents",
                "documents": count, "mode": mode,
                "development_target": expected, "observed": result.gateway.decision,
                "score": result.gateway.sufficiency_score,
                "architecture": result.architecture_version, "pipeline": result.pipeline_version,
                "action": result.gateway.recommended_action,
                "trace": trace.model_dump(),
                "claims": [{"id": a.claim.claim_id, "verdict": a.verdict,
                            "support": a.support_score, "risk": a.contradiction_risk}
                           for a in result.claim_assessments],
            }, indent=2))


if __name__ == "__main__":
    main()
