"""Adaptive orchestration regression tests using new development fixtures only."""
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app.agents.evidence_verification_agent import EvidenceVerificationAgent
from app.main import app
from app.models.schemas import ExtractedClaim, ClaimAssessment
from app.orchestration.agent_orchestrator import AgentExecutionError
from app.orchestration.contracts import (
    ClaimEvidence, EvidenceRetrievalOutput, EvidenceVerificationOutput, ReviewFindings,
)
from app.orchestration.routing_policy import plan_retry, novel_rows, merge_verification
from app.pipelines.comparison_pipelines import compare_all_approaches
from app.services.claim_extractor import extract_claims
from app.services.sufficiency_gateway import evaluate_evidence_sufficiency
from test_phase9b import chunk, evidence, orchestrator, DEFECT, WARRANTY, REJECTION, ENTAIL, CONFLICT, NEUTRAL, NAMES

RETRY_NAMES = NAMES[:3] + NAMES[1:3] + NAMES[3:]
NEUTRAL_TEXT = "The warranty document lists a customer service telephone number."


def fixture():
    defect = chunk("The television malfunctioned.", "service_report", "defect")
    neutral = chunk(NEUTRAL_TEXT, "warranty", "neutral")
    support = chunk("Manufacturer warranty is valid.", "warranty", "support")
    return defect, neutral, support


def nli_for(labels):
    return lambda pairs: [labels.get(premise, NEUTRAL) for premise, _ in pairs]


class RoutingTests(unittest.TestCase):
    def execute_case(self, complaint, chunks, initial, retry, labels, *, total=None, top_k=1):
        total = len(chunks) if total is None else total
        basic = Mock(return_value=(initial, total))
        sentence = Mock(side_effect=[(initial, total), (retry, total)])
        flow = orchestrator(basic, sentence)
        with patch("app.services.sufficiency_gateway.predict_nli_batch", side_effect=nli_for(labels)) as nli, \
             patch("app.agents.evidence_verification_agent.find_review_findings", return_value=([], [], [])) as review, \
             patch.object(flow.decision, "execute", wraps=flow.decision.execute) as decision:
            result = flow.run(complaint, chunks, top_k, False, adaptive=True)
        basic.assert_called_once()
        decision.assert_called_once()
        if result.analysis.claims:
            review.assert_called_once()
        self.assertLessEqual(sentence.call_count, 2)
        return result, sentence, nli

    def test_recovers_gap_only_and_matches_union_scoring(self):
        a, b, c = fixture()
        initial = [[evidence(a)], [evidence(b)]]
        retry = [[evidence(b), evidence(c)]]
        labels = {a.text: ENTAIL, c.text: ENTAIL}
        result, search, nli = self.execute_case(DEFECT+" "+WARRANTY, [a,b,c], initial, retry, labels)
        self.assertEqual(result.decision.gateway.decision, "SUFFICIENT")
        self.assertEqual([s.agent for s in result.trace.stages], RETRY_NAMES)
        self.assertEqual(result.trace.routing.stop_reason, "retry_completed")
        self.assertEqual(result.trace.routing.retry_attempts, 1)
        self.assertEqual(result.trace.routing.target_claim_ids, [result.analysis.claims[1].claim_id])
        self.assertEqual(result.trace.routing.new_spans, 1)
        self.assertEqual(result.trace.routing.remaining_support_gaps, 0)
        self.assertEqual(search.call_args_list[1].kwargs["claims"], [result.analysis.claims[1].text])
        self.assertEqual(search.call_args_list[1].kwargs["top_k"], 9)
        self.assertEqual(nli.call_count, 2)
        self.assertEqual(nli.call_args_list[1].args[0], [(c.text, result.analysis.claims[1].text)])
        self.assertEqual(result.retrieval.basic_unique, [evidence(a), evidence(b)])
        with patch("app.services.sufficiency_gateway.predict_nli_batch", side_effect=nli_for(labels)):
            assessments, gate = evaluate_evidence_sufficiency(
                result.analysis.claims, [[evidence(a)], [evidence(b), evidence(c)]],
                [x.document_type for x in [a,b,c]])
        self.assertEqual(result.verification.assessments, assessments)
        self.assertEqual(result.decision.gateway, gate)
        self.assertIn(c.text, [x.matched_text for x in result.decision.recommendation.citation_details])

    def test_no_evidence_abstains_without_retry(self):
        result = orchestrator().run(DEFECT, [], 4, False, adaptive=True)
        self.assertEqual(result.decision.gateway.decision, "INSUFFICIENT")
        self.assertEqual(result.trace.routing.stop_reason, "no_evidence")
        self.assertEqual(result.trace.routing.retry_attempts, 0)
        self.assertEqual([s.agent for s in result.trace.stages], NAMES)

    def test_request_only_is_not_retried(self):
        result = orchestrator().run("I request a replacement.", [], 4, False, adaptive=True)
        self.assertEqual(result.trace.routing.stop_reason, "no_factual_claims")
        self.assertEqual(result.decision.gateway.decision, "INSUFFICIENT")

    def test_all_supported_skips_retry_even_with_unexamined_spans(self):
        a,b,c = fixture()
        result, search, _ = self.execute_case(DEFECT,[a,b,c],[[evidence(a)]],[],{a.text:ENTAIL})
        self.assertEqual(result.trace.routing.stop_reason,"all_claims_supported")
        search.assert_called_once()

    def test_existing_contradiction_skips_retry_for_other_gaps(self):
        a,b,c = fixture()
        denial = chunk("The TV warranty expired.","warranty","denial")
        result, search, _ = self.execute_case(WARRANTY+" "+REJECTION,[a,b,c,denial],
            [[evidence(denial)], []], [], {denial.text:CONFLICT})
        self.assertEqual(result.decision.gateway.decision,"CONTRADICTORY")
        self.assertEqual(result.trace.routing.stop_reason,"conflict_detected")
        self.assertEqual(result.trace.routing.initial_support_gaps,1)
        search.assert_called_once()

    def test_existing_document_conflict_routes_directly_to_review(self):
        a = chunk("Order ID ORD-777. Order record. Amount paid: INR 23000.", "invoice", "invoice")
        b = chunk("Order ID ORD-777. Amount paid: INR 19000.", "bank_statement", "bank")
        basic = Mock(return_value=([[]],2))
        full = Mock(return_value=([[]],2))
        result = orchestrator(basic,full).run("The TV stopped working for Order ID ORD-777.",[a,b],1,False,adaptive=True)
        self.assertEqual(result.trace.routing.stop_reason,"conflict_detected")
        self.assertEqual(result.decision.gateway.recommended_action,"ESCALATE_MANUAL_REVIEW")
        full.assert_called_once()
        self.assertTrue(result.verification.review.reasons)

    def test_review_notes_do_not_turn_into_contradiction(self):
        a,b,c = fixture()
        basic = Mock(return_value=([[evidence(b)]],3))
        full = Mock(return_value=([[evidence(b)]],3))
        with patch("app.agents.evidence_verification_agent.find_review_findings",
                   return_value=([],["Records need clarification"],[])), \
             patch("app.services.sufficiency_gateway.predict_nli_batch",side_effect=nli_for({})):
            result = orchestrator(basic,full).run(WARRANTY,[a,b,c],1,False,adaptive=True)
        self.assertEqual(result.trace.routing.stop_reason,"record_review_required")
        self.assertNotEqual(result.decision.gateway.decision,"CONTRADICTORY")
        full.assert_called_once()

    def test_exhausted_pool_avoids_reembedding(self):
        _,b,_=fixture()
        result, search, _=self.execute_case(WARRANTY,[b],[[evidence(b)]],[],{})
        self.assertEqual(result.trace.routing.stop_reason,"search_exhausted")
        search.assert_called_once()

    def test_at_max_top_k_does_not_retry(self):
        _,b,c=fixture()
        result, search, _=self.execute_case(WARRANTY,[b,c],[[evidence(b)]],[],{},top_k=20)
        self.assertEqual(result.trace.routing.stop_reason,"search_exhausted")
        search.assert_called_once()

    def test_duplicate_only_retry_skips_second_verification(self):
        _,b,c=fixture()
        duplicate=evidence(b).model_copy(update={"chunk_id":"different-id"})
        result, search, nli=self.execute_case(WARRANTY,[b,c],[[evidence(b)]],[[duplicate]],{})
        self.assertEqual(result.trace.routing.stop_reason,"retry_no_new_spans")
        self.assertEqual(result.trace.routing.new_spans,0)
        self.assertEqual(result.trace.routing.reverified_claims,0)
        self.assertEqual([s.agent for s in result.trace.stages],NAMES[:3]+["evidence_retrieval"]+NAMES[3:])
        self.assertEqual(nli.call_count,1)
        self.assertEqual(search.call_count,2)

    def test_neutral_novel_evidence_stops_at_budget(self):
        _,b,c=fixture()
        result, search, _=self.execute_case(WARRANTY,[b,c],[[evidence(b)]],[[evidence(b),evidence(c)]],{})
        self.assertEqual(result.trace.routing.stop_reason,"retry_budget_exhausted")
        self.assertEqual(result.trace.routing.remaining_support_gaps,1)
        self.assertEqual(result.decision.gateway.decision,"INSUFFICIENT")
        self.assertEqual(search.call_count,2)

    def test_novel_conflict_is_not_hidden(self):
        _,b,_=fixture()
        denial=chunk("The TV warranty expired.","warranty","denial")
        result, _, _=self.execute_case(WARRANTY,[b,denial],[[evidence(b)]],
            [[evidence(b),evidence(denial)]],{denial.text:CONFLICT})
        self.assertEqual(result.trace.routing.stop_reason,"retry_conflict_detected")
        self.assertEqual(result.decision.gateway.decision,"CONTRADICTORY")
        self.assertEqual(result.decision.gateway.recommended_action,"ESCALATE_MANUAL_REVIEW")
        self.assertIn(denial.text,[x.matched_text for x in result.decision.recommendation.citation_details if x.role=="conflict"])

    def test_union_keeps_partial_support_with_new_conflict(self):
        claim=extract_claims(WARRANTY)[0]
        a,b=ClaimAssessment(claim=claim,verdict="PARTIALLY_SUPPORTED",support_score=.3,
            contradiction_risk=.1,best_reliability=.7),ClaimAssessment(claim=claim,verdict="CONTRADICTED",
            support_score=0,contradiction_risk=.8,best_reliability=0)
        first=EvidenceVerificationOutput(assessments=[a],conflicts=["first"],review=ReviewFindings())
        second=EvidenceVerificationOutput(assessments=[b],conflicts=["second"],review=ReviewFindings())
        merged=merge_verification(first,second,[ClaimEvidence(claim_id=claim.claim_id,evidence=[])])
        self.assertEqual(merged.assessments[0].support_score,.3)
        self.assertEqual(merged.assessments[0].verdict,"CONTRADICTED")
        self.assertEqual(merged.conflicts,["first","second"])

    def test_target_and_span_budget_caps(self):
        claims=[ExtractedClaim(claim_id=f"claim_{i+1}",text=f"Unresolved claim {i}") for i in range(15)]
        initial=EvidenceRetrievalOutput(per_claim=[ClaimEvidence(claim_id=c.claim_id,evidence=[]) for c in claims],
            basic_unique=[],total_indexed_chunks=100)
        verified=EvidenceVerificationOutput(assessments=[ClaimAssessment(claim=c,verdict="UNSUPPORTED",
            support_score=0,contradiction_risk=0,best_reliability=0) for c in claims],conflicts=[],review=ReviewFindings())
        plan=plan_retry(claims,initial,verified,True,16)
        self.assertEqual(len(plan.targets),10)
        self.assertEqual(plan.top_k,20)
        extra=[evidence(chunk(f"Novel source text {i}",ident=str(i))) for i in range(20)]
        retry=EvidenceRetrievalOutput(per_claim=[ClaimEvidence(claim_id=c.claim_id,evidence=extra) for c in plan.targets],
                                     basic_unique=[],total_indexed_chunks=100)
        rows=novel_rows(initial,retry,plan.targets)
        self.assertEqual(sum(len(r.evidence) for r in rows),80)

    def test_retry_corpus_mismatch_fails_closed(self):
        _,b,c=fixture()
        basic=Mock(return_value=([[evidence(b)]],2))
        full=Mock(side_effect=[([[evidence(b)]],2),([[evidence(c)]],99)])
        flow=orchestrator(basic,full)
        with patch("app.services.sufficiency_gateway.predict_nli_batch",side_effect=nli_for({})), \
             patch.object(flow.decision,"execute") as decision, self.assertRaises(AgentExecutionError) as exc:
            flow.run(WARRANTY,[b,c],1,False,adaptive=True)
        self.assertEqual(exc.exception.agent,"evidence_retrieval")
        self.assertEqual(exc.exception.stages[-1].status,"failed")
        decision.assert_not_called()

    def test_retry_inference_error_is_not_a_missing_evidence_result(self):
        _,b,c=fixture()
        flow=orchestrator(Mock(return_value=([[evidence(b)]],2)),
                          Mock(side_effect=[([[evidence(b)]],2),([[evidence(c)]],2)]))
        with patch("app.services.sufficiency_gateway.predict_nli_batch",side_effect=[[NEUTRAL],RuntimeError("private text")]), \
             patch.object(flow.decision,"execute") as decision, self.assertRaises(AgentExecutionError) as exc:
            flow.run(WARRANTY,[b,c],1,False,adaptive=True)
        self.assertEqual(exc.exception.agent,"evidence_verification")
        self.assertNotIn("private text",str(exc.exception))
        decision.assert_not_called()

    def test_concurrent_adaptive_runs_are_isolated(self):
        flow=orchestrator()
        with ThreadPoolExecutor(max_workers=2) as executor:
            results=list(executor.map(lambda text:flow.run(text,[],4,False,adaptive=True),[DEFECT,WARRANTY]))
        self.assertNotEqual(results[0].trace.run_id,results[1].trace.run_id)
        self.assertTrue(all(r.trace.routing.retry_attempts==0 for r in results))
        self.assertIsNot(results[0].trace.routing,results[1].trace.routing)

    def test_adaptive_and_sequential_comparator_keep_baselines_frozen(self):
        a,b,c=fixture()
        complaint=DEFECT+" "+WARRANTY
        initial=[[evidence(a)],[evidence(b)]]
        calls=[]
        def llm(prompt,**kwargs):
            calls.append(prompt)
            if "allowed_recommendations" in prompt:
                return (json.dumps({"recommendation_id":next(iter(json.loads(prompt)["allowed_recommendations"]))}),1,True,"")
            return ("Baseline response",1,True,"")
        with patch("app.pipelines.comparison_pipelines.retrieve_evidence_for_claims",return_value=(initial,3)) as basic, \
             patch("app.pipelines.comparison_pipelines.retrieve_sentence_evidence_for_claims",
                   side_effect=[(initial,3),(initial,3),([[evidence(b),evidence(c)]],3)]), \
             patch("app.services.sufficiency_gateway.predict_nli_batch",side_effect=nli_for({a.text:ENTAIL,c.text:ENTAIL})), \
             patch("app.pipelines.comparison_pipelines.generate_with_ollama",side_effect=llm):
            seq=compare_all_approaches(complaint,[a,b,c],top_k=1)
            ada=compare_all_approaches(complaint,[a,b,c],top_k=1,workflow_mode="adaptive")
        self.assertEqual(seq.architecture_version,"phase-9b-v1")
        self.assertEqual(ada.architecture_version,"phase-9c-v1")
        self.assertEqual(seq.gateway.decision,"INSUFFICIENT")
        self.assertEqual(ada.gateway.decision,"SUFFICIENT")
        self.assertEqual(basic.call_count,2)
        self.assertEqual(len(calls),6) # exactly one full generation and two baselines each
        self.assertEqual(calls[1:3],calls[4:6]) # baseline prompts are byte-identical
        self.assertEqual(seq.approaches["basic_rag"].citations,ada.approaches["basic_rag"].citations)

    def test_api_defaults_adaptive_and_explicit_sequential_is_available(self):
        key="phase9c-offline-test-key-never-use-in-production"
        headers={"X-ClaimGuard-Service-Key":key}
        payload={"complaint_text":DEFECT,"run_llm":False,"chunks":[]}
        with patch("app.security.AI_SERVICE_KEY",key):
            client=TestClient(app)
            self.assertEqual(client.post("/api/verify/compare",json=payload).status_code,401)
            adaptive=client.post("/api/verify/compare",headers=headers,json=payload).json()
            sequential=client.post("/api/verify/compare",headers=headers,json={**payload,"workflow_mode":"sequential"}).json()
            bad=client.post("/api/verify/compare",headers=headers,json={**payload,"workflow_mode":"unknown"})
        self.assertEqual(adaptive["architecture_version"],"phase-9c-v1")
        self.assertEqual(adaptive["agent_trace"]["routing"]["stop_reason"],"no_evidence")
        self.assertEqual(sequential["architecture_version"],"phase-9b-v1")
        self.assertIsNone(sequential["agent_trace"]["routing"])
        self.assertEqual(adaptive["gateway"],sequential["gateway"])
        self.assertEqual(bad.status_code,422)


if __name__ == "__main__":
    unittest.main()
