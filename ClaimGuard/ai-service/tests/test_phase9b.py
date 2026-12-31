"""Development-only agent contract and integration tests, no held-out data."""
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.agents.claim_analysis_agent import ClaimAnalysisAgent
from app.agents.evidence_retrieval_agent import EvidenceRetrievalAgent
from app.agents.evidence_verification_agent import EvidenceVerificationAgent
from app.agents.decision_recommendation_agent import DecisionRecommendationAgent
from app.main import app
from app.models.schemas import TextChunk, RetrievedEvidence
from app.orchestration.agent_orchestrator import AgentOrchestrator, AgentExecutionError
from app.orchestration.contracts import (
    ClaimAnalysisInput, ClaimEvidence, EvidenceRetrievalInput, EvidenceVerificationInput,
)
from app.pipelines.comparison_pipelines import (
    compare_all_approaches, run_claimguard_approach, _citation_label,
)
from app.services.claim_extractor import extract_claims
from app.services.sufficiency_gateway import evaluate_evidence_sufficiency

NAMES = ["claim_analysis", "evidence_retrieval", "evidence_verification", "decision_recommendation"]
ENTAIL = {"label": "entailment", "entailment": .98, "contradiction": .01, "neutral": .01}
CONFLICT = {"label": "contradiction", "entailment": .01, "contradiction": .98, "neutral": .01}
NEUTRAL = {"label": "neutral", "entailment": .01, "contradiction": .01, "neutral": .98}
WARRANTY = "The TV has a valid warranty."
DEFECT = "The TV stopped working."
REJECTION = "The seller denied repair."


def chunk(text, kind="service_report", ident="testdoc"):
    return TextChunk(chunk_id=ident+"_chunk", document_id=ident, text=text,
                     source_name=ident+".txt", document_type=kind, page_number=1,
                     char_count=len(text), word_count=len(text.split()))


def evidence(c):
    return RetrievedEvidence(chunk_id=c.chunk_id+"_span", document_id=c.document_id,
                             parent_chunk_id=c.chunk_id, source_name=c.source_name,
                             document_type=c.document_type, text=c.text, page_number=c.page_number,
                             similarity_score=.94, rank=1)


def orchestrator(basic=None, sentence=None):
    return AgentOrchestrator(
        ClaimAnalysisAgent(),
        EvidenceRetrievalAgent(basic, sentence)
        if basic is not None and sentence is not None else EvidenceRetrievalAgent(),
        EvidenceVerificationAgent(),
        DecisionRecommendationAgent(run_claimguard_approach, _citation_label),
    )


class AgentContractTests(unittest.TestCase):
    def test_exactly_four_agents_with_defined_contracts(self):
        flow = orchestrator()
        self.assertEqual([a.name for a in flow.agents], NAMES)
        for agent in flow.agents:
            self.assertTrue(agent.objective and agent.tools)
            self.assertTrue(agent.input_model and agent.output_model)

    def test_analysis_uses_atomic_claims_not_requests(self):
        result = ClaimAnalysisAgent().run(ClaimAnalysisInput(
            complaint_text="The Nova TV had a one-year warranty and stopped working. I request a replacement.",
        ))
        self.assertEqual([c.claim_type for c in result.claims], ["warranty", "defect"])
        self.assertIn("Nova TV", result.claims[1].text)

    def test_contract_rejects_wrong_agent_input(self):
        with self.assertRaises(TypeError):
            ClaimAnalysisAgent().run({"complaint_text": DEFECT})

    def test_contract_rejects_wrong_agent_output(self):
        with patch.object(ClaimAnalysisAgent, "execute", return_value={}):
            with self.assertRaises(TypeError):
                ClaimAnalysisAgent().run(ClaimAnalysisInput(complaint_text=DEFECT))

    def test_misaligned_claim_identity_rejected(self):
        claims = extract_claims(WARRANTY + " " + DEFECT)
        with self.assertRaises(ValidationError):
            EvidenceVerificationInput(complaint_text=WARRANTY + " " + DEFECT,
                claims=claims, retrieved=[ClaimEvidence(claim_id=c.claim_id, evidence=[])
                    for c in reversed(claims)], chunks=[])

    def test_retrieval_preserves_distinct_baseline_and_full_inputs(self):
        claims = extract_claims(DEFECT)
        c = chunk("The television malfunctioned.")
        basic_item = evidence(chunk("Basic chunk text.", ident="basic"))
        full_item = evidence(c)
        basic = Mock(return_value=([[basic_item]], 1))
        sentence = Mock(return_value=([[full_item]], 2))
        output = EvidenceRetrievalAgent(basic, sentence).run(EvidenceRetrievalInput(
            claims=claims, chunks=[c], top_k=4))
        basic.assert_called_once_with(claims=[claims[0].text], chunks=[c], top_k=4)
        sentence.assert_called_once_with(claims=[claims[0].text], chunks=[c], top_k=4)
        self.assertEqual(output.per_claim[0].claim_id, claims[0].claim_id)
        self.assertEqual(output.per_claim[0].evidence[0].document_id, "testdoc")
        self.assertEqual(output.basic_unique, [basic_item])
        self.assertEqual(output.total_indexed_chunks, 2)

    def test_retrieval_does_not_silently_drop_claims(self):
        flow = orchestrator(Mock(return_value=([[]], 0)), Mock(return_value=([], 0)))
        with self.assertRaises(AgentExecutionError) as exc:
            flow.run(DEFECT, [], 4, False)
        self.assertEqual(exc.exception.agent, "evidence_retrieval")
        self.assertEqual([s.status for s in exc.exception.stages], ["completed", "failed"])


class WorkflowTests(unittest.TestCase):
    def check_case(self, complaint, docs, rows, label_map, expected):
        claims = [c for c in extract_claims(complaint)
                  if c.claim_type not in {"refund_request", "context"}]
        def nli(pairs):
            return [label_map.get(premise, NEUTRAL) for premise, _ in pairs]
        with patch("app.pipelines.comparison_pipelines.retrieve_evidence_for_claims",
                   return_value=(rows, len(docs))) as basic, \
             patch("app.pipelines.comparison_pipelines.retrieve_sentence_evidence_for_claims",
                   return_value=(rows, len(docs))) as full, \
             patch("app.services.sufficiency_gateway.predict_nli_batch", side_effect=nli), \
             patch("app.pipelines.comparison_pipelines.generate_with_ollama") as llm:
            legacy_rows, legacy_gate = evaluate_evidence_sufficiency(
                claims, rows, [c.document_type for c in docs])
            result = compare_all_approaches(complaint, docs, run_llm=False)
        self.assertEqual(result.gateway.decision, expected)
        self.assertEqual(result.gateway.model_dump(), legacy_gate.model_dump())
        self.assertEqual(result.claim_assessments, legacy_rows)
        self.assertEqual(result.pipeline_version, "phase-9a-v1")
        self.assertEqual(result.architecture_version, "phase-9b-v1")
        self.assertEqual([s.agent for s in result.agent_trace.stages], NAMES)
        self.assertTrue(all(s.status == "completed" for s in result.agent_trace.stages))
        self.assertEqual(set(result.approaches), {"ordinary_llm", "basic_rag", "claimguard"})
        self.assertEqual(result.approaches["ordinary_llm"].verdict, "SKIPPED")
        self.assertEqual(result.approaches["basic_rag"].verdict, "SKIPPED")
        basic.assert_called_once()
        full.assert_called_once()
        llm.assert_not_called()
        return result

    def test_sufficient_matches_legacy_gateway_and_citations(self):
        c = chunk("The television malfunctioned.")
        result = self.check_case(DEFECT, [c], [[evidence(c)]], {c.text: ENTAIL}, "SUFFICIENT")
        citation = result.approaches["claimguard"].citation_details[0]
        self.assertEqual((citation.matched_text, citation.document_id, citation.page_number),
                         (c.text, c.document_id, 1))

    def test_partial_matches_legacy_gateway(self):
        a = chunk("The television malfunctioned.")
        b = chunk("Manufacturer warranty is valid.", "warranty", "warranty")
        self.check_case(DEFECT+" "+WARRANTY+" "+REJECTION, [a,b],
                        [[evidence(a)], [evidence(b)], []],
                        {a.text: ENTAIL, b.text: ENTAIL}, "PARTIAL")

    def test_insufficient_matches_legacy_gateway(self):
        result = self.check_case(DEFECT, [], [[]], {}, "INSUFFICIENT")
        self.assertEqual(result.gateway.max_contradiction_risk, 0)
        self.assertEqual(result.approaches["claimguard"].citation_details, [])

    def test_contradictory_matches_legacy_gateway(self):
        c = chunk("The TV warranty expired.", "warranty")
        result = self.check_case(WARRANTY, [c], [[evidence(c)]], {c.text: CONFLICT}, "CONTRADICTORY")
        self.assertEqual(result.gateway.recommended_action, "ESCALATE_MANUAL_REVIEW")
        self.assertEqual(result.approaches["claimguard"].citation_details[0].role, "conflict")

    def test_document_review_is_applied_after_claim_scoring(self):
        a = chunk("Order ID ORD-777. Order record. Amount paid: INR 23000.", "invoice", "invoice")
        b = chunk("Order ID ORD-777. Amount paid: INR 19000.", "bank_statement", "bank")
        # Neither document is retrieved for the defect allegation.
        flow = orchestrator(Mock(return_value=([[]], 2)), Mock(return_value=([[]], 2)))
        result = flow.run("The TV stopped working for Order ID ORD-777.", [a,b], 4, False)
        self.assertEqual(result.verification.assessments[0].verdict, "UNSUPPORTED")
        self.assertEqual(result.decision.gateway.decision, "CONTRADICTORY")
        self.assertTrue(result.verification.review.reasons)
        citations = result.decision.recommendation.citation_details
        self.assertEqual({c.document_id for c in citations}, {"invoice","bank"})
        self.assertTrue(all(c.role == "document_review" and c.matched_text is None for c in citations))

    def test_no_factual_claims_skips_inference_but_runs_four_stages(self):
        basic = Mock()
        full = Mock()
        flow = orchestrator(basic, full)
        result = flow.run("I request a replacement.", [], 4, False)
        self.assertEqual(result.analysis.claims, [])
        self.assertEqual(result.decision.gateway.decision, "INSUFFICIENT")
        basic.assert_not_called()
        full.assert_not_called()
        self.assertEqual(len(result.trace.stages), 4)

    def test_failure_blocks_later_agents_and_does_not_log_sensitive_text(self):
        flow = orchestrator()
        sentinel = "PRIVATE_EVIDENCE_DO_NOT_LOG"
        with patch.object(flow.verification, "execute", side_effect=RuntimeError(sentinel)), \
             patch.object(flow.decision, "execute") as decision, \
             self.assertLogs("uvicorn.error.claimguard.agents", level="INFO") as logs:
            with self.assertRaises(AgentExecutionError) as err:
                flow.run(DEFECT, [], 4, False)
        self.assertEqual(err.exception.agent, "evidence_verification")
        self.assertEqual([s.agent for s in err.exception.stages], NAMES[:3])
        self.assertEqual(err.exception.stages[-1].status, "failed")
        decision.assert_not_called()
        self.assertNotIn(sentinel, str(err.exception) + " ".join(logs.output))

    def test_concurrent_requests_have_isolated_state(self):
        flow = orchestrator()
        with ThreadPoolExecutor(max_workers=2) as executor:
            result1, result2 = list(executor.map(lambda t: flow.run(t, [], 4, False),
                                                  [DEFECT, WARRANTY]))
        self.assertNotEqual(result1.trace.run_id, result2.trace.run_id)
        self.assertNotEqual(result1.analysis.claims[0].text, result2.analysis.claims[0].text)
        self.assertEqual([s.agent for s in result2.trace.stages], NAMES)
        self.assertIsNot(result1.trace.stages, result2.trace.stages)

    def test_baselines_receive_no_gateway_facts_and_no_extra_llm_calls(self):
        responses = []
        def llm(prompt, **kwargs):
            responses.append(prompt)
            if "allowed_recommendations" in prompt:
                return ('{"recommendation_id":"collect_evidence"}', 1, True, "")
            return ("Baseline opinion", 1, True, "")
        with patch("app.pipelines.comparison_pipelines.generate_with_ollama", side_effect=llm):
            result = compare_all_approaches(DEFECT, [], run_llm=True)
        self.assertEqual(len(responses), 3)
        self.assertEqual(sum("allowed_recommendations" in p for p in responses), 1)
        self.assertNotIn("allowed_recommendations", responses[1])
        self.assertTrue(result.approaches["claimguard"].used_ollama)
        self.assertFalse(result.approaches["basic_rag"].used_sufficiency_gateway)
        self.assertFalse(result.approaches["ordinary_llm"].used_retrieval)

    def test_authenticated_api_returns_trace_and_hides_failure(self):
        with patch("app.security.AI_SERVICE_KEY", "phase9b-offline-test-key-never-use-in-production"):
            client = TestClient(app)
            headers = {"X-ClaimGuard-Service-Key": "phase9b-offline-test-key-never-use-in-production"}
            payload = {"complaint_text": DEFECT, "chunks": [], "run_llm": False}
            self.assertEqual(client.post("/api/verify/compare", json=payload).status_code, 401)
            response = client.post("/api/verify/compare", json=payload, headers=headers)
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual([s["agent"] for s in body["agent_trace"]["stages"]], NAMES)
            self.assertNotIn(DEFECT, json.dumps(body["agent_trace"]))
            with patch.object(EvidenceVerificationAgent, "execute",
                              side_effect=RuntimeError("private model failure")):
                response = client.post("/api/verify/compare", json=payload, headers=headers)
            self.assertEqual(response.status_code, 500)
            self.assertNotIn("private model failure", response.text)
            self.assertNotIn("gateway", response.json())


if __name__ == "__main__":
    unittest.main()
