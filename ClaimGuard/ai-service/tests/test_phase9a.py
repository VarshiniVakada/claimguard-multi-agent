"""New development fixtures only; no historical datasets/results are read."""
import io
import os
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from fastapi.testclient import TestClient
from docx import Document

from app.models.schemas import RetrievedEvidence, TextChunk
from app.services.claim_extractor import extract_claims, extract_entities
from app.services.document_extractor import extract_from_bytes
from app.services.reliability_service import compute_entity_match_and_conflict, money_can_support
from app.services.vector_store import build_sentence_candidates
from app.services.sufficiency_gateway import evaluate_evidence_sufficiency
from app.services.nli_service import predict_nli_batch
from app.pipelines.comparison_pipelines import compare_all_approaches, run_claimguard_approach
from app.main import app
from app.services.evidence_conflict_service import apply_evidence_conflict_review

KEY = "phase9a-offline-test-key-never-use-in-production"
ENTAIL = {"label": "entailment", "entailment": .98, "contradiction": .01, "neutral": .01}
NEUTRAL = {"label": "neutral", "entailment": .01, "contradiction": .01, "neutral": .98}
CONFLICT = {"label": "contradiction", "entailment": .01, "contradiction": .98, "neutral": .01}


def ev(text, dtype="service_report", ident="d1", refs=None):
    return RetrievedEvidence(chunk_id=f"{ident}_span", document_id=ident,
        parent_chunk_id=f"{ident}_p1", text=text, source_name="record.txt",
        document_type=dtype, similarity_score=.94, rank=1, document_order_refs=refs or [])


def assess(texts, evidence, labels):
    claims = [extract_claims(text)[0] for text in texts]
    def mock_batch(pairs):
        return [labels.get(premise, NEUTRAL) for premise, hypothesis in pairs]
    with patch("app.services.sufficiency_gateway.predict_nli_batch", side_effect=mock_batch):
        return evaluate_evidence_sufficiency(claims, evidence, [e.document_type for row in evidence for e in row])


class ClaimTests(unittest.TestCase):
    def test_compound_warranty_and_defect(self):
        claims = extract_claims("The Samsung 43-inch TV had a one-year warranty and stopped working on 15 March 2026.")
        self.assertEqual([c.claim_type for c in claims], ["warranty", "defect"])
        self.assertIn("Samsung 43-inch TV", claims[1].text)
        self.assertIn("15 March 2026", claims[1].entities.dates)
        self.assertIn("one-year warranty", claims[0].source_text)

    def test_defect_and_seller_refusal(self):
        claims = extract_claims("The Samsung 43-inch TV stopped working and the seller refused repair.")
        self.assertEqual([c.claim_type for c in claims], ["defect", "rejection"])

    def test_report_photo_rejection(self):
        out = extract_claims("I contacted support on 16 March 2026 and submitted photos, but ElectroMart rejected my warranty replacement claiming physical damage.")
        self.assertEqual(len(out), 3)
        self.assertIn("16 March 2026", out[0].entities.dates)
        self.assertIn("submitted photos", out[1].text)
        self.assertIn("claiming physical damage", out[2].text)

    def test_attribution_and_entities(self):
        c = extract_claims("I bought the TV on 10-Nov-2026 under Order ID ORD-888 for Rs. 35,000. The seller said the unit failed and the warranty expired.")
        self.assertEqual(len(c), 2)
        self.assertIn("ORD-888", c[0].entities.order_ids)
        self.assertIn("10-Nov-2026", c[0].entities.dates)
        self.assertIn("Rs. 35,000", c[0].entities.amounts)
        self.assertIn("seller said", c[1].text)

    def test_request_not_fact(self):
        self.assertEqual(extract_claims("I request a replacement.")[0].claim_type, "refund_request")


class GatewayTests(unittest.TestCase):
    def test_sufficient_paraphrase(self):
        text = "The television malfunctioned."
        rows, gate = assess(["The TV stopped working."], [[ev(text)]], {text: ENTAIL})
        self.assertEqual(rows[0].verdict, "SUPPORTED")
        self.assertEqual(rows[0].evidence[0].supporting_text, text)
        self.assertEqual(gate.decision, "SUFFICIENT")

    def test_partial_when_one_claim_unresolved(self):
        a, b = "The television malfunctioned.", "Manufacturer warranty is valid."
        rows, gate = assess(
            ["The TV stopped working.", "The TV has a valid warranty.", "The seller denied repair."],
            [[ev(a)], [ev(b, "warranty", "d2")], []], {a: ENTAIL, b: ENTAIL})
        self.assertEqual([r.verdict for r in rows], ["SUPPORTED", "SUPPORTED", "UNSUPPORTED"])
        self.assertEqual(gate.decision, "PARTIAL")
        self.assertTrue(any("claim_" in m for m in gate.missing_evidence))

    def test_insufficient_no_evidence(self):
        rows, gate = assess(["The TV stopped working."], [[]], {})
        self.assertEqual((rows[0].verdict, gate.decision), ("UNSUPPORTED", "INSUFFICIENT"))
        self.assertEqual(gate.max_contradiction_risk, 0)

    def test_insufficient_neutral_high_similarity(self):
        text = "The invoice includes standard warranty terms."
        rows, gate = assess(["The TV stopped working."], [[ev(text, "invoice")]], {text: NEUTRAL})
        self.assertEqual(gate.decision, "INSUFFICIENT")
        self.assertEqual(rows[0].support_score, 0)
        self.assertEqual(gate.coverage_score, 0)

    def test_contradictory_explicit_warranty_denial(self):
        text = "The TV warranty expired."
        rows, gate = assess(["The TV has a valid warranty."], [[ev(text, "warranty")]], {text: CONFLICT})
        self.assertEqual(gate.decision, "CONTRADICTORY")
        self.assertEqual(rows[0].verdict, "CONTRADICTED")
        self.assertEqual(rows[0].evidence[0].contradicting_text, text)

    def test_repair_estimate_never_conflicts_with_purchase_price(self):
        claim, text = "I bought the TV for INR 35000.", "Authorized repair estimate INR 5000."
        rows, gate = assess([claim], [[ev(text)]], {text: CONFLICT})
        self.assertEqual(gate.decision, "INSUFFICIENT")
        self.assertEqual(rows[0].contradiction_risk, 0)

    def test_same_order_same_role_numeric_discrepancy(self):
        claim = "I paid INR 35000 for Order ID ORD-777."
        text = "Order ID ORD-777. Amount paid: INR 31000."
        rows, gate = assess([claim], [[ev(text, "invoice", refs=["ord777"])]], {})
        self.assertEqual(gate.decision, "CONTRADICTORY")
        self.assertTrue(rows[0].evidence[0].contradicting_text)

    def test_currency_and_roles_do_not_match(self):
        c = "I paid USD 100 for Order ID ORD-777."
        _, risk, reasons = compute_entity_match_and_conflict(extract_entities(c), "Order ID ORD-777. Total paid INR 100.", claim_text=c)
        self.assertEqual((risk, reasons), (0, []))
        self.assertFalse(money_can_support(c, "Order ID ORD-777. Total paid INR 100."))
        self.assertTrue(money_can_support("I bought the TV for INR 35000.", "Total paid INR 35000."))

    def test_wrong_order_context_never_supports(self):
        text = "The television malfunctioned."
        rows, gate = assess(["The TV stopped working for Order ID ORD-777."],
                            [[ev(text, refs=["ord999"])]], {text: ENTAIL})
        self.assertEqual(gate.decision, "INSUFFICIENT")
        self.assertEqual(rows[0].support_score, 0)

    def test_missing_date_not_supported(self):
        text = "The television malfunctioned."
        rows, gate = assess(["The TV stopped working on 15 March 2026."], [[ev(text)]], {text: ENTAIL})
        self.assertEqual(rows[0].verdict, "UNSUPPORTED")

    def test_report_event_not_defect_event(self):
        text = "The TV has no physical damage."
        rows, gate = assess(["I reported physical damage to the seller."], [[ev(text)]], {text: CONFLICT})
        self.assertEqual(rows[0].contradiction_risk, 0)

    def test_conflicting_support_and_contradiction(self):
        a, b = "The TV warranty is valid.", "The TV warranty expired."
        rows, gate = assess(["The TV has a valid warranty."],
            [[ev(a, "warranty"), ev(b, "warranty", "d2")]], {a: ENTAIL, b: CONFLICT})
        self.assertEqual(gate.decision, "CONTRADICTORY")
        self.assertTrue(any(e.supporting_text for e in rows[0].evidence))
        self.assertTrue(any(e.contradicting_text for e in rows[0].evidence))


    def test_refund_processing_delay_is_review_note_not_contradiction(self):
        _, gate = assess(["The seller refused a warranty repair."], [[]], {})
        docs = [
            extract_from_bytes("seller.txt", b"Order ID ORD-777. Seller record says the refund was processed.", document_id="seller").chunks[0],
            extract_from_bytes("payment.txt", b"Order ID ORD-777. Payment record shows no corresponding credit.", document_id="bank").chunks[0],
        ]
        updated, sources = apply_evidence_conflict_review("Complaint about Order ID ORD-777.", docs, gate)
        self.assertEqual(updated.decision, "INSUFFICIENT")
        self.assertTrue(updated.review_notes)
        self.assertEqual(updated.detected_conflicts, [])
        self.assertEqual(len(sources), 2)

    def test_missing_order_reference_does_not_contradict_order_specific_claim(self):
        text = "The TV warranty expired."
        rows, gate = assess(["The TV has a valid warranty for Order ID ORD-777."], [[ev(text, "warranty")]], {text: CONFLICT})
        self.assertEqual(gate.decision, "INSUFFICIENT")
        self.assertEqual(rows[0].contradiction_risk, 0)


class ProvenanceAndGroundingTests(unittest.TestCase):
    def test_same_filename_different_content_ids(self):
        a = extract_from_bytes("report.txt", b"First document.")
        b = extract_from_bytes("report.txt", b"Second document.")
        self.assertNotEqual(a.chunks[0].chunk_id, b.chunks[0].chunk_id)
        self.assertIsNone(a.chunks[0].page_number)

    def test_sentence_candidates_preserve_source(self):
        a = extract_from_bytes("report.txt", b"Order ID ORD-777. The television malfunctioned.", document_id="doc777")
        rows = build_sentence_candidates(a.chunks)
        span = next(r for r in rows if r.text == "The television malfunctioned.")
        self.assertEqual(span.document_id, "doc777")
        self.assertEqual(span.parent_chunk_id, a.chunks[0].chunk_id)
        self.assertEqual(span.document_order_refs, ["ord777"])

    def test_ollama_hallucination_rejected_and_exact_citation(self):
        premise = "The television malfunctioned."
        assessed, gateway = assess(["The TV stopped working."], [[ev(premise)]], {premise: ENTAIL})
        with patch("app.pipelines.comparison_pipelines.generate_with_ollama",
                   return_value=('{"recommendation_id":"bad","fact":"Invented refund"}', 1, True, "")):
            result = run_claimguard_approach("The TV stopped working.", assessed, gateway)
        self.assertNotIn("Invented refund", result.assessment)
        self.assertFalse(result.used_ollama)
        self.assertEqual(result.verdict, gateway.decision)
        self.assertEqual(result.citation_details[0].matched_text, premise)

    def test_allowed_ollama_selection(self):
        assessed, gateway = assess(["The TV stopped working."], [[]], {})
        with patch("app.pipelines.comparison_pipelines.generate_with_ollama",
                   return_value=('{"recommendation_id":"collect_evidence"}', 1, True, "")):
            result = run_claimguard_approach("The TV stopped working.", assessed, gateway)
        self.assertTrue(result.used_ollama)
        self.assertIn("abstains", result.assessment)
        self.assertEqual(result.citations, [])

    def test_full_uses_separate_sentence_retrieval(self):
        premise = "The television malfunctioned."
        chunk = TextChunk(chunk_id="chunk", text=premise, source_name="report.txt", char_count=len(premise), word_count=3)
        with patch("app.pipelines.comparison_pipelines.retrieve_evidence_for_claims", return_value=([[ev(premise)]], 1)) as basic, \
             patch("app.pipelines.comparison_pipelines.retrieve_sentence_evidence_for_claims", return_value=([[ev(premise)]], 1)) as full, \
             patch("app.services.sufficiency_gateway.predict_nli_batch", return_value=[ENTAIL]), \
             patch("app.pipelines.comparison_pipelines.generate_with_ollama") as ollama:
            result = compare_all_approaches("The TV stopped working.", [chunk], run_llm=False)
        basic.assert_called_once()
        full.assert_called_once()
        ollama.assert_not_called()
        self.assertEqual(result.gateway.decision, "SUFFICIENT")
        self.assertEqual(result.pipeline_version, "phase-9a-v1")
        self.assertEqual(set(result.approaches), {"ordinary_llm", "basic_rag", "claimguard"})

    def test_invalid_nli_response_fails_closed(self):
        model = unittest.mock.Mock()
        model.predict.return_value = np.array([[1.0, 2.0]])
        with patch("app.services.nli_service.get_nli_model", return_value=(model, {"neutral":0,"entailment":1,"contradiction":2})):
            with self.assertRaises(RuntimeError):
                predict_nli_batch([("premise", "hypothesis")])


class SecurityTests(unittest.TestCase):
    def setUp(self):
        self.patcher = patch("app.security.AI_SERVICE_KEY", KEY)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.client = TestClient(app)
        self.headers = {"X-ClaimGuard-Service-Key": KEY}

    def test_requires_key(self):
        self.assertEqual(self.client.post("/api/extract-claims", json={"complaint_text":"The TV failed."}).status_code, 401)
        self.assertEqual(self.client.post("/api/extract-claims", json={"complaint_text":"The TV failed."},
                                        headers={"X-ClaimGuard-Service-Key":"wrong"}).status_code, 401)

    def test_path_endpoint_retired(self):
        r = self.client.post("/api/extract-path", json={"file_path":"never-read.txt"}, headers=self.headers)
        self.assertEqual(r.status_code, 410)

    def test_multipart_valid_text_and_unique_id(self):
        r = self.client.post("/api/extract", headers=self.headers,
            files={"file":("report.txt", b"TV malfunctioned.", "text/plain")},
            data={"document_id":"abc123", "document_type":"service_report"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["chunks"][0]["document_id"], "abc123")

    def test_spoofed_pdf(self):
        r = self.client.post("/api/extract", headers=self.headers,
            files={"file":("fake.pdf", b"This is text.", "application/pdf")})
        self.assertEqual(r.status_code, 400)

    def test_binary_text_rejected(self):
        with self.assertRaises(ValueError):
            extract_from_bytes("binary.txt", b"hello\x00binary")

    def test_valid_docx_and_bad_zip(self):
        doc = Document()
        doc.add_paragraph("Warranty is valid for one year.")
        buf = io.BytesIO()
        doc.save(buf)
        result = extract_from_bytes("valid.docx", buf.getvalue())
        self.assertIn("Warranty", result.full_text)
        fake = io.BytesIO()
        with ZipFile(fake, "w") as f: f.writestr("something.txt", "fake")
        with self.assertRaises(ValueError):
            extract_from_bytes("fake.docx", fake.getvalue())

    def test_valid_pdf_page_provenance(self):
        import pymupdf
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((72, 72), "Authorized service: device failed.")
            data = pdf.tobytes()
        response = extract_from_bytes("report.pdf", data, document_id="pdf123")
        self.assertEqual(response.chunks[0].page_number, 1)
        self.assertEqual(response.chunks[0].document_id, "pdf123")

    def test_invalid_chunk_options(self):
        r = self.client.post("/api/extract", headers=self.headers,
            files={"file":("a.txt", b"Test evidence.", "text/plain")},
            data={"chunk_size":"100", "chunk_overlap":"100"})
        self.assertEqual(r.status_code, 400)

    def test_request_limit(self):
        r = self.client.post("/api/extract-claims", headers={**self.headers, "Content-Length":str(25*1024*1024)},
                             json={"complaint_text":"TV failed."})
        self.assertEqual(r.status_code, 413)

    def test_service_key_missing_fails_closed(self):
        with patch("app.security.AI_SERVICE_KEY", ""):
            self.assertEqual(self.client.post("/api/extract-claims", headers=self.headers,
                                             json={"complaint_text":"TV failed."}).status_code, 503)


if __name__ == "__main__":
    unittest.main()
