"""Development-only evaluation framework tests; no held-out inference."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.phase10 import config as cfg
from evaluation.phase10.adapters import Outcome, baseline_outcome, check_citation, run_method
from evaluation.phase10.dataset_loader import Case, Document, InferenceInput, load_data, select_cases
from evaluation.phase10.experiment_runner import build_plan, read_plan, validate_plan, evaluate
from evaluation.phase10.metrics import summarize
from evaluation.phase10.report_generator import write_json
from app.models.schemas import TextChunk, RetrievedEvidence, EvidenceCitation

CF = ["case_id", "complaint_text", "ground_truth_sufficiency_label", "split",
      "evidence_count", "gold_relevant_evidence_ids"]
EF = ["case_id", "evidence_id", "file_name", "evidence_type", "evidence_text", "split"]


def csv_write(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(columns); w.writerows(rows)


def example(cid, label, split="train", refs=None):
    return Case(cid, split, label, InferenceInput("The fictional item failed "+cid, (
        Document("d"+cid, "report.txt", "service_report", "The fictional item stopped."),)), refs)


def metric_row(cid, method, verdict, status="ok", **kw):
    return {"case_id": cid, "method": method, "status": status, "verdict": verdict,
            "latency_ms": 10.0, **kw}


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cases, self.docs = self.root/"cases.csv", self.root/"evidence.csv"
        self.cr = [["A", "The fictional kettle failed.", "SUFFICIENT", "train", 1, '["D1"]'],
                   ["B", "The fictional phone never arrived.", "CONFLICTED", "test", 0, ""]]
        self.dr = [["A", "D1", "report.txt", "service_report", "The kettle failed.", "train"]]
        self.write()

    def write(self):
        csv_write(self.cases, CF, self.cr); csv_write(self.docs, EF, self.dr)

    def test_mapping_zero_documents_and_annotations(self):
        a, b = load_data(self.cases, self.docs)
        self.assertEqual(b.label, "CONTRADICTORY")
        self.assertEqual(b.data.documents, ())
        self.assertEqual(a.relevant_ids, ("D1",))
        self.assertIsNone(b.relevant_ids)
        self.assertFalse(hasattr(a.data, "label"))

    def test_duplicate_ids(self):
        self.cr.append(self.cr[0]); self.write()
        with self.assertRaisesRegex(ValueError, "Duplicate case"):
            load_data(self.cases, self.docs)

    def test_cross_split_duplicate_complaint(self):
        self.cr[1][1] = self.cr[0][1].upper(); self.write()
        with self.assertRaisesRegex(ValueError, "across splits"):
            load_data(self.cases, self.docs)

    def test_evidence_split_mismatch(self):
        self.dr[0][-1] = "test"; self.write()
        with self.assertRaisesRegex(ValueError, "split mismatch"):
            load_data(self.cases, self.docs)

    def test_wrong_gold_id(self):
        self.cr[0][-1] = '["NOT_REAL"]'; self.write()
        with self.assertRaisesRegex(ValueError, "annotation"):
            load_data(self.cases, self.docs)

    def test_evidence_count_mismatch(self):
        self.cr[0][4] = 2; self.write()
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            load_data(self.cases, self.docs)

    def test_development_never_selects_test(self):
        cases = load_data(self.cases, self.docs)
        with self.assertRaisesRegex(ValueError, "Development mode"):
            select_cases(cases, "test", "development", 0, 42)

    def test_test_requires_complete_split_and_ack(self):
        cases = load_data(self.cases, self.docs)
        for limit, ack in [(1, True), (0, False)]:
            with self.assertRaises(ValueError):
                select_cases(cases, "test", "retrospective", limit, 42, acknowledged=ack)
        self.assertEqual(select_cases(cases, "test", "retrospective", 0, 42, acknowledged=True)[0].case_id, "B")

    def test_independent_requires_exclusions_and_rejects_overlap(self):
        cases = load_data(self.cases, self.docs)
        with self.assertRaisesRegex(ValueError, "exclusion"):
            select_cases(cases, "test", "independent", 0, 42, acknowledged=True)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            select_cases(cases, "test", "independent", 0, 42, [self.cases], True)
        old = self.root/"old.csv"
        csv_write(old, ["case_id", "complaint_text"], [["OLD", "An older different complaint"]])
        self.assertEqual(select_cases(cases, "test", "independent", 0, 42, [old], True)[0].case_id, "B")

    def test_seeded_order_independent_of_input_order(self):
        cases = [example(str(i), "SUFFICIENT") for i in range(10)]
        a = select_cases(cases, "train", "development", 4, 42)
        b = select_cases(cases[::-1], "train", "development", 4, 42)
        self.assertEqual(a, b)

    def plan(self):
        return build_plan(argparse.Namespace(top_k=4, gateway_only=True, purpose="development",
                          exclude_cases=[], cases=self.cases, evidence=self.docs, split="train",
                          limit=1, seed=42, acknowledge=False))

    def test_frozen_plan_and_tamper(self):
        plan = self.plan()
        p = self.root/"plan.json"; write_json(p, plan)
        self.assertEqual(validate_plan(read_plan(p))[0].case_id, "A")
        plan["top_k"] = 9
        p.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, "checksum"):
            read_plan(p)

    def test_input_change_prevents_run(self):
        plan = self.plan()
        self.dr[0][4] += " Changed."; self.write()
        with self.assertRaisesRegex(ValueError, "input file changed"):
            validate_plan(plan)

    def test_runtime_change_prevents_run(self):
        plan = self.plan()
        with patch.object(cfg, "runtime_signature", return_value={}):
            with self.assertRaisesRegex(ValueError, "runtime settings changed"):
                validate_plan(plan)

    def test_final_split_requires_all_methods(self):
        args = argparse.Namespace(top_k=4, gateway_only=True, purpose="retrospective",
                                  exclude_cases=[], cases=self.cases, evidence=self.docs, split="test",
                                  limit=0, seed=42, acknowledge=True)
        with self.assertRaisesRegex(ValueError, "all four"):
            build_plan(args)


class AdapterTests(unittest.TestCase):
    def snippet(self):
        return RetrievedEvidence(chunk_id="ch", document_id="D", text="The kettle failed.",
                                 source_name="report.txt", similarity_score=.9, rank=1)

    def test_strict_verdict_and_citations(self):
        outcome = baseline_outcome('{"verdict":"SUFFICIENT","citations":["S1","S9"]}', True, 12, "", [self.snippet()])
        self.assertEqual(outcome.verdict, "SUFFICIENT")
        self.assertEqual([c["source_valid"] for c in outcome.citations], [True, False])
        self.assertIsNone(outcome.citations[0]["quote_exact"])

    def test_llm_failures_never_become_verdict(self):
        for text in ("VERDICT: SUFFICIENT", '{"verdict":"SUFFICIENT","verdict":"PARTIAL","citations":[]}',
                     '{"verdict":"UNKNOWN","citations":[]}', '{"verdict":"SUFFICIENT","citations":"S1"}'):
            self.assertEqual(baseline_outcome(text, True, 10, "", []).status, "invalid")
        self.assertEqual(baseline_outcome("", False, 10, "timeout", []).status, "error")

    def test_quote_identity(self):
        c = TextChunk(chunk_id="ch", document_id="D", text="The kettle failed. It leaked.",
                      source_name="report.txt", page_number=1, char_count=28, word_count=5)
        cite = EvidenceCitation(citation_id="C1", role="support", document_id="D",
                                source_name="report.txt", parent_chunk_id="ch", page_number=1,
                                matched_text="The kettle failed.")
        self.assertTrue(check_citation(cite, [c])["quote_exact"])
        self.assertFalse(check_citation(cite.model_copy(update={"document_id": "X"}), [c])["source_valid"])
        self.assertFalse(check_citation(cite.model_copy(update={"matched_text": "The kettle worked."}), [c])["quote_exact"])

    def test_ordinary_does_not_chunk_or_retrieve(self):
        with patch("evaluation.phase10.adapters.chunk_inputs") as chunk, \
             patch("evaluation.phase10.adapters.basic_retrieve") as retrieve, \
             patch("evaluation.phase10.adapters.generate_baseline",
                   return_value=('{"verdict":"INSUFFICIENT","citations":[]}', 5, True, "")) as generate:
            out = run_method("ordinary_llm", example("1", "SUFFICIENT").data, 4)
        chunk.assert_not_called(); retrieve.assert_not_called()
        self.assertEqual(json.loads(generate.call_args.args[0])["snippets"], [])
        self.assertEqual(out.verdict, "INSUFFICIENT")

    def test_gateway_real_orchestrator_no_documents_both_modes(self):
        # No model weights loaded for empty supplied evidence.
        data = InferenceInput("The fictional kettle stopped working.", ())
        a, b = (run_method(m, data, 4) for m in cfg.GATEWAY_METHODS)
        self.assertEqual(a.verdict, "INSUFFICIENT")
        self.assertEqual(b.verdict, a.verdict)
        self.assertIsNone(a.trace["routing"])
        self.assertEqual(b.trace["routing"]["retry_attempts"], 0)
        self.assertEqual(len(b.trace["stages"]), 4)


    def test_gateway_adapter_preserves_real_source_and_citation(self):
        data = InferenceInput("The fictional kettle stopped working.", (
            Document("E-1", "inspection.txt", "service_report", "The fictional kettle stopped working."),))
        def retrieve(claims, chunks, top_k):
            from app.services.vector_store import build_sentence_candidates
            items = build_sentence_candidates(chunks)
            return [[RetrievedEvidence(chunk_id=item.chunk_id, document_id=item.document_id,
                         parent_chunk_id=item.parent_chunk_id, source_name=item.source_name,
                         page_number=item.page_number, text=item.text, document_type=item.document_type,
                         similarity_score=1.0, rank=1) for item in items[:1]] for _ in claims], len(items)
        def nli(pairs):
            return [{"label": "entailment", "entailment": .99, "contradiction": .005, "neutral": .005}
                    for _ in pairs]
        with patch("app.pipelines.comparison_pipelines.retrieve_evidence_for_claims", side_effect=retrieve), \
             patch("app.pipelines.comparison_pipelines.retrieve_sentence_evidence_for_claims", side_effect=retrieve), \
             patch("app.services.sufficiency_gateway.predict_nli_batch", side_effect=nli):
            result = run_method("adaptive", data, 4)
        self.assertEqual(result.verdict, "SUFFICIENT")
        self.assertEqual(result.retrieved_document_ids, ["E-1"])
        self.assertTrue(result.citations)
        self.assertTrue(all(c["quote_exact"] for c in result.citations))
        self.assertEqual(result.trace["routing"]["retry_attempts"], 0)

    def test_basic_prompt_receives_only_retrieved_snippets(self):
        data = example("A", "PARTIAL").data
        with patch("evaluation.phase10.adapters.basic_retrieve", return_value=[self.snippet()]), \
             patch("evaluation.phase10.adapters.generate_baseline",
                   return_value=('{"verdict":"PARTIAL","citations":["S1"]}', 3, True, "")) as generate:
            result = run_method("basic_rag", data, 4)
        prompt = json.loads(generate.call_args.args[0])
        self.assertEqual(set(prompt), {"complaint", "snippets"})
        self.assertEqual(prompt["snippets"], [{"id": "S1", "text": "The kettle failed.", "document_type": "other"}])
        self.assertEqual(result.retrieved_document_ids, ["D"])
        self.assertTrue(result.citations[0]["source_valid"])


class MetricsTests(unittest.TestCase):
    def test_failure_and_partial_predictions_count(self):
        cases = [example("A", "SUFFICIENT"), example("B", "INSUFFICIENT"),
                 example("C", "CONTRADICTORY"), example("D", "SUFFICIENT")]
        rows = [metric_row("A", "sequential", "SUFFICIENT"), metric_row("B", "sequential", "PARTIAL"),
                metric_row("C", "sequential", None, "error")]
        m = summarize(cases, rows, ["sequential"])["methods"]["sequential"]
        self.assertEqual(m["accuracy_all_selected"], .25)
        self.assertEqual(m["accuracy_valid_only"], .5)
        self.assertEqual(m["confusion_matrix"]["CONTRADICTORY"]["ERROR"], 1)
        self.assertEqual(m["confusion_matrix"]["SUFFICIENT"]["NOT_RUN"], 1)
        self.assertEqual(m["per_class"]["SUFFICIENT"]["recall"], .5)
        self.assertEqual(m["per_class"]["PARTIAL"]["gold_count"], 0)

    def test_retrieval_only_when_annotated_and_quotes_separate(self):
        cases = [example("A", "SUFFICIENT", refs=("dA",)), example("B", "INSUFFICIENT")]
        rows = [metric_row("A", "adaptive", "SUFFICIENT", retrieved_document_ids=["dA"],
                           citations=[{"source_valid": True, "quote_exact": False}]),
                metric_row("B", "adaptive", "INSUFFICIENT")]
        m = summarize(cases, rows, ["adaptive"])["methods"]["adaptive"]
        self.assertEqual(m["retrieval"]["macro_document_recall"], 1)
        self.assertEqual(m["retrieval"]["annotated_cases"], 1)
        self.assertEqual(m["citation_source_validity"]["rate"], 1)
        self.assertEqual(m["citation_quote_exactness"]["rate"], 0)
        self.assertIsNone(m["semantic_citation_accuracy"])
        self.assertIsNone(m["hallucination_rate"])

    def test_paired_gain_and_false_conflict(self):
        cases = [example("A", "PARTIAL"), example("B", "SUFFICIENT")]
        rows = [metric_row("A", "sequential", "CONTRADICTORY"), metric_row("B", "sequential", "SUFFICIENT"),
                metric_row("A", "adaptive", "PARTIAL"), metric_row("B", "adaptive", "SUFFICIENT")]
        res = summarize(cases, rows, ["sequential", "adaptive"])
        self.assertEqual(res["paired_comparisons"]["sequential_vs_adaptive"]["second_correct_only"], 1)
        self.assertEqual(res["methods"]["sequential"]["false_contradiction_all_selected"]["rate"], .5)

    def test_missing_annotations_produce_null_not_zero(self):
        m = summarize([example("X", "PARTIAL")], [], ["adaptive"])["methods"]["adaptive"]
        self.assertIsNone(m["retrieval"]["macro_document_recall"])
        self.assertIsNone(m["citation_source_validity"]["rate"])
        self.assertEqual(m["accuracy_all_selected"], 0)


class RunnerTests(unittest.TestCase):
    def test_paired_rotation_and_failure_persistence(self):
        cases = [example("A", "SUFFICIENT"), example("B", "INSUFFICIENT")]
        methods = list(cfg.METHODS)
        plan = {"methods": methods, "purpose": "development", "split": "train",
                "top_k": 4, "plan_sha256": "fixture"}
        calls = []
        def adapter(method, data, top_k):
            calls.append(method)
            self.assertFalse(hasattr(data, "label"))
            if method == "ordinary_llm":
                self.assertEqual(data.documents, ())
                raise RuntimeError("Private content must not be in error")
            return Outcome(verdict="SUFFICIENT")
        with TemporaryDirectory() as t:
            folder = Path(t)
            self.assertEqual(evaluate(plan, cases, folder, adapter), "complete_with_failures")
            self.assertEqual(calls[:4], methods)
            self.assertEqual(calls[4:], methods[1:] + methods[:1])
            rows = [json.loads(line) for line in (folder/"predictions.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 8)
            self.assertEqual(rows[0]["error"], "RuntimeError")
            self.assertNotIn("Private content", (folder/"predictions.jsonl").read_text())
            self.assertEqual(json.loads((folder/"metrics.json").read_text())["methods"]["ordinary_llm"]["errors"], 2)
            with self.assertRaises(FileExistsError):
                evaluate(plan, cases, folder, adapter)

    def test_interrupt_marks_missing_predictions(self):
        cases = [example("A", "PARTIAL"), example("B", "INSUFFICIENT")]
        plan = {"methods": ["adaptive"], "purpose": "development", "split": "train",
                "top_k": 4, "plan_sha256": "fixture"}
        def stop(*args): raise KeyboardInterrupt
        with TemporaryDirectory() as t:
            folder = Path(t)
            self.assertEqual(evaluate(plan, cases, folder, stop), "interrupted")
            m = json.loads((folder/"metrics.json").read_text())["methods"]["adaptive"]
            self.assertEqual(m["not_run"], 2)
