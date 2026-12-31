"""Plan, lock and run a paired local ClaimGuard evaluation.

From ai-service: python -m evaluation.phase10.experiment_runner --help
"""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import time
import uuid

from . import config as cfg
from .adapters import Outcome, elapsed, run_method, local_ollama_request
from .dataset_loader import InferenceInput, load_data, select_cases
from .metrics import summarize
from .report_generator import write_json, write_report

NOTES = [
    "Methods use identical case IDs; each receives only its defined inputs. LLM baselines use evaluation-only JSON verdict prompts, not the production free-text answers.",
    "Ordinary LLM receives no documents. Basic RAG receives at most six deduplicated initial FAISS chunks. Full methods use sentence candidates, NLI, reliability and unchanged ESG; adaptive may retrieve additional spans. Context/compute budgets differ by design.",
    "Both full methods use run_llm=False: deterministic grounded recommendations; they do not need Ollama for verdicts. Timings include local method work, including extraction/chunking where applicable, not UI/API latency; model cold starts and cache state affect timing.",
    "Case order is seeded and method order rotates; the random seed controls case selection, not model inference. Model/package names and source hashes are recorded; embedding/NLI weight snapshots are not guaranteed immutable.",
    "The original consumer dataset has three gold classes; CONFLICTED maps to CONTRADICTORY and PARTIAL remains a strict mismatch. Gold-present macro F1 excludes classes absent from gold; a separate four-class macro is provided.",
    "Failures, invalid outputs and unattempted rows count as incorrect in all-selected accuracy and as false negatives in recall/F1. Valid-only metrics expose coverage; safety rates using all selected can look low when outputs fail.",
    "Citation source validity checks source identity; quote exactness checks whitespace-normalized substring in the parent chunk, not semantic support. Semantic citation accuracy and hallucination rate require independent annotation and are not estimated automatically.",
    "Document retrieval precision/recall is case-level and requires explicit relevant-document ID annotations. Basic uses prompt-visible chunks; full uses final assessed candidates. This is not claim-level Recall@K.",
    "Ground truth is not document authentication. Synthetic or retrospectively reused evaluations do not demonstrate independent real-world performance.",
    "Incomplete or failed runs must not be hidden; keep manifests and all predictions. A single run cannot establish significance.",
]


def now():
    return datetime.now(timezone.utc).isoformat()


def input_file(path):
    p = Path(path).resolve()
    if not p.is_file():
        raise ValueError(f"Missing input file: {p}")
    return {"path": str(p), "sha256": cfg.sha256(p)}


def ollama_identity():
    """Only loopback Ollama; record model digest without sending document content."""
    from app.config import OLLAMA_MODEL
    payload = local_ollama_request("/api/tags", timeout=10)
    model = OLLAMA_MODEL if ":" in OLLAMA_MODEL else OLLAMA_MODEL + ":latest"
    for entry in payload.get("models", []):
        if entry.get("name") == model or entry.get("model") == model:
            digest = entry.get("digest")
            if not isinstance(digest, str) or not digest:
                raise ValueError("Ollama model digest missing")
            return {"model": model, "digest": digest}
    raise ValueError("Configured Ollama model not installed. Check ollama list.")


def build_plan(args):
    if not 1 <= args.top_k <= 20:
        raise ValueError("top-k must be 1..20")
    methods = cfg.GATEWAY_METHODS if args.gateway_only else cfg.METHODS
    if args.purpose != "development" and args.gateway_only:
        raise ValueError("Final split plan must include all four methods")
    if args.purpose == "independent" and not args.exclude_cases:
        raise ValueError("Provide at least one prior case exclusion CSV and attest all known prior cases")
    if args.purpose != "independent" and args.exclude_cases:
        raise ValueError("Exclusion CSVs are only for independent validation")
    cases_file, evidence_file = input_file(args.cases), input_file(args.evidence)
    excludes = [input_file(p) for p in args.exclude_cases]
    # Automatically include the historical consumer dataset if present.
    if args.purpose == "independent" and cfg.DEFAULT_CASES.exists():
        old = input_file(cfg.DEFAULT_CASES)
        if old not in excludes:
            excludes.append(old)
    all_cases = load_data(Path(cases_file["path"]), Path(evidence_file["path"]))
    chosen = select_cases(all_cases, args.split, args.purpose, args.limit, args.seed,
                          [Path(e["path"]) for e in excludes], args.acknowledge)
    plan = {
        "version": cfg.VERSION, "created_at_utc": now(), "purpose": args.purpose,
        "split": args.split, "limit": args.limit, "selection_seed": args.seed,
        "top_k": args.top_k, "methods": list(methods), "acknowledged": args.acknowledge,
        "inputs": {"cases": cases_file, "evidence": evidence_file, "exclusions": excludes},
        "case_ids": [c.case_id for c in chosen],
        "gold_distribution": dict(Counter(c.label for c in chosen)),
        "source_sha256": cfg.code_signature(), "git_commit_at_plan": cfg.git_commit(),
        "runtime": cfg.runtime_signature(), "ollama_identity": ollama_identity() if not args.gateway_only else None,
        "pipeline_version": cfg.PIPELINE_VERSION, "architecture_versions": cfg.ARCHITECTURES,
        "method_order": "rotate by case index", "notes": NOTES,
    }
    plan["plan_sha256"] = cfg.json_hash(plan)
    return plan


def read_plan(path):
    plan = json.loads(path.read_text(encoding="utf-8"))
    expected = plan.pop("plan_sha256", None)
    if expected != cfg.json_hash(plan) or plan.get("version") != cfg.VERSION:
        raise ValueError("Plan checksum/version mismatch; create a new plan instead of editing it")
    plan["plan_sha256"] = expected
    return plan


def validate_plan(plan):
    if plan["source_sha256"] != cfg.code_signature() or plan["runtime"] != cfg.runtime_signature():
        raise ValueError("Source or runtime settings changed after plan creation")
    if plan["methods"] not in [list(cfg.METHODS), list(cfg.GATEWAY_METHODS)]:
        raise ValueError("Invalid method set")
    if plan["purpose"] != "development" and plan["methods"] != list(cfg.METHODS):
        raise ValueError("Final split requires all methods")
    if plan["ollama_identity"] is not None and ollama_identity() != plan["ollama_identity"]:
        raise ValueError("Ollama model digest changed")
    if "ordinary_llm" in plan["methods"] and plan["ollama_identity"] is None:
        raise ValueError("Missing Ollama identity")
    inputs = plan["inputs"]
    for item in [inputs["cases"], inputs["evidence"], *inputs["exclusions"]]:
        if cfg.sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError("An input file changed after plan creation")
    chosen = select_cases(load_data(Path(inputs["cases"]["path"]), Path(inputs["evidence"]["path"])),
                          plan["split"], plan["purpose"], plan["limit"], plan["selection_seed"],
                          [Path(e["path"]) for e in inputs["exclusions"]], plan["acknowledged"])
    for item in [inputs["cases"], inputs["evidence"], *inputs["exclusions"]]:
        if cfg.sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError("An input file changed during plan validation")
    if [c.case_id for c in chosen] != plan["case_ids"]:
        raise ValueError("Selected cases changed")
    return chosen


def evaluate(plan, cases, folder, adapter=run_method):
    methods = plan["methods"]
    rows = []
    # "x" means even an interrupted run cannot overwrite earlier predictions.
    write_json(folder / "run_started.json", {"plan_sha256": plan["plan_sha256"], "started_at_utc": now(),
                                             "git_commit_at_run": cfg.git_commit()})
    status = "complete"
    try:
        with (folder / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for index, case in enumerate(cases):
                # Deterministic rotation balances first-method cold-start exposure across cases.
                offset = index % len(methods)
                for method in methods[offset:] + methods[:offset]:
                    start = time.perf_counter()
                    try:
                        data = InferenceInput(case.data.complaint, ()) if method == "ordinary_llm" else case.data
                        outcome = adapter(method, data, plan["top_k"])
                        if not isinstance(outcome, Outcome):
                            raise TypeError("Adapter did not return Outcome")
                        if outcome.status == "ok" and outcome.verdict not in cfg.LABELS:
                            outcome = Outcome(status="invalid", error="unknown_verdict")
                        if outcome.status not in {"ok", "invalid", "error"}:
                            outcome = Outcome(status="error", error="unknown_status")
                    except Exception as exc:
                        # Avoid logging arbitrary exception text (could include evidence or credentials).
                        outcome = Outcome(status="error", error=type(exc).__name__)
                    row = {"case_id": case.case_id, "method": method, "expected_label": case.label,
                           "latency_ms": elapsed(start), **asdict(outcome)}
                    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    f.flush()
                    rows.append(row)
                print(f"Completed case {index+1}/{len(cases)} ({len(rows)} method attempts)", flush=True)
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception:
        status = "aborted_error"
        raise
    finally:
        if status == "complete" and any(r["status"] != "ok" for r in rows):
            status = "complete_with_failures"
        result = {"version": cfg.VERSION, "plan_sha256": plan["plan_sha256"], "status": status,
                  "purpose": plan["purpose"], "split": plan["split"], "finished_at_utc": now(),
                  "notes": NOTES, **summarize(cases, rows, methods)}
        write_report(folder, result, rows)
    return status


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="Read and freeze inputs/settings; do not run models")
    plan.add_argument("--cases", type=Path, default=cfg.DEFAULT_CASES)
    plan.add_argument("--evidence", type=Path, default=cfg.DEFAULT_EVIDENCE)
    plan.add_argument("--split", default="train")
    plan.add_argument("--purpose", choices=["development", "retrospective", "independent"], default="development")
    plan.add_argument("--limit", type=int, default=4, help="0 = complete split; required for final evaluation")
    plan.add_argument("--seed", type=int, default=42)
    plan.add_argument("--top-k", type=int, default=4)
    plan.add_argument("--gateway-only", action="store_true", help="Development only: skip LLM baselines")
    plan.add_argument("--exclude-cases", type=Path, action="append", default=[])
    plan.add_argument("--acknowledge", action="store_true",
                      help="Retrospective: not independent/no tuning. Independent: attest exclusions cover prior cases and final data is unseen.")
    run = sub.add_parser("run", help="Execute one locked plan locally")
    run.add_argument("--plan", type=Path, required=True)
    return p


def main():
    args = parser().parse_args()
    try:
        if args.command == "plan":
            plan = build_plan(args)
            folder = cfg.RUNS / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
            folder.mkdir(parents=True, exist_ok=False)
            path = folder / "plan.json"
            write_json(path, plan)
            print(f"Plan frozen. {len(plan['case_ids'])} cases; {len(plan['methods'])} methods; no inference run.")
            print(f"Purpose: {plan['purpose']}; split: {plan['split']}; selected labels: {plan['gold_distribution']}")
            # The resulting path is printed for copy/paste in Windows CMD.
            print(f'python -m evaluation.phase10.experiment_runner run --plan "{path}"')
            return 0
        path = args.plan.resolve()
        if path.name != "plan.json" or path.parent.parent != cfg.RUNS.resolve():
            raise ValueError("Select a plan.json from this framework's runs directory")
        if (path.parent / "run_started.json").exists():
            raise ValueError("This plan has already started. Preserve it; do not overwrite results.")
        plan = read_plan(path)
        chosen = validate_plan(plan)
        missing = [m for m in ("faiss", "sentence_transformers", "torch") if importlib.util.find_spec(m) is None]
        if missing:
            raise ValueError("Missing model dependencies: " + ", ".join(missing) + ". Use your existing AI virtual environment.")
        status = evaluate(plan, chosen, path.parent)
        print(f"Run {status}. Results: {path.parent / 'summary.md'}")
        return 0 if status == "complete" else 1
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"STOP: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
