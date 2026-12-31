"""Evaluation-only adapters. Method inputs contain no expected label or annotation."""
import json
import time
import urllib.request
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from .config import (ARCHITECTURES, BASELINE_SYSTEM, BASIC_SNIPPETS, LABELS,
                     PIPELINE_VERSION, TEMPERATURE)
from .dataset_loader import InferenceInput


@dataclass
class Outcome:
    verdict: str | None = None
    status: str = "ok"
    error: str | None = None
    raw_response: str | None = None
    citations: list[dict] = field(default_factory=list)
    retrieved_document_ids: list[str] = field(default_factory=list)
    retrieval_ms: float | None = None
    generation_ms: float | None = None
    trace: dict | None = None
    gateway: dict | None = None
    used_ollama: bool = False


def elapsed(start):
    return round(1000 * (time.perf_counter() - start), 3)


def validate_local_ollama():
    from app.config import OLLAMA_BASE_URL
    url = urlsplit(OLLAMA_BASE_URL)
    if (url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or url.username or url.password or url.query or url.fragment or url.path not in {"", "/"}):
        raise ValueError("Evaluation LLM is restricted to a local Ollama HTTP endpoint")


def local_ollama_request(path, payload=None, timeout=120):
    from app.config import OLLAMA_BASE_URL
    validate_local_ollama()
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            raise ValueError("Unexpected Ollama redirect")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(OLLAMA_BASE_URL.rstrip("/") + path, data=body,
                                     headers={"Content-Type": "application/json"})
    with opener.open(request, timeout=timeout) as response:
        return json.loads(response.read(2_000_000))


def generate_baseline(prompt):
    from app.config import OLLAMA_MODEL
    start = time.perf_counter()
    try:
        result = local_ollama_request("/api/generate", {
            "model": OLLAMA_MODEL, "prompt": prompt, "system": BASELINE_SYSTEM,
            "stream": False, "options": {"temperature": TEMPERATURE, "num_predict": 320},
        })
        if not isinstance(result.get("response"), str) or result.get("error"):
            raise ValueError("Invalid Ollama response")
        return result["response"], elapsed(start), True, ""
    except (OSError, ValueError, TypeError, AttributeError):
        return "", elapsed(start), False, "ollama_unavailable"


def chunk_inputs(data: InferenceInput):
    from app.config import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP
    from app.utils.text_utils import chunk_text
    if not 1 <= DEFAULT_CHUNK_SIZE <= 4000 or not 0 <= DEFAULT_CHUNK_OVERLAP < DEFAULT_CHUNK_SIZE:
        raise ValueError("Invalid configured chunk size/overlap")
    chunks = []
    for index, doc in enumerate(data.documents):
        chunks.extend(chunk_text(
            doc.text, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP,
            source_name=doc.filename, document_type=doc.document_type,
            document_id=doc.evidence_id, id_prefix=f"doc_{index+1}", page_number=1,
        ))
    if len(chunks) > 4000:
        raise ValueError("Too many chunks in one case")
    return chunks


def basic_retrieve(complaint, chunks, top_k):
    from app.agents.claim_analysis_agent import ClaimAnalysisAgent
    from app.orchestration.contracts import ClaimAnalysisInput
    from app.services.vector_store import retrieve_evidence_for_claims

    claims = ClaimAnalysisAgent().run(ClaimAnalysisInput(complaint_text=complaint)).claims
    rows, _ = retrieve_evidence_for_claims([c.text for c in claims], chunks, top_k) if claims else ([], 0)
    unique = {}
    for row in rows:
        for item in row:
            unique.setdefault(item.chunk_id, item)
    return list(unique.values())[:BASIC_SNIPPETS]


def strict_json(text):
    def unique_pairs(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("Duplicate JSON key")
            result[k] = v
        return result
    return json.loads(text, object_pairs_hook=unique_pairs)


def baseline_outcome(text, used, generation_ms, error, snippets):
    result = Outcome(raw_response=text, used_ollama=used, generation_ms=generation_ms,
                     retrieved_document_ids=sorted({s.document_id for s in snippets if s.document_id}))
    if not used or error:
        result.status, result.error = "error", "ollama_unavailable"
        return result
    try:
        data = strict_json(text)
        if (not isinstance(data, dict) or set(data) != {"verdict", "citations"}
                or data["verdict"] not in LABELS or not isinstance(data["citations"], list)
                or any(not isinstance(x, str) for x in data["citations"])):
            raise ValueError("Malformed response")
    except (ValueError, TypeError):
        result.status, result.error = "invalid", "invalid_baseline_json"
        return result
    result.verdict = data["verdict"]
    lookup = {f"S{i+1}": item for i, item in enumerate(snippets)}
    for ref in dict.fromkeys(data["citations"]):
        item = lookup.get(ref)
        result.citations.append({"reference": ref, "document_id": item.document_id if item else None,
                                 "source_valid": item is not None, "quote_exact": None,
                                 "role": "baseline_reference"})
    return result


def run_baseline(data, chunks, top_k, method):
    validate_local_ollama()
    started = time.perf_counter()
    snippets = basic_retrieve(data.complaint, chunks, top_k) if method == "basic_rag" else []
    retrieval_ms = elapsed(started) if method == "basic_rag" else 0.0
    # Opaque IDs: no case IDs, filenames, annotation status or expected labels.
    prompt = json.dumps({
        "complaint": data.complaint,
        "snippets": [{"id": f"S{i+1}", "document_type": s.document_type, "text": s.text}
                     for i, s in enumerate(snippets)],
    }, ensure_ascii=False)
    text, ms, used, error = generate_baseline(prompt)
    result = baseline_outcome(text, used, ms, error, snippets)
    result.retrieval_ms = retrieval_ms
    return result


def norm(text):
    return " ".join((text or "").split())


def check_citation(citation, chunks):
    """Check identity, parent and literal normalized substring (not semantic entailment)."""
    candidates = [c for c in chunks if c.document_id == citation.document_id
                  and c.source_name == citation.source_name]
    if citation.role == "document_review":
        return {"reference": citation.citation_id, "document_id": citation.document_id,
                "role": citation.role, "source_valid": bool(candidates), "quote_exact": None}
    parent = citation.parent_chunk_id or citation.chunk_id
    matched = [c for c in candidates if c.chunk_id == parent and c.page_number == citation.page_number]
    quote = norm(citation.matched_text)
    return {"reference": citation.citation_id, "document_id": citation.document_id,
            "role": citation.role, "claim_id": citation.claim_id,
            "source_name": citation.source_name, "parent_chunk_id": parent,
            "matched_text": citation.matched_text, "source_valid": bool(matched),
            "quote_exact": bool(quote and any(quote in norm(c.text) for c in matched))}


def run_gateway(data, chunks, top_k, method):
    from app.pipelines.comparison_pipelines import compare_all_approaches
    response = compare_all_approaches(complaint_text=data.complaint, chunks=chunks,
                                     top_k=top_k, run_llm=False, workflow_mode=method)
    trace = response.agent_trace
    if (not response.success or response.pipeline_version != PIPELINE_VERSION
            or response.architecture_version != ARCHITECTURES[method] or trace is None
            or (trace.routing is not None) != (method == "adaptive")
            or any(stage.status != "completed" for stage in trace.stages)
            or response.gateway.decision not in LABELS):
        raise ValueError("Unexpected pipeline version, workflow or verdict")
    recommendation = response.approaches["claimguard"]
    if recommendation.verdict != response.gateway.decision or recommendation.used_ollama:
        raise ValueError("Unexpected gateway recommendation")
    # All assessed candidates (initial + retry); not just displayed top two.
    docs = sorted({e.document_id for a in response.claim_assessments for e in a.evidence if e.document_id})
    return Outcome(verdict=response.gateway.decision,
                   citations=[check_citation(c, chunks) for c in recommendation.citation_details],
                   retrieved_document_ids=docs, trace=trace.model_dump(),
                   gateway=response.gateway.model_dump(),
                   retrieval_ms=sum(s.latency_ms for s in trace.stages if s.agent == "evidence_retrieval"),
                   generation_ms=0.0)


def run_method(method: str, data: InferenceInput, top_k: int) -> Outcome:
    if method not in (*ARCHITECTURES, "ordinary_llm", "basic_rag"):
        raise ValueError("Unknown method")
    # Do not even construct evidence chunks for the complaint-only baseline.
    chunks = [] if method == "ordinary_llm" else chunk_inputs(data)
    if method in ARCHITECTURES:
        return run_gateway(data, chunks, top_k, method)
    return run_baseline(data, chunks, top_k, method)
