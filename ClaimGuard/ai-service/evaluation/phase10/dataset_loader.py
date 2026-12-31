"""Validate the consumer CSV contract; expose only data needed for inference."""
import csv
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

from .config import DEVELOPMENT_SPLITS, TEST_SPLITS, LABEL_MAP, DOCUMENT_TYPES, STANDARD_TYPES

CASE_FIELDS = {"case_id", "complaint_text", "ground_truth_sufficiency_label", "split", "evidence_count"}
DOC_FIELDS = {"case_id", "evidence_id", "file_name", "evidence_type", "evidence_text", "split"}


@dataclass(frozen=True)
class Document:
    evidence_id: str
    filename: str
    document_type: str
    text: str


@dataclass(frozen=True)
class InferenceInput:
    complaint: str
    documents: tuple[Document, ...]


@dataclass(frozen=True)
class Case:
    case_id: str
    split: str
    label: str
    data: InferenceInput
    relevant_ids: tuple[str, ...] | None


def read_csv(path: Path, required: set[str]) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)) or not required <= set(headers):
            raise ValueError(f"{path.name}: missing or duplicate CSV columns")
        rows = list(reader)
        if any(None in row or any(v is None for v in row.values()) for row in rows):
            raise ValueError(f"{path.name}: malformed CSV row")
        return rows


def complaint_fingerprint(text: str) -> str:
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def identity(row: dict, key: str, max_length: int = 128) -> str:
    value = row[key].strip()
    if not value or len(value) > max_length or any(ord(c) < 32 for c in value):
        raise ValueError(f"Invalid {key}")
    return value


def load_data(cases_path: Path, evidence_path: Path) -> list[Case]:
    rows = read_csv(cases_path, CASE_FIELDS)
    by_id = {}
    fingerprints = {}
    docs = {}
    seen_docs = set()
    for row in rows:
        cid = identity(row, "case_id")
        if cid in by_id:
            raise ValueError(f"Duplicate case ID: {cid}")
        split = row["split"].strip()
        if split not in DEVELOPMENT_SPLITS | TEST_SPLITS:
            raise ValueError(f"Unknown split for {cid}")
        complaint = row["complaint_text"].strip()
        if not 10 <= len(complaint) <= 10000:
            raise ValueError(f"Complaint length out of range: {cid}")
        fingerprint = complaint_fingerprint(complaint)
        if fingerprint in fingerprints and fingerprints[fingerprint] != split:
            raise ValueError("Exact normalized complaint appears across splits")
        fingerprints[fingerprint] = split
        if row["ground_truth_sufficiency_label"].strip() not in LABEL_MAP:
            raise ValueError(f"Unknown gold label: {cid}")
        by_id[cid] = row
        docs[cid] = []
    for row in read_csv(evidence_path, DOC_FIELDS):
        cid = identity(row, "case_id")
        eid = identity(row, "evidence_id")
        if cid not in by_id or eid in seen_docs or row["split"].strip() != by_id[cid]["split"].strip():
            raise ValueError("Unknown case, duplicate evidence ID or evidence split mismatch")
        seen_docs.add(eid)
        text = row["evidence_text"].strip()
        if not text or len(text) > 250000:
            raise ValueError(f"Empty or oversized evidence: {eid}")
        name = identity(row, "file_name", 512)
        raw_type = row["evidence_type"].strip().lower()
        dtype = DOCUMENT_TYPES.get(raw_type, raw_type if raw_type in STANDARD_TYPES else "other")
        docs[cid].append(Document(eid, name, dtype, text))
    cases = []
    for cid, row in by_id.items():
        count = int(row["evidence_count"])
        if count != len(docs[cid]):
            raise ValueError(f"Evidence count mismatch: {cid}")
        relevant = None
        if row.get("gold_relevant_evidence_ids", "").strip():
            parsed = json.loads(row["gold_relevant_evidence_ids"])
            if (not isinstance(parsed, list) or any(not isinstance(x, str) for x in parsed)
                    or len(set(parsed)) != len(parsed)
                    or not set(parsed) <= {doc.evidence_id for doc in docs[cid]}):
                raise ValueError(f"Invalid relevant evidence annotation: {cid}")
            relevant = tuple(parsed)
        cases.append(Case(cid, row["split"].strip(), LABEL_MAP[row["ground_truth_sufficiency_label"].strip()],
                          InferenceInput(row["complaint_text"].strip(), tuple(docs[cid])), relevant))
    if not cases:
        raise ValueError("Dataset contains no cases")
    return cases


def select_cases(cases, split, purpose, limit, seed, exclusions=(), acknowledged=False):
    """Only development can be sampled; all final splits are evaluated in full."""
    if limit < 0:
        raise ValueError("Limit must be nonnegative")
    if purpose == "development":
        if split not in DEVELOPMENT_SPLITS:
            raise ValueError("Development mode cannot select a test or holdout split")
    elif purpose in {"retrospective", "independent"}:
        if split not in TEST_SPLITS or limit != 0 or not acknowledged:
            raise ValueError("Test evaluation requires a full split and explicit acknowledgement")
    else:
        raise ValueError("Unknown experiment purpose")
    chosen = sorted((c for c in cases if c.split == split), key=lambda c: c.case_id)
    if not chosen:
        raise ValueError("Selected split is empty")
    if purpose == "independent":
        if not exclusions:
            raise ValueError("Independent evaluation requires prior case exclusion CSV(s)")
        ids, texts = set(), set()
        for path in exclusions:
            rows = read_csv(path, {"case_id", "complaint_text"})
            if not rows:
                raise ValueError("Empty exclusion CSV")
            ids.update(identity(row, "case_id") for row in rows)
            texts.update(complaint_fingerprint(row["complaint_text"]) for row in rows)
        if any(c.case_id in ids or complaint_fingerprint(c.data.complaint) in texts for c in chosen):
            raise ValueError("Independent holdout overlaps prior cases by ID or exact complaint")
    rng = random.Random(seed)
    rng.shuffle(chosen)
    return chosen[:limit] if limit else chosen
