import re
from threading import Lock
from typing import Dict, List, Tuple

import numpy as np

from app.config import NLI_MODEL

_nli_model = None
_nli_lock = Lock()
_label_index_map: Dict[str, int] = {}

# Normalize common consumer duration expressions so NLI recognizes equivalence
# (e.g., "12-month warranty" vs "1-year warranty")
_UNIT_NORMALIZATIONS = [
    (re.compile(r"\b12[\s-]+months?\b", re.IGNORECASE), "1-year"),
    (re.compile(r"\b24[\s-]+months?\b", re.IGNORECASE), "2-year"),
    (re.compile(r"\b36[\s-]+months?\b", re.IGNORECASE), "3-year"),
    (re.compile(r"\b6[\s-]+months?\b", re.IGNORECASE), "half-year"),
    (re.compile(r"\bone[\s-]+years?\b", re.IGNORECASE), "1-year"),
    (re.compile(r"\btwo[\s-]+years?\b", re.IGNORECASE), "2-year"),
    (re.compile(r"\bthree[\s-]+years?\b", re.IGNORECASE), "3-year"),
    (re.compile(r"\b1[\s-]+years?\b", re.IGNORECASE), "1-year"),
    (re.compile(r"\b2[\s-]+years?\b", re.IGNORECASE), "2-year"),
    (re.compile(r"\b3[\s-]+years?\b", re.IGNORECASE), "3-year"),
]


def normalize_nli_text(text: str) -> str:
    """Standardize equivalent duration phrases before NLI comparison."""
    normalized = text or ""
    for pattern, replacement in _UNIT_NORMALIZATIONS:
        normalized = pattern.sub(replacement, normalized)
    return normalized.strip()


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def get_nli_model():
    """Lazy-load and cache the NLI cross-encoder model and resolve its exact label mapping."""
    global _nli_model, _label_index_map
    if _nli_model is None:
        with _nli_lock:
            if _nli_model is None:
                from sentence_transformers import CrossEncoder

                model = CrossEncoder(NLI_MODEL)
                id2label = getattr(model.model.config, "id2label", {}) or {}
                resolved: Dict[str, int] = {}
                for idx, raw_label in id2label.items():
                    label = str(raw_label).lower()
                    if "entail" in label:
                        resolved["entailment"] = int(idx)
                    elif "contra" in label:
                        resolved["contradiction"] = int(idx)
                    elif "neutral" in label:
                        resolved["neutral"] = int(idx)

                if set(resolved) != {"contradiction", "entailment", "neutral"} or set(resolved.values()) != {0, 1, 2}:
                    raise RuntimeError("NLI model label mapping is ambiguous; configure a model with explicit NLI labels.")

                _label_index_map = resolved
                _nli_model = model
    return _nli_model, _label_index_map


def predict_nli_batch(pairs: List[Tuple[str, str]]) -> List[Dict[str, float | str]]:
    """
    Classify (premise=evidence, hypothesis=claim) pairs into entailment/contradiction/neutral.
    """
    if not pairs:
        return []

    model, label_map = get_nli_model()
    norm_pairs = [(normalize_nli_text(p), normalize_nli_text(h)) for p, h in pairs]
    raw_scores = np.asarray(model.predict(norm_pairs, apply_softmax=False), dtype=np.float32)
    if raw_scores.ndim == 1:
        raw_scores = raw_scores.reshape(1, -1)

    if raw_scores.shape != (len(pairs), 3) or not np.isfinite(raw_scores).all():
        raise RuntimeError("NLI returned invalid scores.")
    probs = _softmax(raw_scores)

    results: List[Dict[str, float | str]] = []
    for row in probs:
        ent = float(row[label_map["entailment"]])
        con = float(row[label_map["contradiction"]])
        neu = float(row[label_map["neutral"]])

        top_label = max(
            (("entailment", ent), ("contradiction", con), ("neutral", neu)),
            key=lambda item: item[1],
        )[0]

        results.append(
            {
                "label": top_label,
                "entailment": round(ent, 4),
                "contradiction": round(con, 4),
                "neutral": round(neu, 4),
            }
        )
    return results
