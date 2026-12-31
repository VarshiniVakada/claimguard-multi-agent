from threading import Lock
from typing import List

import numpy as np

from app.config import EMBEDDING_MODEL

_model_instance = None
_model_lock = Lock()


def get_embedding_model():
    """Lazy-load and cache the Sentence Transformers model so startup stays instant."""
    global _model_instance
    if _model_instance is None:
        with _model_lock:
            if _model_instance is None:
                from sentence_transformers import SentenceTransformer

                _model_instance = SentenceTransformer(EMBEDDING_MODEL)
    return _model_instance


def encode_texts(texts: List[str]) -> np.ndarray:
    """Return L2-normalized float32 embeddings so inner product equals cosine similarity."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype=np.float32)
