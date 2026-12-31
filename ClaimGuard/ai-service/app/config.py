import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

AI_SERVICE_HOST = os.getenv("AI_SERVICE_HOST", "127.0.0.1")
AI_SERVICE_PORT = int(os.getenv("AI_SERVICE_PORT", "8000"))

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5000,http://localhost:5173").split(",")
    if origin.strip()
]

DEFAULT_CHUNK_SIZE = int(os.getenv("DEFAULT_CHUNK_SIZE", "450"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("DEFAULT_CHUNK_OVERLAP", "80"))

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "4"))

NLI_MODEL = os.getenv("NLI_MODEL", "cross-encoder/nli-MiniLM2-L6-H768")
GATEWAY_HIGH_THRESHOLD = float(os.getenv("GATEWAY_HIGH_THRESHOLD", "0.60"))
GATEWAY_LOW_THRESHOLD = float(os.getenv("GATEWAY_LOW_THRESHOLD", "0.40"))
GATEWAY_CONTRADICTION_THRESHOLD = float(os.getenv("GATEWAY_CONTRADICTION_THRESHOLD", "0.55"))

VECTOR_STORE_DIR = BASE_DIR / "vector_store"
VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
