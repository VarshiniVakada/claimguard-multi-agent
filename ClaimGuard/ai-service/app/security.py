"""Trust boundary: only the backend (or an authorized local test client) may use AI routes."""
import hmac

from fastapi import Header, HTTPException

from app.config import AI_SERVICE_KEY


def require_service_key(x_claimguard_service_key: str | None = Header(default=None)) -> None:
    if len(AI_SERVICE_KEY) < 32:
        raise HTTPException(status_code=503, detail="AI service authentication is not configured.")
    supplied = x_claimguard_service_key or ""
    if not hmac.compare_digest(supplied.encode("utf-8"), AI_SERVICE_KEY.encode("utf-8")):
        raise HTTPException(status_code=401, detail="AI service authentication required.")
