"""Per-request state; never shared between requests or persisted by agents."""
from dataclasses import dataclass, field
from uuid import uuid4

from app.models.schemas import AdaptiveRoutingTrace, AgentTraceStep
from app.orchestration.contracts import (
    ClaimAnalysisOutput, EvidenceRetrievalOutput, EvidenceVerificationOutput, DecisionOutput,
)

# Legacy sequential scoring entry point remains available to evaluation scripts.
ARCHITECTURE_VERSION = "phase-9b-v1"
ADAPTIVE_ARCHITECTURE_VERSION = "phase-9c-v1"


@dataclass
class WorkflowState:
    run_id: str = field(default_factory=lambda: uuid4().hex)
    stages: list[AgentTraceStep] = field(default_factory=list)
    analysis: ClaimAnalysisOutput | None = None
    retrieval: EvidenceRetrievalOutput | None = None
    verification: EvidenceVerificationOutput | None = None
    decision: DecisionOutput | None = None
    routing: AdaptiveRoutingTrace | None = None
