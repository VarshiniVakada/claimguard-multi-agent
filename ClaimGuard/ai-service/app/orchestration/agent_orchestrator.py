"""Fixed four-stage workflow; no autonomous loops or dispatch by an LLM."""
import logging
import time
from dataclasses import dataclass
from typing import Callable

from app.agents.base_agent import AgentInputError, BaseAgent
from app.agents.claim_analysis_agent import ClaimAnalysisAgent
from app.agents.evidence_retrieval_agent import EvidenceRetrievalAgent
from app.agents.evidence_verification_agent import EvidenceVerificationAgent
from app.agents.decision_recommendation_agent import DecisionRecommendationAgent
from app.models.schemas import AgentTrace, AgentTraceStep, TextChunk
from app.orchestration.contracts import (
    ClaimAnalysisInput, ClaimAnalysisOutput, EvidenceRetrievalInput, EvidenceRetrievalOutput,
    EvidenceVerificationInput, EvidenceVerificationOutput, DecisionInput, DecisionOutput,
)
from app.orchestration.workflow_state import WorkflowState

logger = logging.getLogger("uvicorn.error.claimguard.agents")


class AgentExecutionError(RuntimeError):
    """Sanitized runtime failure; no complaint or evidence in the error message."""
    def __init__(self, state: WorkflowState, agent: str):
        super().__init__(f"Verification stage failed: {agent}")
        self.run_id = state.run_id
        self.agent = agent
        self.stages = tuple(state.stages)


@dataclass(frozen=True)
class WorkflowResult:
    analysis: ClaimAnalysisOutput
    retrieval: EvidenceRetrievalOutput
    verification: EvidenceVerificationOutput
    decision: DecisionOutput
    trace: AgentTrace


class AgentOrchestrator:
    def __init__(
        self,
        analysis: ClaimAnalysisAgent,
        retrieval: EvidenceRetrievalAgent,
        verification: EvidenceVerificationAgent,
        decision: DecisionRecommendationAgent,
    ):
        self.analysis = analysis
        self.retrieval = retrieval
        self.verification = verification
        self.decision = decision

    @property
    def agents(self):
        return (self.analysis, self.retrieval, self.verification, self.decision)

    def _invoke(self, state: WorkflowState, agent: BaseAgent, make_input: Callable):
        started = time.perf_counter()
        try:
            result = agent.run(make_input())
        except Exception as exc:
            step = AgentTraceStep(agent=agent.name, status="failed",
                                  latency_ms=int((time.perf_counter() - started) * 1000))
            state.stages.append(step)
            # No exception strings, stack traces, document names or user text.
            logger.warning("agent_failed run=%s agent=%s latency_ms=%d",
                           state.run_id, agent.name, step.latency_ms)
            if isinstance(exc, AgentInputError):
                raise AgentInputError("Verification input exceeds an allowed limit.") from None
            raise AgentExecutionError(state, agent.name) from None
        step = AgentTraceStep(agent=agent.name, status="completed",
                              latency_ms=int((time.perf_counter() - started) * 1000))
        state.stages.append(step)
        logger.info("agent_completed run=%s agent=%s latency_ms=%d",
                    state.run_id, agent.name, step.latency_ms)
        return result

    def run(self, complaint_text: str, chunks: list[TextChunk], top_k: int,
            run_llm: bool) -> WorkflowResult:
        state = WorkflowState()
        started = time.perf_counter()
        state.analysis = self._invoke(state, self.analysis, lambda: ClaimAnalysisInput(
            complaint_text=complaint_text,
        ))
        state.retrieval = self._invoke(state, self.retrieval, lambda: EvidenceRetrievalInput(
            claims=state.analysis.claims, chunks=chunks, top_k=top_k,
        ))
        state.verification = self._invoke(state, self.verification, lambda: EvidenceVerificationInput(
            complaint_text=complaint_text, claims=state.analysis.claims,
            retrieved=state.retrieval.per_claim, chunks=chunks,
        ))
        state.decision = self._invoke(state, self.decision, lambda: DecisionInput(
            complaint_text=complaint_text, verified=state.verification,
            chunks=chunks, run_llm=run_llm,
        ))
        return WorkflowResult(
            analysis=state.analysis, retrieval=state.retrieval,
            verification=state.verification, decision=state.decision,
            trace=AgentTrace(run_id=state.run_id, stages=state.stages,
                             total_latency_ms=int((time.perf_counter() - started) * 1000)),
        )
