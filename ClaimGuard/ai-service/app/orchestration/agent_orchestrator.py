"""Four agents, with an optional bounded feedback pass over unresolved claims."""
import logging
import time
from dataclasses import dataclass
from typing import Callable

from app.agents.base_agent import AgentInputError, BaseAgent
from app.agents.claim_analysis_agent import ClaimAnalysisAgent
from app.agents.evidence_retrieval_agent import EvidenceRetrievalAgent
from app.agents.evidence_verification_agent import EvidenceVerificationAgent
from app.agents.decision_recommendation_agent import DecisionRecommendationAgent
from app.models.schemas import AdaptiveRoutingTrace, AgentTrace, AgentTraceStep, TextChunk
from app.orchestration.contracts import (
    ClaimAnalysisInput, ClaimAnalysisOutput, EvidenceRetrievalInput, EvidenceRetrievalOutput,
    EvidenceVerificationInput, EvidenceVerificationOutput, DecisionInput, DecisionOutput,
)
from app.orchestration.workflow_state import WorkflowState
from app.orchestration.routing_policy import (
    gap_count, has_conflict, plan_retry, novel_rows, merge_retrieval, merge_verification,
)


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

    def _invoke(self, state: WorkflowState, agent: BaseAgent, make_input: Callable, finish: Callable | None = None):
        started = time.perf_counter()
        try:
            result = agent.run(make_input())
            if finish is not None:
                result = finish(result)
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

    def _feedback(self, state: WorkflowState, complaint_text: str,
                  chunks: list[TextChunk], top_k: int) -> None:
        """At most one additional search and one additional verification.
        The final Decision Agent still runs only once, after all evidence is merged.
        """
        initial_gaps = gap_count(state.verification)
        plan = plan_retry(state.analysis.claims, state.retrieval, state.verification,
                          bool(chunks), top_k)
        attempts = new_spans = reverified = 0
        reason = plan.stop_reason
        if plan.targets:
            attempts = 1
            # A retry can only use the claims chosen by the deterministic policy.
            rows = self._invoke(state, self.retrieval, lambda: EvidenceRetrievalInput(
                claims=list(plan.targets), chunks=chunks, top_k=plan.top_k, mode="retry",
            ), finish=lambda result: novel_rows(state.retrieval, result, plan.targets))
            new_spans = sum(len(row.evidence) for row in rows)
            reverified = len(rows)
            if rows:
                retry_claims = {c.claim_id: c for c in plan.targets}
                state.verification = self._invoke(state, self.verification, lambda: EvidenceVerificationInput(
                    complaint_text=complaint_text, claims=[retry_claims[r.claim_id] for r in rows],
                    retrieved=rows, chunks=chunks, review_documents=False,
                ), finish=lambda result: merge_verification(state.verification, result, rows))
                state.retrieval = merge_retrieval(state.retrieval, rows)
                if has_conflict(state.verification):
                    reason = "retry_conflict_detected"
                elif gap_count(state.verification):
                    reason = "retry_budget_exhausted"
                else:
                    reason = "retry_completed"
            else:
                reason = "retry_no_new_spans"
        state.routing = AdaptiveRoutingTrace(
            retry_attempts=attempts, initial_support_gaps=initial_gaps,
            remaining_support_gaps=gap_count(state.verification),
            target_claim_ids=[c.claim_id for c in plan.targets],
            retry_top_k=plan.top_k, new_spans=new_spans,
            reverified_claims=reverified, stop_reason=reason,
        )
        logger.info("routing_complete run=%s retries=%d new_spans=%d reason=%s",
                    state.run_id, attempts, new_spans, reason)

    def run(self, complaint_text: str, chunks: list[TextChunk], top_k: int,
            run_llm: bool, *, adaptive: bool = False) -> WorkflowResult:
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
        if adaptive:
            self._feedback(state, complaint_text, chunks, top_k)
        state.decision = self._invoke(state, self.decision, lambda: DecisionInput(
            complaint_text=complaint_text, verified=state.verification,
            chunks=chunks, run_llm=run_llm,
        ))
        return WorkflowResult(
            analysis=state.analysis, retrieval=state.retrieval,
            verification=state.verification, decision=state.decision,
            trace=AgentTrace(run_id=state.run_id, stages=state.stages,
                             total_latency_ms=int((time.perf_counter() - started) * 1000),
                             routing=state.routing),
        )
