// Phase 9A/9B records remain valid at the same input revision. Never fabricate
// adaptive execution metadata for an older verification.
export const ARCHITECTURE_VERSION = "phase-9b-v1";
export const ADAPTIVE_ARCHITECTURE_VERSION = "phase-9c-v1";
const AGENTS = [
  "claim_analysis",
  "evidence_retrieval",
  "evidence_verification",
  "decision_recommendation",
];
const NO_RETRY = new Set([
  "no_factual_claims", "no_evidence", "all_claims_supported",
  "conflict_detected", "record_review_required", "search_exhausted",
]);
const WITH_NEW = new Set(["retry_completed", "retry_budget_exhausted", "retry_conflict_detected"]);
const isLatency = value => Number.isSafeInteger(value) && value >= 0;
const count = (value, max) => Number.isSafeInteger(value) && value >= 0 && value <= max;
const invalid = () => Object.assign(
  new Error("AI service returned an invalid agent execution trace."), { statusCode: 502 },
);

function verifiedRouting(data, gateway, claimAssessments) {
  if (!data || data.retry_limit !== 1 || !count(data.retry_attempts, 1) ||
      !count(data.initial_support_gaps, 100) || !count(data.remaining_support_gaps, data.initial_support_gaps) ||
      !Array.isArray(data.target_claim_ids) || data.target_claim_ids.length > Math.min(10, data.initial_support_gaps) ||
      data.target_claim_ids.some(id => typeof id !== "string" || !/^claim_[1-9][0-9]{0,3}$/.test(id)) ||
      new Set(data.target_claim_ids).size !== data.target_claim_ids.length ||
      !count(data.retry_top_k, 20) ||
      !count(data.reverified_claims, data.target_claim_ids.length) ||
      !count(data.new_spans, 8 * data.reverified_claims) ||
      data.new_spans < data.reverified_claims ||
      data.initial_support_gaps - data.remaining_support_gaps > data.reverified_claims) {
    throw invalid();
  }
  // Compare final routing metadata to the same verification response. No
  // arbitrary IDs or status strings are persisted as a claimed execution.
  if (!Array.isArray(claimAssessments) ||
      claimAssessments.filter(a => ["UNSUPPORTED", "PARTIALLY_SUPPORTED"].includes(a?.verdict)).length !== data.remaining_support_gaps ||
      data.initial_support_gaps > claimAssessments.length ||
      data.target_claim_ids.some(id => !claimAssessments.some(a => a?.claim?.claim_id === id))) {
    throw invalid();
  }
  const reason = data.stop_reason;
  if (!data.retry_attempts) {
    if (!NO_RETRY.has(reason) || data.retry_top_k !== 0 || data.target_claim_ids.length ||
        data.new_spans || data.reverified_claims ||
        data.remaining_support_gaps !== data.initial_support_gaps) throw invalid();
    if (reason === "no_factual_claims" && claimAssessments.length !== 0) throw invalid();
    if (reason === "record_review_required" && !gateway?.review_notes?.length) throw invalid();
    if (reason === "all_claims_supported" && (data.initial_support_gaps !== 0 || !claimAssessments.length)) throw invalid();
    if (["no_evidence", "search_exhausted"].includes(reason) && !data.initial_support_gaps) throw invalid();
  } else {
    if (!data.target_claim_ids.length || data.retry_top_k < 2) throw invalid();
    if (data.new_spans === 0) {
      if (reason !== "retry_no_new_spans") throw invalid();
    } else if (!WITH_NEW.has(reason) ||
               (reason === "retry_completed" && data.remaining_support_gaps !== 0) ||
               (reason === "retry_budget_exhausted" && data.remaining_support_gaps === 0)) {
      throw invalid();
    }
  }
  if (["conflict_detected", "retry_conflict_detected"].includes(reason) !== (gateway?.decision === "CONTRADICTORY")) {
    throw invalid();
  }
  return {
    retry_limit: data.retry_limit,
    retry_attempts: data.retry_attempts,
    initial_support_gaps: data.initial_support_gaps,
    remaining_support_gaps: data.remaining_support_gaps,
    target_claim_ids: [...data.target_claim_ids],
    retry_top_k: data.retry_top_k,
    new_spans: data.new_spans,
    reverified_claims: data.reverified_claims,
    stop_reason: reason,
  };
}

export function verifiedAgentTrace(aiResult) {
  const version = aiResult.architecture_version;
  const trace = aiResult.agent_trace;
  if (version == null && trace == null) return {};
  if (![ARCHITECTURE_VERSION, ADAPTIVE_ARCHITECTURE_VERSION].includes(version) || !trace ||
      typeof trace.run_id !== "string" || !/^[a-f0-9]{32}$/.test(trace.run_id) ||
      !isLatency(trace.total_latency_ms) || !Array.isArray(trace.stages)) {
    throw invalid();
  }
  let routing = null;
  let expected = AGENTS;
  if (version === ADAPTIVE_ARCHITECTURE_VERSION) {
    routing = verifiedRouting(trace.routing, aiResult.gateway, aiResult.claim_assessments);
    expected = [...AGENTS.slice(0, 3)];
    if (routing.retry_attempts) expected.push("evidence_retrieval");
    if (routing.reverified_claims) expected.push("evidence_verification");
    expected.push("decision_recommendation");
  } else if (trace.routing != null) {
    throw invalid();
  }
  if (trace.stages.length !== expected.length ||
      !trace.stages.every((step, index) =>
        step?.agent === expected[index] && step.status === "completed" && isLatency(step.latency_ms)
      ) || trace.stages.reduce((sum, step) => sum + step.latency_ms, 0) > trace.total_latency_ms) {
    throw invalid();
  }
  return {
    architectureVersion: version,
    agentTrace: {
      run_id: trace.run_id,
      total_latency_ms: trace.total_latency_ms,
      stages: trace.stages.map(({ agent, status, latency_ms }) => ({ agent, status, latency_ms })),
      ...(routing ? { routing } : {}),
    },
  };
}
