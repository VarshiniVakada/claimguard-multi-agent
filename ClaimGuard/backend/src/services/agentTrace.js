// Phase 9A results remain valid at the same input revision; do not fabricate
// a trace for a verification performed before the four-agent architecture.
export const ARCHITECTURE_VERSION = "phase-9b-v1";
const AGENTS = [
  "claim_analysis",
  "evidence_retrieval",
  "evidence_verification",
  "decision_recommendation",
];
const isLatency = value => Number.isSafeInteger(value) && value >= 0;
const invalid = () => Object.assign(
  new Error("AI service returned an invalid agent execution trace."), { statusCode: 502 },
);

export function verifiedAgentTrace(aiResult) {
  const version = aiResult.architecture_version;
  const trace = aiResult.agent_trace;
  if (version == null && trace == null) return {};
  if (version !== ARCHITECTURE_VERSION || !trace ||
      typeof trace.run_id !== "string" || !/^[a-f0-9]{32}$/.test(trace.run_id) ||
      !isLatency(trace.total_latency_ms) ||
      !Array.isArray(trace.stages) || trace.stages.length !== AGENTS.length ||
      !trace.stages.every((step, index) =>
        step?.agent === AGENTS[index] && step.status === "completed" && isLatency(step.latency_ms)
      )) {
    throw invalid();
  }
  if (trace.stages.reduce((sum, step) => sum + step.latency_ms, 0) > trace.total_latency_ms) {
    throw invalid();
  }
  // Only persist the defined operational metadata, never arbitrary agent logs.
  return {
    architectureVersion: version,
    agentTrace: {
      run_id: trace.run_id,
      total_latency_ms: trace.total_latency_ms,
      stages: trace.stages.map(({ agent, status, latency_ms }) => ({ agent, status, latency_ms })),
    },
  };
}
