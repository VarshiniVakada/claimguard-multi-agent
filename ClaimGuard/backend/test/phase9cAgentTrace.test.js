import test from "node:test";
import assert from "node:assert/strict";
import { verifiedAgentTrace, ADAPTIVE_ARCHITECTURE_VERSION } from "../src/services/agentTrace.js";

const initial = ["claim_analysis", "evidence_retrieval", "evidence_verification"];
function result(kind = "new") {
  const stages = [...initial];
  if (kind !== "none") stages.push("evidence_retrieval");
  if (kind === "new" || kind === "conflict") stages.push("evidence_verification");
  stages.push("decision_recommendation");
  const resolved = ["new", "conflict"].includes(kind);
  return {
    architecture_version: ADAPTIVE_ARCHITECTURE_VERSION,
    gateway: { decision: kind === "conflict" ? "CONTRADICTORY" : resolved ? "SUFFICIENT" : "INSUFFICIENT" },
    claim_assessments: [{ claim: { claim_id: "claim_1" }, verdict: kind === "conflict" ? "CONTRADICTED" : resolved ? "SUPPORTED" : "UNSUPPORTED" }],
    agent_trace: {
      run_id: "a".repeat(32),
      total_latency_ms: stages.length * 2,
      stages: stages.map(agent => ({ agent, status: "completed", latency_ms: 2 })),
      routing: {
        retry_limit: 1, retry_attempts: kind === "none" ? 0 : 1,
        initial_support_gaps: 1, remaining_support_gaps: resolved ? 0 : 1,
        target_claim_ids: kind === "none" ? [] : ["claim_1"],
        retry_top_k: kind === "none" ? 0 : 12,
        new_spans: resolved ? 2 : 0,
        reverified_claims: resolved ? 1 : 0,
        stop_reason: kind === "none" ? "no_evidence" : kind === "empty" ? "retry_no_new_spans" :
          kind === "conflict" ? "retry_conflict_detected" : "retry_completed",
      },
    },
  };
}

test("adaptive routes accept only the matching four, five or six completed stages", () => {
  for (const kind of ["none", "empty", "new", "conflict"]) {
    const data = result(kind);
    assert.deepEqual(verifiedAgentTrace(data), {
      architectureVersion: ADAPTIVE_ARCHITECTURE_VERSION,
      agentTrace: data.agent_trace,
    });
  }
});

test("adaptive routing persists only allowlisted metadata", () => {
  const data = result();
  data.agent_trace.routing.reason_text = "private";
  data.agent_trace.stages[3].input = "private";
  assert.deepEqual(verifiedAgentTrace(data).agentTrace, result().agent_trace);
});

test("invalid routing budgets, IDs, counts, conflicts and stage order are rejected", () => {
  const mutate = [
    r => { r.agent_trace.routing.retry_limit = 3; },
    r => { r.agent_trace.routing.retry_attempts = 2; },
    r => { r.agent_trace.routing.new_spans = 9; },
    r => { r.agent_trace.routing.new_spans = 0; },
    r => { r.agent_trace.routing.target_claim_ids = ["untrusted text"]; },
    r => { r.agent_trace.routing.target_claim_ids = ["claim_2"]; },
    r => { r.agent_trace.routing.target_claim_ids = ["claim_1", "claim_1"]; },
    r => { r.agent_trace.routing.retry_top_k = 21; },
    r => { r.agent_trace.routing.remaining_support_gaps = 1; },
    r => { r.agent_trace.routing.initial_support_gaps = 0; },
    r => { r.agent_trace.routing.stop_reason = "unknown"; },
    r => { r.agent_trace.routing.stop_reason = "retry_conflict_detected"; },
    r => { r.gateway.decision = "CONTRADICTORY"; },
    r => { delete r.agent_trace.routing; },
    r => { r.agent_trace.stages.splice(4, 1); },
    r => { r.agent_trace.stages[4].status = "failed"; },
    r => { r.agent_trace.stages[3] = r.agent_trace.stages[4]; },
  ];
  for (const change of mutate) {
    const data = result();
    change(data);
    assert.throws(() => verifiedAgentTrace(data), { statusCode: 502 });
  }
});

test("sequential version cannot carry an invented adaptive routing trace", () => {
  const data = result("none");
  data.architecture_version = "phase-9b-v1";
  assert.throws(() => verifiedAgentTrace(data), { statusCode: 502 });
});
