import test from "node:test";
import assert from "node:assert/strict";
import { verifiedAgentTrace, ARCHITECTURE_VERSION } from "../src/services/agentTrace.js";

function result() {
  return {
    architecture_version: ARCHITECTURE_VERSION,
    agent_trace: {
      run_id: "1".repeat(32), total_latency_ms: 8,
      stages: ["claim_analysis", "evidence_retrieval", "evidence_verification", "decision_recommendation"]
        .map(agent => ({ agent, status: "completed", latency_ms: 2 })),
    },
  };
}

test("Phase 9A response is accepted without an invented agent trace", () => {
  assert.deepEqual(verifiedAgentTrace({}), {});
});

test("trace is persisted with only allowlisted operational fields", () => {
  const data = result();
  data.agent_trace.sensitive = "not stored";
  data.agent_trace.stages[0].text = "not stored";
  const actual = verifiedAgentTrace(data);
  assert.deepEqual(actual, { architectureVersion: ARCHITECTURE_VERSION, agentTrace: result().agent_trace });
});

test("invalid, failed, duplicate, reordered or incomplete traces fail closed", () => {
  const mutate = [
    r => { r.architecture_version = "unknown"; },
    r => { delete r.agent_trace; },
    r => { delete r.architecture_version; },
    r => { r.agent_trace.run_id = "not-a-run"; },
    r => { r.agent_trace.stages.pop(); },
    r => { r.agent_trace.stages[1] = r.agent_trace.stages[0]; },
    r => { r.agent_trace.stages.reverse(); },
    r => { r.agent_trace.stages[2].status = "failed"; },
    r => { r.agent_trace.stages[2].latency_ms = -1; },
    r => { r.agent_trace.total_latency_ms = 1; },
  ];
  for (const change of mutate) {
    const data = result();
    change(data);
    assert.throws(() => verifiedAgentTrace(data), { statusCode: 502 });
  }
});
