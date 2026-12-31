import { test, before, after, mock } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";

process.env.JWT_SECRET = "phase9a-test-only-jwt-secret-not-for-production";
process.env.AI_SERVICE_KEY = "phase9a-test-only-service-key-not-for-production";
process.env.AI_SERVICE_URL = "http://phase9a-test.invalid";
const { default: app } = await import("../src/app.js");
const { default: Claim } = await import("../src/models/Claim.js");
const { default: EvidenceDocument } = await import("../src/models/Document.js");
const { default: User } = await import("../src/models/User.js");
const { default: jwt } = await import("jsonwebtoken");
const { publicClaim, revisionFilter, invalidateUpdate, activeRunFilter, PIPELINE_VERSION } = await import("../src/services/claimState.js");
const { UPLOAD_DIR, storedEvidencePath, validateEvidenceBytes, readStoredEvidence } = await import("../src/services/evidenceFiles.js");

const OWNER = "64b111111111111111111111";
const OTHER = "64b222222222222222222222";
const CLAIM = "64b333333333333333333333";
const token = (id) => jwt.sign({ userId: id }, process.env.JWT_SECRET, { algorithm: "HS256" });
const nativeFetch = global.fetch;
let server, url;
before(async () => {
  server = app.listen(0, "127.0.0.1");
  await new Promise(resolve => server.once("listening", resolve));
  url = `http://127.0.0.1:${server.address().port}`;
});
after(async () => { await new Promise(resolve => server.close(resolve)); });

const snapshot = (extras = {}) => ({
  _id: CLAIM, user: OWNER, complaintText: "The television stopped working.", documents: [],
  inputRevision: 0, latestVerification: null, status: "submitted", verificationRunId: null,
  ...extras,
  async populate() { return this; },
  toObject() {
    const { populate, toObject, ...plain } = this;
    return plain;
  },
});
const authHeaders = (id = OWNER) => ({ Authorization: `Bearer ${token(id)}` });
function stubAuth(ctx, claim = snapshot()) {
  ctx.mock.method(User, "findById", async id => ({ _id: id, role: "consumer" }));
  ctx.mock.method(Claim, "findById", async () => claim);
}
function multipart(files) {
  const form = new FormData();
  form.append("documentType", "service_report");
  for (const [name, contents, type] of files) form.append("files", new Blob([contents], { type }), name);
  return form;
}
const aiResult = {
  success: true, pipeline_version: PIPELINE_VERSION, claim_count: 1,
  total_indexed_chunks: 0, gateway: { decision: "INSUFFICIENT", recommended_action: "ABSTAIN_REQUEST_EVIDENCE" },
  claim_assessments: [], approaches: {},
};

test("revision invalidation hides legacy/stale current results", () => {
  const legacy = snapshot({ status: "verified", latestVerification: { gateway: { decision: "SUFFICIENT" } } });
  assert.equal(publicClaim(legacy).latestVerification, null);
  assert.equal(publicClaim(legacy).status, "submitted");
  const stale = snapshot({ inputRevision: 2, status: "verified",
    latestVerification: { pipelineVersion: PIPELINE_VERSION, inputRevision: 1 } });
  assert.equal(publicClaim(stale).latestVerification, null);
  const current = snapshot({ inputRevision: 2, latestVerification: { pipelineVersion: PIPELINE_VERSION, inputRevision: 2 } });
  assert.ok(publicClaim(current).latestVerification);
});

test("atomic update clears verification, increments revision, and guards previous run", () => {
  const update = invalidateUpdate({ $set: { complaintText: "New complaint" }, $pull: { documents: "doc" } });
  assert.equal(update.$inc.inputRevision, 1);
  assert.equal(update.$set.latestVerification, null);
  assert.equal(update.$set.verificationRunId, null);
  assert.equal(update.$set.complaintText, "New complaint");
  assert.deepEqual(revisionFilter(0), { $or: [{ inputRevision: 0 }, { inputRevision: { $exists: false } }] });
  assert.deepEqual(activeRunFilter(snapshot({ inputRevision: 3 }), "old"),
    { _id: CLAIM, inputRevision: 3, verificationRunId: "old", status: "analyzing" });
});

test("unsafe stored paths, wrong signatures, empty/binary text are rejected", () => {
  for (const name of ["../secret.txt", "/etc/secret.txt", "C:\\Users\\secret.txt", "..", "nested/a.pdf"]) {
    assert.throws(() => storedEvidencePath(name));
  }
  assert.throws(() => validateEvidenceBytes(Buffer.from("plain text"), "fake.pdf"));
  assert.throws(() => validateEvidenceBytes(Buffer.from("plain text"), "fake.docx"));
  assert.throws(() => validateEvidenceBytes(Buffer.from([0, 1, 2]), "bad.txt"));
  assert.equal(validateEvidenceBytes(Buffer.from("TV malfunctioned."), "good.txt"), ".txt");
});

test("confined filesystem read, symlink denied", async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "claim9a-"));
  try {
    await fs.writeFile(path.join(dir, "ok.txt"), "text");
    assert.equal((await readStoredEvidence("ok.txt", dir)).toString(), "text");
    // Symlink creation may need privileges on Windows; traversal checks still run.
    try {
      await fs.symlink(path.join(dir, "ok.txt"), path.join(dir, "link.txt"));
      await assert.rejects(readStoredEvidence("link.txt", dir));
    } catch (err) {
      if (!["EPERM", "EACCES", "ENOSYS"].includes(err.code)) throw err;
    }
  } finally { await fs.rm(dir, { recursive: true, force: true }); }
});

test("missing JWT rejected", async () => {
  const response = await nativeFetch(`${url}/api/claims/${CLAIM}`);
  assert.equal(response.status, 401);
});

test("cross-owner upload denied before Multer writes", async ctx => {
  stubAuth(ctx);
  const beforeFiles = new Set(await fs.readdir(UPLOAD_DIR));
  const response = await nativeFetch(`${url}/api/claims/${CLAIM}/documents`, {
    method: "POST", headers: authHeaders(OTHER), body: multipart([["report.txt", "fixture", "text/plain"]]),
  });
  assert.equal(response.status, 403);
  assert.deepEqual(new Set(await fs.readdir(UPLOAD_DIR)), beforeFiles);
});

test("invalid file upload cleaned without attaching a record", async ctx => {
  stubAuth(ctx);
  ctx.mock.method(EvidenceDocument, "deleteMany", async () => ({ deletedCount: 0 }));
  const create = ctx.mock.method(EvidenceDocument, "create", async () => { throw Error("must not be called"); });
  const beforeFiles = new Set(await fs.readdir(UPLOAD_DIR));
  const response = await nativeFetch(`${url}/api/claims/${CLAIM}/documents`, {
    method: "POST", headers: authHeaders(), body: multipart([["fake.pdf", "not a PDF", "application/pdf"]]),
  });
  assert.equal(response.status, 400);
  assert.equal(create.mock.callCount(), 0);
  assert.deepEqual(new Set(await fs.readdir(UPLOAD_DIR)), beforeFiles);
});

test("partial upload failure removes staged rows and files", async ctx => {
  stubAuth(ctx);
  let created = 0;
  ctx.mock.method(EvidenceDocument, "create", async record => {
    created += 1;
    if (created === 2) throw new Error("simulated database failure");
    return { toPublicJSON: () => ({ id: record._id }) };
  });
  const rollback = ctx.mock.method(EvidenceDocument, "deleteMany", async () => ({ deletedCount: 1 }));
  const attach = ctx.mock.method(Claim, "findOneAndUpdate", async () => { throw Error("must not attach"); });
  ctx.mock.method(global, "fetch", async (address, options) => {
    assert.equal(address, "http://phase9a-test.invalid/api/extract");
    assert.equal(options.headers["X-ClaimGuard-Service-Key"], process.env.AI_SERVICE_KEY);
    assert.ok(options.body instanceof FormData);
    return new Response(JSON.stringify({ success: true, full_text: "test", chunks: [] }), { status: 200 });
  });
  const beforeFiles = new Set(await fs.readdir(UPLOAD_DIR));
  const response = await nativeFetch(`${url}/api/claims/${CLAIM}/documents`, {
    method: "POST", headers: authHeaders(),
    body: multipart([["a.txt", "fixture a", "text/plain"], ["b.txt", "fixture b", "text/plain"]]),
  });
  assert.equal(response.status, 500);
  assert.equal(created, 2);
  assert.equal(rollback.mock.callCount(), 1);
  assert.equal(rollback.mock.calls[0].arguments[0]._id.$in.length, 2);
  assert.equal(attach.mock.callCount(), 0);
  assert.deepEqual(new Set(await fs.readdir(UPLOAD_DIR)), beforeFiles);
  assert.equal((await response.json()).message, "The request could not be completed. Check server logs.");
});

test("complaint update atomically invalidates verification", async ctx => {
  stubAuth(ctx, snapshot({ inputRevision: 4 }));
  ctx.mock.method(Claim, "findOneAndUpdate", async (filter, update) => {
    assert.equal(filter.inputRevision, 4);
    assert.equal(update.$set.latestVerification, null);
    assert.equal(update.$inc.inputRevision, 1);
    return snapshot({ inputRevision: 5, complaintText: update.$set.complaintText });
  });
  const r = await nativeFetch(`${url}/api/claims/${CLAIM}`, {
    method: "PATCH", headers: { ...authHeaders(), "Content-Type": "application/json" },
    body: JSON.stringify({ complaintText: "Updated complaint text for this case." }),
  });
  assert.equal(r.status, 200);
  assert.equal((await r.json()).claim.inputRevision, 5);
});

test("stale verification completion rejected by revision/run guard", async ctx => {
  stubAuth(ctx, snapshot({ inputRevision: 5 }));
  ctx.mock.method(EvidenceDocument, "find", async () => []);
  let runId;
  let count = 0;
  ctx.mock.method(Claim, "findOneAndUpdate", async (filter, update) => {
    count++;
    if (count === 1) {
      assert.equal(filter.$and[0].inputRevision, 5);
      runId = update.$set.verificationRunId;
      return snapshot({ inputRevision: 5, verificationRunId: runId, status: "analyzing" });
    }
    assert.equal(filter.inputRevision, 5);
    assert.equal(filter.verificationRunId, runId);
    assert.equal(update.$set.latestVerification.inputRevision, 5);
    return null; // Simulate revision changed by an independent evidence mutation.
  });
  const reset = ctx.mock.method(Claim, "updateOne", async (filter) => {
    assert.equal(filter.inputRevision, 5);
    assert.equal(filter.verificationRunId, runId);
    return { matchedCount: 0 };
  });
  ctx.mock.method(global, "fetch", async () => new Response(JSON.stringify(aiResult), { status: 200 }));
  const r = await nativeFetch(`${url}/api/claims/${CLAIM}/verify`, {
    method: "POST", headers: { ...authHeaders(), "Content-Type": "application/json" },
    body: JSON.stringify({ runLlm: false, topK: 4 }),
  });
  assert.equal(r.status, 409);
  assert.equal(count, 2);
  assert.equal(reset.mock.callCount(), 1);
});

test("legacy verification endpoint requires re-verification", async ctx => {
  stubAuth(ctx, snapshot({ status: "verified", latestVerification: { gateway: { decision: "SUFFICIENT" } } }));
  const r = await nativeFetch(`${url}/api/claims/${CLAIM}/verification`, { headers: authHeaders() });
  assert.equal(r.status, 404);
});

test("invalid runLlm type rejected before verification begins", async ctx => {
  stubAuth(ctx);
  const r = await nativeFetch(`${url}/api/claims/${CLAIM}/verify`, {
    method: "POST", headers: { ...authHeaders(), "Content-Type": "application/json" },
    body: JSON.stringify({ runLlm: "false" }),
  });
  assert.equal(r.status, 400);
});

test("valid upload attaches all staged records and invalidates old verification", async ctx => {
  stubAuth(ctx, snapshot({ inputRevision: 6 }));
  const names = [];
  ctx.mock.method(EvidenceDocument, "create", async record => {
    names.push(record.storedName);
    assert.equal(record.extractionStatus, "extracted");
    return { toPublicJSON: () => ({ id: record._id }) };
  });
  ctx.mock.method(Claim, "findOneAndUpdate", async (filter, update) => {
    assert.equal(filter.inputRevision, 6);
    assert.equal(update.$push.documents.$each.length, 1);
    assert.equal(update.$set.latestVerification, null);
    assert.equal(update.$inc.inputRevision, 1);
    return snapshot({ inputRevision: 7 });
  });
  ctx.mock.method(global, "fetch", async (_address, options) => {
    const id = options.body.get("document_id");
    assert.ok(id);
    assert.equal(await options.body.get("file").text(), "Test service evidence.");
    return new Response(JSON.stringify({ success: true, full_text: "Test service evidence.", chunks: [
      { document_id: id, chunk_id: id + "_1", text: "Test service evidence." },
    ] }), { status: 200 });
  });
  try {
    const r = await nativeFetch(`${url}/api/claims/${CLAIM}/documents`, {
      method: "POST", headers: authHeaders(), body: multipart([["ok.txt", "Test service evidence.", "text/plain"]]),
    });
    assert.equal(r.status, 201);
    assert.equal((await r.json()).inputRevision, 7);
    assert.equal(names.length, 1);
  } finally {
    for (const name of names) await fs.unlink(path.join(UPLOAD_DIR, name)).catch(() => {});
  }
});

test("valid verification completion saves matching run and revision", async ctx => {
  stubAuth(ctx, snapshot({ inputRevision: 8 }));
  ctx.mock.method(EvidenceDocument, "find", async () => []);
  let runId;
  let calls = 0;
  ctx.mock.method(Claim, "findOneAndUpdate", async (filter, update) => {
    if (++calls === 1) {
      runId = update.$set.verificationRunId;
      assert.equal(filter.$and[0].inputRevision, 8);
      return snapshot({ status: "analyzing", inputRevision: 8, verificationRunId: runId });
    }
    assert.equal(filter.verificationRunId, runId);
    assert.equal(filter.inputRevision, 8);
    assert.equal(update.$set.latestVerification.pipelineVersion, PIPELINE_VERSION);
    assert.equal(update.$set.latestVerification.inputRevision, 8);
    assert.equal(update.$set.latestVerification.architectureVersion, "phase-9b-v1");
    assert.equal(update.$set.latestVerification.agentTrace.stages.length, 4);
    return snapshot({ inputRevision: 8, ...update.$set });
  });
  const agentTrace = { run_id: "a".repeat(32), total_latency_ms: 4, stages:
    ["claim_analysis", "evidence_retrieval", "evidence_verification", "decision_recommendation"]
      .map(agent => ({ agent, status: "completed", latency_ms: 1 })) };
  ctx.mock.method(global, "fetch", async () => new Response(JSON.stringify({
    ...aiResult, architecture_version: "phase-9b-v1", agent_trace: agentTrace,
  }), { status: 200 }));
  const r = await nativeFetch(`${url}/api/claims/${CLAIM}/verify`, {
    method: "POST", headers: { ...authHeaders(), "Content-Type":"application/json" },
    body: JSON.stringify({ runLlm: false }),
  });
  assert.equal(r.status, 200);
  const result = await r.json();
  assert.equal(result.claim.status, "needs_evidence");
  assert.equal(result.claim.latestVerification.inputRevision, 8);
  assert.deepEqual(result.claim.latestVerification.agentTrace, agentTrace);
  assert.equal(calls, 2);
});

test("document deletion detaches the matching claim reference before cleanup", async ctx => {
  const docId = "64b444444444444444444444";
  stubAuth(ctx, snapshot({ inputRevision: 2, documents: [docId] }));
  let detached = false;
  const doc = { _id: docId, storedName: "phase9a-test-nonexistent.txt",
    async deleteOne() { assert.ok(detached); } };
  ctx.mock.method(EvidenceDocument, "findOne", async filter => {
    assert.equal(filter.claim, CLAIM);
    assert.equal(filter._id, docId);
    return doc;
  });
  ctx.mock.method(Claim, "findOneAndUpdate", async (filter, update) => {
    assert.equal(filter.inputRevision, 2);
    assert.equal(update.$pull.documents, docId);
    assert.equal(update.$set.latestVerification, null);
    detached = true;
    return snapshot({ inputRevision: 3 });
  });
  const r = await nativeFetch(`${url}/api/claims/${CLAIM}/documents/${docId}`, {
    method: "DELETE", headers: authHeaders(),
  });
  assert.equal(r.status, 200);
  assert.equal((await r.json()).inputRevision, 3);
});

test("invalid workflow mode rejected before starting verification", async ctx => {
  stubAuth(ctx);
  const start = ctx.mock.method(Claim, "findOneAndUpdate", async () => { throw Error("must not start"); });
  const response = await nativeFetch(`${url}/api/claims/${CLAIM}/verify`, {
    method: "POST", headers: { ...authHeaders(), "Content-Type":"application/json" },
    body: JSON.stringify({ runLlm: false, workflowMode: "unbounded" }),
  });
  assert.equal(response.status, 400);
  assert.equal(start.mock.callCount(), 0);
});

test("explicit adaptive mode is forwarded and a valid trace is revision guarded", async ctx => {
  stubAuth(ctx, snapshot({ inputRevision: 9 }));
  ctx.mock.method(EvidenceDocument, "find", async () => []);
  let runId, calls = 0;
  const agentTrace = {
    run_id: "b".repeat(32), total_latency_ms: 4,
    stages: ["claim_analysis","evidence_retrieval","evidence_verification","decision_recommendation"]
      .map(agent => ({ agent, status: "completed", latency_ms: 1 })),
    routing: { retry_limit: 1, retry_attempts: 0, initial_support_gaps: 1, remaining_support_gaps: 1,
      target_claim_ids: [], retry_top_k: 0, new_spans: 0, reverified_claims: 0, stop_reason: "no_evidence" },
  };
  ctx.mock.method(Claim, "findOneAndUpdate", async (filter, update) => {
    if (++calls === 1) {
      runId = update.$set.verificationRunId;
      return snapshot({ inputRevision: 9, ...update.$set });
    }
    assert.equal(filter.verificationRunId, runId);
    assert.equal(filter.inputRevision, 9);
    assert.equal(update.$set.latestVerification.architectureVersion, "phase-9c-v1");
    assert.deepEqual(update.$set.latestVerification.agentTrace, agentTrace);
    return snapshot({ inputRevision: 9, ...update.$set });
  });
  ctx.mock.method(global, "fetch", async (_address, options) => {
    assert.equal(JSON.parse(options.body).workflow_mode, "adaptive");
    return new Response(JSON.stringify({ ...aiResult, architecture_version: "phase-9c-v1",
      claim_assessments: [{ claim: { claim_id:"claim_1" }, verdict:"UNSUPPORTED" }], agent_trace: agentTrace }), { status:200 });
  });
  const response = await nativeFetch(`${url}/api/claims/${CLAIM}/verify`, {
    method:"POST",headers:{ ...authHeaders(),"Content-Type":"application/json" },
    body:JSON.stringify({runLlm:false,workflowMode:"adaptive"}),
  });
  assert.equal(response.status,200);
  assert.deepEqual((await response.json()).claim.latestVerification.agentTrace,agentTrace);
  assert.equal(calls,2);
});

test("explicit sequential selection cannot silently save a differently versioned result", async ctx => {
  stubAuth(ctx, snapshot({ inputRevision: 9 }));
  ctx.mock.method(EvidenceDocument, "find", async () => []);
  const start = ctx.mock.method(Claim, "findOneAndUpdate", async (_filter,update) =>
    snapshot({ inputRevision:9,...update.$set }));
  const reset = ctx.mock.method(Claim,"updateOne",async()=>({matchedCount:1}));
  ctx.mock.method(global,"fetch",async(_address,options)=>{
    assert.equal(JSON.parse(options.body).workflow_mode,"sequential");
    return new Response(JSON.stringify(aiResult),{status:200}); // legacy response, no architecture
  });
  const response=await nativeFetch(`${url}/api/claims/${CLAIM}/verify`,{
    method:"POST",headers:{...authHeaders(),"Content-Type":"application/json"},
    body:JSON.stringify({runLlm:false,workflowMode:"sequential"}),
  });
  assert.equal(response.status,502);
  assert.equal(start.mock.callCount(),1);
  assert.equal(reset.mock.callCount(),1);
});
