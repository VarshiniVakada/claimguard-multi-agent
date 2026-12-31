import { useEffect, useState, useRef } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  AlertCircle,
  AlertTriangle,
  ArrowLeft,
  Check,
  CheckCircle2,
  Clock,
  FileText,
  Loader2,
  Scale,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { api } from "../api/client";
import StatusBadge from "../components/StatusBadge";
import ScoreMeter from "../components/ScoreMeter";

const DOCUMENT_TYPES = [
  { value: "invoice", label: "Invoice / Receipt" },
  { value: "warranty", label: "Warranty Card" },
  { value: "bank_statement", label: "Bank / UPI Proof" },
  { value: "service_report", label: "Service Report" },
  { value: "delivery_log", label: "Delivery Log" },
  { value: "official_email", label: "Official Email" },
  { value: "chat_log", label: "Chat Log" },
  { value: "other", label: "Other Note" },
];

const formatDate = (value) => {
  if (!value) return "—";
  try {
    return new Date(value).toLocaleDateString("en-IN", {
      year: "numeric",
      month: "short",
      day: "numeric",
    });
  } catch {
    return "—";
  }
};

export default function ClaimDetailPage() {
  const { id } = useParams();
  const navigate = useNavigate();

  const [claim, setClaim] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  // Upload state
  const [files, setFiles] = useState([]);
  const [docType, setDocType] = useState("invoice");
  const [sourceLabel, setSourceLabel] = useState("");
  const [uploading, setUploading] = useState(false);

  // Verification state
  const [runLlm, setRunLlm] = useState(true);
  const [adaptive, setAdaptive] = useState(true);
  const [verifying, setVerifying] = useState(false);
  const [deletingEvidence, setDeletingEvidence] = useState(false);
  const requestSequence = useRef(0);
  const currentId = useRef(id);
  currentId.current = id;
  const busy = uploading || verifying || deletingEvidence;

  const loadClaim = async () => {
    const sequence = ++requestSequence.current;
    setError("");
    try {
      const res = await api.getClaim(id);
      if (currentId.current === id && sequence === requestSequence.current) setClaim(res.claim);
    } catch (err) {
      if (currentId.current === id && sequence === requestSequence.current) setError(err.message || "Could not load claim.");
    } finally {
      if (currentId.current === id && sequence === requestSequence.current) setLoading(false);
    }
  };

  useEffect(() => {
    setClaim(null);
    setLoading(true);
    setNotice("");
    setUploading(false);
    setVerifying(false);
    setDeletingEvidence(false);
    loadClaim();
    return () => { requestSequence.current++; };
  }, [id]);

  const handleUpload = async (e) => {
    e.preventDefault();
    if (busy || files.length === 0) return;
    setError("");
    setNotice("");
    setUploading(true);
    try {
      await api.uploadDocuments(id, { files, documentType: docType, sourceLabel });
      if (currentId.current !== id) return;
      setClaim(old => old ? { ...old, latestVerification: null, status: "submitted" } : old);
      setFiles([]);
      setSourceLabel("");
      e.target.reset();
      await loadClaim();
      setNotice("Document(s) uploaded. Re-run verification to include them in the Evidence Sufficiency Gateway.");
    } catch (err) {
      if (currentId.current === id) setError(err.message || "Upload failed.");
    } finally {
      if (currentId.current === id) setUploading(false);
    }
  };

  const handleDeleteDoc = async (docId, name) => {
    if (busy || !window.confirm(`Remove "${name}" from this claim?`)) return;
    setError("");
    setDeletingEvidence(true);
    try {
      await api.deleteDocument(id, docId);
      if (currentId.current !== id) return;
      setClaim(old => old ? { ...old, latestVerification: null, status: "submitted" } : old);
      await loadClaim();
      setNotice("Evidence changed. Re-run verification for the current revision.");
    } catch (err) {
      if (currentId.current === id) setError(err.message || "Could not remove document.");
    } finally {
      if (currentId.current === id) setDeletingEvidence(false);
    }
  };

  const handleVerify = async () => {
    if (busy) return;
    setError("");
    setNotice("");
    setVerifying(true);
    try {
      const res = await api.verifyClaim(id, { topK: 4, runLlm, workflowMode: adaptive ? "adaptive" : "sequential" });
      if (currentId.current !== id) return;
      // Refresh server state instead of trusting an older response snapshot.
      await loadClaim();
      setNotice(res.message);
    } catch (err) {
      if (currentId.current === id) {
        await loadClaim();
        setError(err.message || "Verification failed.");
      }
    } finally {
      if (currentId.current === id) setVerifying(false);
    }
  };

  const handleDeleteClaim = async () => {
    if (busy || !window.confirm("Permanently delete this claim and all attached files?")) return;
    try {
      await api.deleteClaim(id);
      navigate("/");
    } catch (err) {
      setError(err.message || "Could not delete claim.");
    }
  };

  if (loading) {
    return (
      <main className="container">
        <div className="card">Loading claim details...</div>
      </main>
    );
  }

  if (!claim) {
    return (
      <main className="container">
        <div className="alert alert-error">
          <AlertCircle size={16} />
          <span>{error || "Claim not found."}</span>
        </div>
        <Link to="/" className="btn btn-secondary">
          <ArrowLeft size={15} /> Back to Dashboard
        </Link>
      </main>
    );
  }

  const verification = !busy && claim.latestVerification?.pipelineVersion === "phase-9a-v1" &&
    claim.latestVerification?.inputRevision === (claim.inputRevision ?? 0) ? claim.latestVerification : null;
  const gateway = verification?.gateway;
  const guidance = verification?.resolutionGuidance;
  const approaches = verification?.approaches;
  const assessments = verification?.claimAssessments || [];

  const approachOrder = ["ordinary_llm", "basic_rag", "claimguard"];

  return (
    <main className="container">
      <div className="page-header">
        <div>
          <Link to="/" style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: "0.86rem", marginBottom: 8 }}>
            <ArrowLeft size={15} /> Back to Dashboard
          </Link>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <h1>{claim.title}</h1>
            <StatusBadge value={gateway?.decision || claim.status} />
          </div>
          <p className="subtitle">
            {claim.category} · Submitted {formatDate(claim.createdAt)}
          </p>
        </div>

        <button type="button" className="btn btn-danger btn-sm" onClick={handleDeleteClaim} disabled={busy}>
          <Trash2 size={14} /> Delete Claim
        </button>
      </div>

      {error && (
        <div className="alert alert-error">
          <AlertCircle size={16} />
          <span>{error}</span>
        </div>
      )}
      {notice && (
        <div className="alert alert-success">
          <CheckCircle2 size={16} />
          <span>{notice}</span>
        </div>
      )}

      {/* Top Grid: Complaint Details + Evidence & Run Controls */}
      <div className="detail-grid">
        <section className="card">
          <h2 className="card-title">
            <Scale size={18} /> Complaint Narrative
          </h2>
          <p style={{ margin: 0, whiteSpace: "pre-wrap", color: "var(--text)", fontSize: "0.94rem", lineHeight: 1.6 }}>
            {claim.complaintText}
          </p>

          <div className="meta-table">
            <div>
              <div className="meta-label">Merchant</div>
              <div className="meta-value">{claim.merchant || "—"}</div>
            </div>
            <div>
              <div className="meta-label">Order ID</div>
              <div className="meta-value">{claim.orderId || "—"}</div>
            </div>
            <div>
              <div className="meta-label">Claim Amount</div>
              <div className="meta-value">
                {claim.claimAmount != null
                  ? `${claim.currency || "INR"} ${Number(claim.claimAmount).toLocaleString()}`
                  : "—"}
              </div>
            </div>
            <div>
              <div className="meta-label">Purchase Date</div>
              <div className="meta-value">{formatDate(claim.purchaseDate)}</div>
            </div>
          </div>

          <div
            style={{
              marginTop: 20,
              padding: 14,
              borderRadius: "var(--radius-sm)",
              background: "var(--primary-soft)",
              border: "1px solid #bfdbfe",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 14,
              flexWrap: "wrap",
            }}
          >
            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: "0.86rem", fontWeight: 600, cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={runLlm}
                onChange={(e) => setRunLlm(e.target.checked)}
                disabled={busy}
              />
              Run full Ollama (`llama3.2:3b`) 3-approach comparison
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: "0.86rem", fontWeight: 600, cursor: "pointer" }}>
              <input type="checkbox" checked={adaptive} disabled={busy}
                onChange={(e) => setAdaptive(e.target.checked)} />
              Adaptive evidence search (max 1 retry)
            </label>

            <button
              type="button"
              className="btn btn-primary"
              onClick={handleVerify}
              disabled={busy}
            >
              {verifying ? (
                <>
                  <Loader2 size={16} className="spin" />
                  Verifying (30–60s with Ollama)...
                </>
              ) : (
                <>
                  <Sparkles size={16} />
                  {verification ? "Re-run Verification" : "Run ClaimGuard Verification"}
                </>
              )}
            </button>
          </div>
        </section>

        <section className="card">
          <h2 className="card-title">
            <FileText size={18} /> Attached Evidence ({claim.documents?.length || 0})
          </h2>

          {claim.documents?.length > 0 ? (
            claim.documents.map((doc) => (
              <div key={doc._id} className="doc-item">
                <div style={{ minWidth: 0 }}>
                  <div className="doc-name">{doc.originalName}</div>
                  <div className="doc-sub">
                    <StatusBadge value="other" label={doc.documentType} />
                    <StatusBadge value={doc.extractionStatus} />
                    {doc.extractionStatus === "extracted" && (
                      <span>{doc.extractedChunksCount} chunk(s)</span>
                    )}
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn-danger btn-sm"
                  onClick={() => handleDeleteDoc(doc._id, doc.originalName)}
                  title="Delete document"
                  disabled={busy}
                >
                  <Trash2 size={13} />
                </button>
              </div>
            ))
          ) : (
            <div className="alert alert-warning" style={{ fontSize: "0.83rem" }}>
              <AlertTriangle size={15} />
              <span>
                No supporting documents uploaded yet. Running verification now will trigger the Gateway's <strong>INSUFFICIENT</strong> abstention safeguard.
              </span>
            </div>
          )}

          <form onSubmit={handleUpload} style={{ marginTop: 16, paddingTop: 14, borderTop: "1px solid var(--border)" }}>
            <div style={{ fontSize: "0.83rem", fontWeight: 700, marginBottom: 8, display: "flex", alignItems: "center", gap: 6 }}>
              <Upload size={14} /> Upload Supporting Document(s)
            </div>
            <div className="form-group" style={{ marginBottom: 10 }}>
              <select className="form-control" value={docType} onChange={(e) => setDocType(e.target.value)}>
                {DOCUMENT_TYPES.map((dt) => (
                  <option key={dt.value} value={dt.value}>{dt.label}</option>
                ))}
              </select>
            </div>
            <div className="form-group" style={{ marginBottom: 10 }}>
              <input
                type="file"
                multiple
                accept=".pdf,.docx,.txt"
                className="form-control"
                onChange={(e) => setFiles(Array.from(e.target.files || []))}
              />
            </div>
            <div className="form-group" style={{ marginBottom: 10 }}>
              <input
                type="text"
                className="form-control"
                placeholder="Optional note (e.g., Service center report)"
                value={sourceLabel}
                onChange={(e) => setSourceLabel(e.target.value)}
              />
            </div>
            <button type="submit" className="btn btn-secondary btn-sm" disabled={busy || files.length === 0}>
              {uploading ? "Uploading..." : "Attach File(s)"}
            </button>
          </form>
        </section>
      </div>

      {/* Verification Results */}
      {verification && gateway && (
        <>
          <section className={`gateway-banner ${gateway.decision}`}>
            <div className="gateway-top">
              <div>
                <div style={{ fontSize: "0.78rem", fontWeight: 700, textTransform: "uppercase", color: "var(--text-muted)", letterSpacing: "0.05em" }}>
                  Core Research Contribution · Evidence Sufficiency Gateway
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 10, marginTop: 6, flexWrap: "wrap" }}>
                  <h2 style={{ margin: 0, fontSize: "1.45rem" }}>Decision: {gateway.decision}</h2>
                  <StatusBadge value={gateway.decision} label={gateway.recommended_action} />
                </div>
                <p className="subtitle" style={{ marginTop: 6, maxWidth: 720 }}>
                  {gateway.rationale}
                </p>
              </div>

              <div className="gateway-score-box">
                <div className="meta-label">Sufficiency Score (G)</div>
                <div className="gateway-score-num">
                  {Math.round(gateway.sufficiency_score * 100)}%
                </div>
                <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", marginTop: 4 }}>
                  {gateway.supported_claims} supported · {gateway.partially_supported_claims} partial ·{" "}
                  {gateway.contradicted_claims} contradicted · {gateway.unsupported_claims} unsupported
                </div>
              </div>
            </div>

            <div className="meters-grid">
              <ScoreMeter label="Sufficiency (G)" value={gateway.sufficiency_score} />
              <ScoreMeter label="Avg Support" value={gateway.avg_support_score} />
              <ScoreMeter label="Avg Reliability" value={gateway.avg_reliability_score} />
              <ScoreMeter label="Coverage" value={gateway.coverage_score} />
              <ScoreMeter label="Contradiction Risk" value={gateway.max_contradiction_risk} inverse />
            </div>

            {gateway.review_notes?.length > 0 && (
              <div className="alert alert-warning">
                <div><strong>Records requiring clarification (not confirmed contradictions)</strong>
                  <ul>{gateway.review_notes.map((note, i) => <li key={i}>{note}</li>)}</ul>
                </div>
              </div>
            )}
            {gateway.detected_conflicts?.length > 0 && (
              <div className="alert alert-error">
                <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
                <div>
                  <strong>Detected Contradictions & Mismatches</strong>
                  <ul className="clean-list">
                    {gateway.detected_conflicts.map((conflict, idx) => (
                      <li key={idx}>{conflict}</li>
                    ))}
                  </ul>
                </div>
              </div>
            )}

            <div className="two-col">
              <div className="card" style={{ boxShadow: "none", padding: 14 }}>
                <div style={{ fontSize: "0.86rem", fontWeight: 700, display: "flex", alignItems: "center", gap: 6 }}>
                  <ShieldCheck size={16} style={{ color: "var(--primary)" }} />
                  {guidance?.title || "Recommended Resolution"}
                </div>
                <ul className="clean-list">
                  {(guidance?.steps || []).map((step, i) => (
                    <li key={i}>{step}</li>
                  ))}
                </ul>
              </div>

              <div className="card" style={{ boxShadow: "none", padding: 14 }}>
                <div style={{ fontSize: "0.86rem", fontWeight: 700, display: "flex", alignItems: "center", gap: 6 }}>
                  <FileText size={16} style={{ color: "var(--warning)" }} />
                  Missing Evidence Checklist
                </div>
                {gateway.missing_evidence?.length > 0 ? (
                  <ul className="clean-list">
                    {gateway.missing_evidence.map((item, i) => (
                      <li key={i}>{item}</li>
                    ))}
                  </ul>
                ) : (
                  <p style={{ fontSize: "0.86rem", color: "var(--success)", margin: "8px 0 0" }}>
                    All key evidence categories are present.
                  </p>
                )}
              </div>
            </div>
          </section>

          {["phase-9b-v1", "phase-9c-v1"].includes(verification.architectureVersion) &&
            verification.agentTrace?.stages?.length >= 4 && (
            <section className="card" style={{ marginTop: 16 }}>
              <details open>
                <summary style={{ cursor: "pointer", fontWeight: 700 }}>
                  {verification.architectureVersion === "phase-9c-v1" ? "Adaptive" : "Sequential"} four-agent workflow
                  {" · "}{Math.round(verification.agentTrace.total_latency_ms)} ms
                </summary>
                {verification.agentTrace.routing && (() => {
                  const route = verification.agentTrace.routing;
                  const reasons = {
                    no_factual_claims: "No factual claims to search.",
                    no_evidence: "No attached evidence spans are available to search.",
                    all_claims_supported: "All factual claims have claim-level support; no retry needed.",
                    conflict_detected: "Conflict detected; skip retries and follow manual-review guidance.",
                    record_review_required: "Existing record discrepancies require clarification, not another search.",
                    search_exhausted: "No eligible unexamined spans within the retrieval budget.",
                    retry_no_new_spans: "Expanded search found no new spans; no repeat NLI performed.",
                    retry_completed: "Expanded search resolved the claim-level support gaps.",
                    retry_budget_exhausted: "Retry budget reached; follow the gateway's missing-evidence guidance.",
                    retry_conflict_detected: "New conflicting evidence found; follow manual-review guidance.",
                  };
                  return (
                    <div style={{ marginTop: 12, padding: 12, background: "var(--primary-soft)", borderRadius: 8 }}>
                      <strong>{reasons[route.stop_reason]}</strong>
                      <div style={{ marginTop: 6, fontSize: "0.84rem" }}>
                        Retries: {route.retry_attempts}/{route.retry_limit}
                        {" · "}Support gaps before/after: {route.initial_support_gaps} / {route.remaining_support_gaps}
                        {" · "}New spans examined: {route.new_spans}
                      </div>
                      {route.retry_attempts > 0 && (
                        <div style={{ marginTop: 6, fontSize: "0.84rem" }}>
                          Targeted: {route.target_claim_ids.join(", ")}
                          {" · "}Expanded top-k: {route.retry_top_k}
                          {" · "}Claims with new assessments: {route.reverified_claims}
                        </div>
                      )}
                    </div>
                  );
                })()}
                <ol style={{ margin: "12px 0", paddingLeft: 22 }}>
                  {verification.agentTrace.stages.map((stage, index) => (
                    <li key={`${stage.agent}-${index}`} style={{ margin: "8px 0" }}>
                      <strong>{({
                        claim_analysis: "Claim Analysis Agent",
                        evidence_retrieval: "Evidence Retrieval Agent",
                        evidence_verification: "Evidence Verification Agent",
                        decision_recommendation: "Decision & Recommendation Agent",
                      })[stage.agent]}</strong>
                      {index >= 3 && stage.agent !== "decision_recommendation" ? " (feedback pass)" : ""}
                      {" — "}Completed · {stage.latency_ms} ms
                    </li>
                  ))}
                </ol>
                <p className="subtitle">
                  Four agents; the Python orchestrator controls routing. Baseline LLM generations are outside this trace.
                  Completion records execution, not the authenticity of evidence.
                </p>
              </details>
            </section>
          )}

          {/* Side-by-Side 3-Approach Comparison */}
          <h2 className="section-heading">
            <Scale size={20} /> Side-by-Side Comparison of the Three Approaches
          </h2>
          <div className="comparison-grid">
            {approachOrder.map((key) => {
              const ap = approaches?.[key];
              if (!ap) return null;
              const isClaimGuard = key === "claimguard";
              const caps = [
                ["FAISS Retrieval", ap.used_retrieval],
                ["Reliability Weighting", ap.used_reliability_scoring],
                ["NLI Contradiction", ap.used_nli],
                ["Sufficiency Gate", ap.used_sufficiency_gateway],
              ];
              return (
                <div key={key} className={`approach-card ${isClaimGuard ? "highlight" : ""}`}>
                  <div className="approach-header">
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                      <StatusBadge value={ap.verdict} />
                      <span style={{ fontSize: "0.75rem", color: "var(--text-muted)", display: "inline-flex", alignItems: "center", gap: 4 }}>
                        <Clock size={12} /> {(ap.latency_ms / 1000).toFixed(1)}s
                      </span>
                    </div>
                    <h3>{ap.label}</h3>
                  </div>

                  <div className="cap-list">
                    {caps.map(([label, enabled]) => (
                      <div key={label} className={`cap-item ${enabled ? "cap-on" : "cap-off"}`}>
                        {enabled ? <Check size={13} /> : <X size={13} />}
                        <span>{label}</span>
                      </div>
                    ))}
                  </div>

                  <div className="approach-body">{ap.assessment}</div>

                  {ap.citation_details?.length > 0 ? (
                    <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                      <strong>Evidence citations</strong>
                      {ap.citation_details.map(c => (
                        <div key={c.citation_id} style={{ marginTop: 8 }}>
                          <strong>[{c.citation_id}] {c.source_name}</strong> {c.page_number ? `p.${c.page_number}` : ""} · {c.role.replaceAll("_", " ")}
                          {c.claim_id && <span> · {c.claim_id}</span>}
                          {c.matched_text && <div style={{ whiteSpace: "pre-wrap" }}>“{c.matched_text}”</div>}
                          {c.document_id && <small>Evidence ID: {c.document_id}</small>}
                        </div>
                      ))}
                    </div>
                  ) : ap.citations?.length > 0 && (
                    <div style={{ fontSize: "0.76rem", color: "var(--text-secondary)" }}>
                      <strong>Citations:</strong> {ap.citations.join(", ")}
                    </div>
                  )}

                  {ap.warnings?.length > 0 && (
                    <div style={{ fontSize: "0.75rem", color: "var(--warning)" }}>
                      <strong>Note:</strong> {ap.warnings.join(" ")}
                    </div>
                  )}

                  <div className="approach-footer">
                    Model: {ap.model} · {ap.used_ollama ? (ap.approach === "claimguard" ? "Ollama recommendation selection" : "Live Ollama") : "Deterministic / skipped"}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Claim-by-Claim Breakdown */}
          <h2 className="section-heading">
            <ShieldCheck size={20} /> Claim-by-Claim Evidence Breakdown ({assessments.length})
          </h2>
          {assessments.map((item) => (
            <div key={item.claim.claim_id} className="claim-assess-card">
              <div style={{ display: "flex", justifyContent: "space-between", gap: 12, flexWrap: "wrap", alignItems: "center" }}>
                <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  <StatusBadge value={item.verdict} />
                  <StatusBadge value="submitted" label={item.claim.claim_type} />
                  <strong style={{ fontSize: "0.92rem" }}>{item.claim.text}</strong>
                </div>
                <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                  Support: <strong>{Math.round(item.support_score * 100)}%</strong> · Conflict Risk:{" "}
                  <strong>{Math.round(item.contradiction_risk * 100)}%</strong>
                </div>
              </div>

              {item.conflict_notes?.length > 0 && (
                <div className="alert alert-error" style={{ marginTop: 10, marginBottom: 0, padding: "8px 12px", fontSize: "0.8rem" }}>
                  <AlertTriangle size={14} />
                  <span>{item.conflict_notes.join(" · ")}</span>
                </div>
              )}

              {item.evidence?.length > 0 ? (
                [...item.evidence].sort((a,b) => Number(Boolean(b.contradicting_text || b.supporting_text)) - Number(Boolean(a.contradicting_text || a.supporting_text))).slice(0, 2).map((ev) => (
                  <div
                    key={`${item.claim.claim_id}-${ev.chunk_id}`}
                    className={`evidence-box ${ev.contradiction_score >= 0.55 ? "contra" : ""}`}
                  >
                    <div className="evidence-metrics">
                      <StatusBadge value={ev.nli_label} />
                      <span><strong>{ev.source_name}</strong>{ev.page_number ? ` p.${ev.page_number}` : ""} ({ev.document_type})</span>
                      <span>Sim: {ev.similarity_score.toFixed(2)}</span>
                      <span>Rel: {ev.reliability_score.toFixed(2)} ({ev.reliability_tier})</span>
                      <span>Ent: {ev.entailment_score.toFixed(2)}</span>
                      <span>Con: {ev.contradiction_score.toFixed(2)}</span>
                      <span>Match: {ev.entity_match_score.toFixed(2)}</span>
                    </div>
                    {ev.supporting_text && <div><strong>Supporting passage:</strong> “{ev.supporting_text}”</div>}
                    {ev.contradicting_text && <div><strong>Conflicting passage:</strong> “{ev.contradicting_text}”</div>}
                    {!ev.supporting_text && !ev.contradicting_text && <div>Retrieved context (not verified support): {ev.text}</div>}
                    <small>{ev.document_id ? `Evidence ID: ${ev.document_id} · ` : ""}{ev.authenticity_status === "SYNTHETIC_TEST_DATA" ? "Synthetic test data" : "Authenticity unverified"}</small>
                  </div>
                ))
              ) : (
                <div style={{ marginTop: 8, fontSize: "0.82rem", color: "var(--text-muted)" }}>
                  No supporting evidence chunk matched this claim.
                </div>
              )}
            </div>
          ))}
        </>
      )}
    </main>
  );
}
