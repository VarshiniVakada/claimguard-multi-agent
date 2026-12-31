import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  ArrowRight,
  FileText,
  Plus,
  ShieldAlert,
  Trash2,
} from "lucide-react";
import { api } from "../api/client";
import StatusBadge from "../components/StatusBadge";

export default function DashboardPage() {
  const [claims, setClaims] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadClaims = async () => {
    setError("");
    try {
      const res = await api.getClaims();
      setClaims(res.claims || []);
    } catch (err) {
      setError(err.message || "Failed to load claims.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadClaims();
  }, []);

  const handleDelete = async (id, title) => {
    if (!window.confirm(`Delete "${title}" and all its uploaded documents?`)) return;
    try {
      await api.deleteClaim(id);
      setClaims((prev) => prev.filter((c) => c._id !== id));
    } catch (err) {
      setError(err.message || "Could not delete claim.");
    }
  };

  const verifiedCount = claims.filter((c) => c.status === "verified").length;
  const needsEvidenceCount = claims.filter((c) => c.status === "needs_evidence").length;
  const contradictoryCount = claims.filter((c) => c.status === "contradictory").length;

  return (
    <main className="container">
      <div className="page-header">
        <div>
          <h1>Consumer Claims Dashboard</h1>
          <p className="subtitle">
            Track complaints, attach supporting proof, and compare Ordinary LLM vs Basic RAG vs ClaimGuard.
          </p>
        </div>
        <Link to="/claims/new" className="btn btn-primary btn-lg">
          <Plus size={18} />
          Submit New Claim
        </Link>
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Total Claims</div>
          <div className="kpi-value">{claims.length}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Sufficient / Verified</div>
          <div className="kpi-value" style={{ color: "var(--success)" }}>{verifiedCount}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Needs Evidence</div>
          <div className="kpi-value" style={{ color: "var(--warning)" }}>{needsEvidenceCount}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Contradictory</div>
          <div className="kpi-value" style={{ color: "var(--danger)" }}>{contradictoryCount}</div>
        </div>
      </div>

      {error && (
        <div className="alert alert-error">
          <AlertCircle size={16} />
          <span>{error}</span>
        </div>
      )}

      {loading ? (
        <div className="card">Loading your claims...</div>
      ) : claims.length === 0 ? (
        <div className="empty-state">
          <ShieldAlert size={40} style={{ color: "var(--text-muted)", marginBottom: 10 }} />
          <h3 style={{ margin: "0 0 6px" }}>No consumer claims yet</h3>
          <p className="subtitle" style={{ marginBottom: 18 }}>
            Submit your first complaint and upload an invoice or warranty document to run the Evidence Sufficiency Gateway.
          </p>
          <Link to="/claims/new" className="btn btn-primary">
            <Plus size={16} />
            Submit Your First Claim
          </Link>
        </div>
      ) : (
        <div className="claims-grid">
          {claims.map((claim) => {
            const gw = claim.latestVerification?.gateway;
            return (
              <div key={claim._id} className="claim-card">
                <div style={{ minWidth: 0 }}>
                  <h3>
                    <Link to={`/claims/${claim._id}`} style={{ color: "var(--text)" }}>
                      {claim.title}
                    </Link>
                  </h3>
                  <div className="claim-meta">
                    <span>{claim.merchant || "Merchant N/A"}</span>
                    <span>
                      {claim.claimAmount != null
                        ? `${claim.currency || "INR"} ${Number(claim.claimAmount).toLocaleString()}`
                        : "Amount N/A"}
                    </span>
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                      <FileText size={13} />
                      {claim.documents?.length || 0} doc(s)
                    </span>
                    {gw && (
                      <span>
                        Gateway: <strong>{gw.decision}</strong> ({Math.round(gw.sufficiency_score * 100)}%)
                      </span>
                    )}
                  </div>
                </div>

                <div className="claim-actions">
                  <StatusBadge value={gw?.decision || claim.status} />
                  <Link to={`/claims/${claim._id}`} className="btn btn-secondary btn-sm">
                    Open
                    <ArrowRight size={14} />
                  </Link>
                  <button
                    type="button"
                    className="btn btn-danger btn-sm"
                    title="Delete claim"
                    onClick={() => handleDelete(claim._id, claim.title)}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </main>
  );
}
