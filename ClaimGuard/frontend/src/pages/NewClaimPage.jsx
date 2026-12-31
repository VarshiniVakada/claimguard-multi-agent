import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { AlertCircle, ArrowLeft, Upload } from "lucide-react";
import { api } from "../api/client";

const CATEGORIES = [
  "electronics",
  "appliances",
  "ecommerce",
  "warranty",
  "refund",
  "delivery",
  "billing",
  "other",
];

const DOCUMENT_TYPES = [
  { value: "invoice", label: "Official Invoice / Receipt (High Reliability)" },
  { value: "warranty", label: "Warranty Card / Policy (High Reliability)" },
  { value: "bank_statement", label: "Bank / UPI Payment Proof (High Reliability)" },
  { value: "service_report", label: "Authorized Service Report (High Reliability)" },
  { value: "delivery_log", label: "Courier / Delivery Log (High Reliability)" },
  { value: "official_email", label: "Seller Email Correspondence (Medium Reliability)" },
  { value: "chat_log", label: "Customer Support Chat Log (Medium Reliability)" },
  { value: "other", label: "Other / Unverified Note (Low Reliability)" },
];

export default function NewClaimPage() {
  const navigate = useNavigate();
  const [form, setForm] = useState({
    title: "",
    complaintText: "",
    category: "electronics",
    merchant: "",
    orderId: "",
    claimAmount: "",
    currency: "INR",
    purchaseDate: "",
  });
  const [files, setFiles] = useState([]);
  const [documentType, setDocumentType] = useState("invoice");
  const [sourceLabel, setSourceLabel] = useState("");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const handleChange = (e) => {
    setForm((prev) => ({ ...prev, [e.target.name]: e.target.value }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setSubmitting(true);

    try {
      const payload = {
        ...form,
        claimAmount: form.claimAmount === "" ? null : Number(form.claimAmount),
        purchaseDate: form.purchaseDate || null,
      };
      const created = await api.createClaim(payload);
      const claimId = created.claim._id;

      if (files.length > 0) {
        await api.uploadDocuments(claimId, { files, documentType, sourceLabel });
      }

      navigate(`/claims/${claimId}`);
    } catch (err) {
      setError(err.message || "Could not submit claim.");
      setSubmitting(false);
    }
  };

  return (
    <main className="container" style={{ maxWidth: 820 }}>
      <div className="page-header">
        <div>
          <Link to="/" style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: "0.86rem", marginBottom: 8 }}>
            <ArrowLeft size={15} /> Back to Dashboard
          </Link>
          <h1>Submit Consumer Claim</h1>
          <p className="subtitle">
            Provide your complaint details and optionally attach supporting PDF, DOCX, or TXT evidence right away.
          </p>
        </div>
      </div>

      {error && (
        <div className="alert alert-error">
          <AlertCircle size={16} />
          <span>{error}</span>
        </div>
      )}

      <form className="card" onSubmit={handleSubmit}>
        <div className="form-group">
          <label htmlFor="title">Claim Title *</label>
          <input
            id="title"
            name="title"
            className="form-control"
            placeholder="e.g., Defective 55-inch Smart TV — warranty refund denied"
            value={form.title}
            onChange={handleChange}
            minLength={5}
            required
          />
        </div>

        <div className="form-group">
          <label htmlFor="complaintText">Detailed Complaint Description *</label>
          <textarea
            id="complaintText"
            name="complaintText"
            className="form-control"
            placeholder="Include purchase date, order ID, amount paid, defect details, warranty terms, and what the seller responded..."
            value={form.complaintText}
            onChange={handleChange}
            minLength={20}
            required
          />
        </div>

        <div className="form-grid">
          <div className="form-group">
            <label htmlFor="category">Category</label>
            <select id="category" name="category" className="form-control" value={form.category} onChange={handleChange}>
              {CATEGORIES.map((cat) => (
                <option key={cat} value={cat}>
                  {cat.charAt(0).toUpperCase() + cat.slice(1)}
                </option>
              ))}
            </select>
          </div>
          <div className="form-group">
            <label htmlFor="merchant">Merchant / Brand</label>
            <input
              id="merchant"
              name="merchant"
              className="form-control"
              placeholder="e.g., ElectroMart"
              value={form.merchant}
              onChange={handleChange}
            />
          </div>
          <div className="form-group">
            <label htmlFor="orderId">Order ID</label>
            <input
              id="orderId"
              name="orderId"
              className="form-control"
              placeholder="e.g., ORD-99214"
              value={form.orderId}
              onChange={handleChange}
            />
          </div>
          <div className="form-group">
            <label htmlFor="claimAmount">Claim Amount ({form.currency})</label>
            <input
              id="claimAmount"
              name="claimAmount"
              type="number"
              min="0"
              step="0.01"
              className="form-control"
              placeholder="e.g., 64999"
              value={form.claimAmount}
              onChange={handleChange}
            />
          </div>
          <div className="form-group">
            <label htmlFor="purchaseDate">Purchase Date</label>
            <input
              id="purchaseDate"
              name="purchaseDate"
              type="date"
              className="form-control"
              value={form.purchaseDate}
              onChange={handleChange}
            />
          </div>
        </div>

        <hr style={{ border: "none", borderTop: "1px solid var(--border)", margin: "20px 0" }} />

        <h3 className="card-title">
          <Upload size={18} />
          Attach Supporting Evidence (Optional)
        </h3>
        <p className="subtitle" style={{ marginBottom: 14, fontSize: "0.84rem" }}>
          Upload up to 5 files (`.pdf`, `.docx`, `.txt`, max 10 MB each). You can also add more documents later with different evidence types.
        </p>

        <div className="form-grid">
          <div className="form-group">
            <label htmlFor="documentType">Evidence Type (used for Reliability Score)</label>
            <select
              id="documentType"
              className="form-control"
              value={documentType}
              onChange={(e) => setDocumentType(e.target.value)}
            >
              {DOCUMENT_TYPES.map((dt) => (
                <option key={dt.value} value={dt.value}>
                  {dt.label}
                </option>
              ))}
            </select>
          </div>
          <div className="form-group">
            <label htmlFor="sourceLabel">Short Source Note</label>
            <input
              id="sourceLabel"
              className="form-control"
              placeholder="e.g., Tax invoice emailed on 10 Jan"
              value={sourceLabel}
              onChange={(e) => setSourceLabel(e.target.value)}
            />
          </div>
        </div>

        <div className="form-group">
          <label htmlFor="files">Select Files</label>
          <input
            id="files"
            type="file"
            multiple
            accept=".pdf,.docx,.txt"
            className="form-control"
            onChange={(e) => setFiles(Array.from(e.target.files || []))}
          />
          {files.length > 0 && (
            <div style={{ marginTop: 8, fontSize: "0.82rem", color: "var(--text-secondary)" }}>
              Selected: {files.map((f) => f.name).join(", ")}
            </div>
          )}
        </div>

        <div style={{ display: "flex", gap: 12, marginTop: 20 }}>
          <button type="submit" className="btn btn-primary btn-lg" disabled={submitting}>
            {submitting ? "Submitting Claim..." : "Submit Claim"}
          </button>
          <Link to="/" className="btn btn-secondary btn-lg">
            Cancel
          </Link>
        </div>
      </form>
    </main>
  );
}
