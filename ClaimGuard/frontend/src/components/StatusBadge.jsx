const VARIANT_MAP = {
  // Gateway decisions
  SUFFICIENT: "badge-success",
  PARTIAL: "badge-warning",
  CONTRADICTORY: "badge-danger",
  INSUFFICIENT: "badge-neutral",

  // Claim verdicts
  SUPPORTED: "badge-success",
  PARTIALLY_SUPPORTED: "badge-warning",
  CONTRADICTED: "badge-danger",
  UNSUPPORTED: "badge-neutral",

  // Claim statuses
  verified: "badge-success",
  resolved: "badge-success",
  needs_evidence: "badge-warning",
  contradictory: "badge-danger",
  analyzing: "badge-primary",
  submitted: "badge-neutral",
  draft: "badge-neutral",

  // NLI labels
  entailment: "badge-success",
  contradiction: "badge-danger",
  neutral: "badge-neutral",

  // Extraction statuses
  extracted: "badge-success",
  pending: "badge-warning",
  failed: "badge-danger",
};

export default function StatusBadge({ value, label }) {
  const cls = VARIANT_MAP[value] || "badge-neutral";
  const text = (label || value || "unknown").replaceAll("_", " ");
  return <span className={`badge ${cls}`}>{text}</span>;
}
