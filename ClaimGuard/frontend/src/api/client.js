const API_BASE = import.meta.env.VITE_API_URL || "/api";
const TOKEN_KEY = "claimguard_token";

export const getStoredToken = () => localStorage.getItem(TOKEN_KEY) || "";
export const setStoredToken = (token) => localStorage.setItem(TOKEN_KEY, token);
export const clearStoredToken = () => localStorage.removeItem(TOKEN_KEY);

async function request(path, { method = "GET", body, isFormData = false } = {}) {
  const token = getStoredToken();
  const headers = {};

  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  if (!isFormData && body !== undefined) {
    headers["Content-Type"] = "application/json";
  }

  const res = await fetch(`${API_BASE}${path}`, {
    method,
    headers,
    body: isFormData ? body : body !== undefined ? JSON.stringify(body) : undefined,
  });

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.message || data.detail || `Request failed (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return data;
}

export const api = {
  // Health
  getHealth: () => request("/health"),
  getAiHealth: () => request("/health/ai"),

  // Auth
  register: (payload) => request("/auth/register", { method: "POST", body: payload }),
  login: (payload) => request("/auth/login", { method: "POST", body: payload }),
  getMe: () => request("/auth/me"),

  // Claims
  getClaims: () => request("/claims"),
  getClaim: (id) => request(`/claims/${id}`),
  createClaim: (payload) => request("/claims", { method: "POST", body: payload }),
  updateClaim: (id, payload) => request(`/claims/${id}`, { method: "PATCH", body: payload }),
  deleteClaim: (id) => request(`/claims/${id}`, { method: "DELETE" }),

  // Documents
  uploadDocuments: (claimId, { files, documentType, sourceLabel }) => {
    const form = new FormData();
    form.append("documentType", documentType || "other");
    if (sourceLabel) form.append("sourceLabel", sourceLabel);
    for (const file of files) {
      form.append("files", file);
    }
    return request(`/claims/${claimId}/documents`, {
      method: "POST",
      body: form,
      isFormData: true,
    });
  },
  deleteDocument: (claimId, docId) =>
    request(`/claims/${claimId}/documents/${docId}`, { method: "DELETE" }),

  // Verification & 3-Approach Comparison
  verifyClaim: (claimId, { topK = 4, runLlm = true, workflowMode = "adaptive" } = {}) =>
    request(`/claims/${claimId}/verify`, {
      method: "POST",
      body: { topK, runLlm, workflowMode },
    }),
  getVerification: (claimId) => request(`/claims/${claimId}/verification`),
};
