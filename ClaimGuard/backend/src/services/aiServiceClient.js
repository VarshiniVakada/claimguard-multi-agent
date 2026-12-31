import env from "../config/env.js";

const buildAiError = (message, statusCode = 502) => {
  const err = new Error(message);
  err.statusCode = statusCode;
  return err;
};

import { readStoredEvidence, validateEvidenceBytes } from "./evidenceFiles.js";
import pathModule from "node:path";

const post = async (route, body, timeoutMs, isMultipart = false) => {
  if (env.aiServiceKey.length < 32) throw buildAiError("AI service authentication is not configured.", 503);
  const url = `${env.aiServiceUrl.replace(/\/+$/, "")}${route}`;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const headers = { "X-ClaimGuard-Service-Key": env.aiServiceKey };
    if (!isMultipart) headers["Content-Type"] = "application/json";
    const res = await fetch(url, {
      method: "POST", headers, body: isMultipart ? body : JSON.stringify(body), signal: controller.signal,
      redirect: "error",
    });
    const data = await res.json().catch(() => null);
    if (!res.ok) {
      if ([400, 413, 422].includes(res.status)) {
        throw buildAiError("AI service rejected the evidence or input. Check format and size.", 400);
      }
      throw buildAiError("AI service could not complete the request.", 502);
    }
    if (!data || data.success !== true) throw buildAiError("Invalid AI service response.", 502);
    return data;
  } catch (err) {
    if (err.name === "AbortError") throw buildAiError("AI service request timed out.", 504);
    if (err.statusCode) throw err;
    throw buildAiError("Could not reach the ClaimGuard AI service. Ensure FastAPI is running.", 503);
  } finally { clearTimeout(timer); }
};

const postJson = (route, payload, timeout = 60000) => post(route, payload, timeout);

export const checkAiServiceHealth = async () => {
  const url = `${env.aiServiceUrl.replace(/\/+$/, "")}/health`;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 5000);

  try {
    const res = await fetch(url, { signal: controller.signal });
    const data = await res.json().catch(() => ({}));
    return {
      online: res.ok,
      url: env.aiServiceUrl,
      details: res.ok ? data : null,
    };
  } catch {
    return {
      online: false,
      url: env.aiServiceUrl,
      details: null,
    };
  } finally {
    clearTimeout(timer);
  }
};

// Only the stored evidence basename chosen by Multer is accepted. The AI
// service receives bytes, never a path to arbitrary local files.
export const extractStoredDocument = async ({ storedName, documentType, sourceName, documentId }) => {
  const bytes = await readStoredEvidence(storedName);
  const ext = validateEvidenceBytes(bytes, sourceName);
  if (ext !== pathModule.extname(storedName).toLowerCase()) {
    throw buildAiError("Evidence type mismatch.", 400);
  }
  const form = new FormData();
  form.append("file", new Blob([bytes]), sourceName);
  form.append("document_type", documentType || "other");
  form.append("document_id", String(documentId));
  const extracted = await post("/api/extract", form, 30000, true);
  if (!Array.isArray(extracted.chunks) || typeof extracted.full_text !== "string" ||
      extracted.chunks.some((chunk) => chunk.document_id !== String(documentId))) {
    throw buildAiError("AI service returned invalid evidence provenance.", 502);
  }
  return extracted;
};

export const compareClaimApproaches = async ({
  complaintText,
  chunks,
  topK = 4,
  runLlm = true,
  workflowMode = "adaptive",
}) => {
  return postJson(
    "/api/verify/compare",
    {
      complaint_text: complaintText,
      chunks: chunks || [],
      top_k: topK,
      run_llm: runLlm,
      workflow_mode: workflowMode,
    },
    420000
  );
};
