import env from "../config/env.js";

const buildAiError = (message, statusCode = 502) => {
  const err = new Error(message);
  err.statusCode = statusCode;
  return err;
};

const postJson = async (path, payload, timeoutMs = 60000) => {
  const url = `${env.aiServiceUrl.replace(/\/+$/, "")}${path}`;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw buildAiError(
        data.detail || `AI service returned HTTP ${res.status} on ${path}.`,
        res.status >= 400 && res.status < 500 ? res.status : 502
      );
    }
    return data;
  } catch (err) {
    if (err.name === "AbortError") {
      throw buildAiError(
        `AI service timed out after ${Math.round(timeoutMs / 1000)}s on ${path}.`,
        504
      );
    }
    if (err.statusCode) throw err;
    throw buildAiError(
      `Could not reach the ClaimGuard AI service at ${env.aiServiceUrl}. Ensure FastAPI is running on port 8000.`,
      503
    );
  } finally {
    clearTimeout(timer);
  }
};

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

export const extractDocumentByPath = async ({ filePath, documentType, sourceName }) => {
  return postJson(
    "/api/extract-path",
    {
      file_path: filePath,
      document_type: documentType || "other",
      source_name: sourceName,
    },
    30000
  );
};

export const compareClaimApproaches = async ({
  complaintText,
  chunks,
  topK = 4,
  runLlm = true,
}) => {
  return postJson(
    "/api/verify/compare",
    {
      complaint_text: complaintText,
      chunks: chunks || [],
      top_k: topK,
      run_llm: runLlm,
    },
    240000
  );
};
