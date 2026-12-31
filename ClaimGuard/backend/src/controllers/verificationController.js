import crypto from "node:crypto";
import { verifiedAgentTrace, ARCHITECTURE_VERSION, ADAPTIVE_ARCHITECTURE_VERSION } from "../services/agentTrace.js";
import Claim from "../models/Claim.js";
import EvidenceDocument from "../models/Document.js";
import {
  compareClaimApproaches,
  extractStoredDocument,
} from "../services/aiServiceClient.js";
import { findOwnedClaimOrError } from "./claimController.js";
import { PIPELINE_VERSION, revisionOf, snapshotFilter, activeRunFilter, publicClaim, currentVerification, conflictError } from "../services/claimState.js";

const GATEWAY_TO_CLAIM_STATUS = {
  SUFFICIENT: "verified",
  PARTIAL: "needs_evidence",
  INSUFFICIENT: "needs_evidence",
  CONTRADICTORY: "contradictory",
};

const RESOLUTION_GUIDANCE = {
  PROCEED_WITH_CLAIM: {
    title: "Strong Evidence — Ready for Resolution Request",
    steps: [
      "Prepare a documented request using only corroborated facts and the cited evidence.",
      "Ask the merchant to clarify the appropriate resolution and applicable terms.",
      "If unresolved, consider human review and the appropriate official grievance channel.",
    ],
  },
  CONDITIONAL_RESOLUTION: {
    title: "Partial Evidence — Strengthen Before Escalation",
    steps: [
      "Upload the missing supporting documents listed below to raise your verification score.",
      "Submit a written grievance email to the seller's escalation desk requesting an inspection ticket.",
      "Re-run ClaimGuard verification once additional evidence is attached.",
    ],
  },
  ESCALATE_MANUAL_REVIEW: {
    title: "Conflict Detected — Manual Review Required",
    steps: [
      "Review the conflicting amounts, dates, or warranty clauses flagged by ClaimGuard.",
      "Verify that uploaded receipts match the disputed order ID and are complete, unedited originals.",
      "Escalate this case to a human consumer reviewer before sending a formal claim.",
    ],
  },
  ABSTAIN_REQUEST_EVIDENCE: {
    title: "Insufficient Evidence — Upload Proof First",
    steps: [
      "ClaimGuard deliberately abstained from issuing a verdict to prevent false conclusions.",
      "Upload official proof of purchase (invoice or payment receipt) and any warranty/service records.",
      "Re-run verification after uploading the checklist documents below.",
    ],
  },
};

const MAX_VERIFY_CHUNKS = 4000;
const LEASE_MS = 20 * 60 * 1000;

// A revision and unique run ID guard both start and completion. A late result
// cannot overwrite a changed complaint/evidence set or a newer verification.
export const verifyClaim = async (req, res, next) => {
  let snapshot = null;
  let runId = null;
  let previousStatus = "submitted";
  try {
    snapshot = await findOwnedClaimOrError(req.params.id, req.user);
    previousStatus = currentVerification(snapshot) ? (GATEWAY_TO_CLAIM_STATUS[snapshot.latestVerification.gateway?.decision] || "submitted") : "submitted";
    const topK = req.body?.topK ?? 4;
    const runLlm = req.body?.runLlm ?? true;
    const workflowMode = req.body?.workflowMode ?? "adaptive";
    if (!Number.isInteger(topK) || topK < 1 || topK > 10 || typeof runLlm !== "boolean" ||
        !["adaptive", "sequential"].includes(workflowMode)) {
      throw Object.assign(new Error("topK must be an integer 1–10; runLlm must be boolean; workflowMode must be adaptive or sequential."), { statusCode: 400 });
    }
    runId = crypto.randomUUID();
    const started = await Claim.findOneAndUpdate({
      $and: [
        snapshotFilter(snapshot),
        { $or: [{ verificationRunId: null }, { verificationStartedAt: { $lt: new Date(Date.now() - LEASE_MS) } }] },
      ],
    }, { $set: { status: "analyzing", verificationRunId: runId, verificationStartedAt: new Date() } }, { new: true });
    if (!started) { runId = null; throw conflictError("Verification already running or claim changed. Reload and try again."); }

    const docs = await EvidenceDocument.find({ _id: { $in: snapshot.documents }, claim: snapshot._id });
    if (docs.length !== snapshot.documents.length) {
      throw Object.assign(new Error("Some attached evidence records are missing. Remove or reupload them."), { statusCode: 409 });
    }
    const allChunks = [];
    const extractionWarnings = [];
    for (const doc of docs) {
      try {
        const extracted = await extractStoredDocument({
          storedName: doc.storedName, documentType: doc.documentType,
          sourceName: doc.originalName, documentId: doc._id,
        });
        doc.extractionStatus = "extracted";
        doc.extractedText = extracted.full_text;
        doc.extractedChunksCount = extracted.chunks.length;
        await doc.save();
        allChunks.push(...extracted.chunks);
        if (Array.isArray(extracted.warnings)) {
          extractionWarnings.push(...extracted.warnings.map(w => `${doc.originalName}: ${w}`));
        }
      } catch {
        doc.extractionStatus = "failed";
        await doc.save().catch(() => {});
        throw Object.assign(new Error("An attached document could not be processed. Reupload it or check the AI service, then retry."), { statusCode: 422 });
      }
      if (allChunks.length > MAX_VERIFY_CHUNKS)
        throw Object.assign(new Error("Too much extracted evidence for one verification. Narrow the documents."), { statusCode: 400 });
    }

    const aiResult = await compareClaimApproaches({ complaintText: snapshot.complaintText, chunks: allChunks, topK, runLlm, workflowMode });
    const gatewayDecision = aiResult.gateway?.decision;
    const actionKey = aiResult.gateway?.recommended_action;
    const expectedActions = {
      SUFFICIENT: "PROCEED_WITH_CLAIM", PARTIAL: "CONDITIONAL_RESOLUTION",
      INSUFFICIENT: "ABSTAIN_REQUEST_EVIDENCE", CONTRADICTORY: "ESCALATE_MANUAL_REVIEW",
    };
    if (aiResult.pipeline_version !== PIPELINE_VERSION || !Object.hasOwn(expectedActions, gatewayDecision) ||
        expectedActions[gatewayDecision] !== actionKey || !Array.isArray(aiResult.claim_assessments)) {
      throw Object.assign(new Error("AI service returned an invalid or incompatible verification result."), { statusCode: 502 });
    }
    const execution = verifiedAgentTrace(aiResult);
    // Explicitly selected experiments must not silently run a different mode.
    // Requests from older clients without the new field remain compatible.
    if (req.body?.workflowMode != null &&
        execution.architectureVersion !== (workflowMode === "adaptive" ? ADAPTIVE_ARCHITECTURE_VERSION : ARCHITECTURE_VERSION)) {
      throw Object.assign(new Error("AI service did not execute the requested workflow mode. Restart the updated AI service."), { statusCode: 502 });
    }
    const verificationRecord = {
      ...execution,
      pipelineVersion: PIPELINE_VERSION, inputRevision: revisionOf(snapshot),
      verifiedAt: new Date().toISOString(), runLlm, topK, documentsProcessed: docs.length,
      totalIndexedChunks: aiResult.total_indexed_chunks ?? allChunks.length,
      claimCount: aiResult.claim_count ?? 0, gateway: aiResult.gateway,
      resolutionGuidance: RESOLUTION_GUIDANCE[actionKey],
      claimAssessments: aiResult.claim_assessments, approaches: aiResult.approaches || {}, extractionWarnings,
    };
    const completed = await Claim.findOneAndUpdate(
      activeRunFilter(snapshot, runId),
      { $set: { status: GATEWAY_TO_CLAIM_STATUS[gatewayDecision], latestVerification: verificationRecord,
                verificationRunId: null, verificationStartedAt: null } },
      { new: true }
    );
    if (!completed) throw conflictError("Evidence or complaint changed during analysis; result discarded. Re-run verification.");
    await completed.populate({
      path: "documents",
      select: "originalName mimeType sizeBytes documentType sourceLabel extractionStatus extractedChunksCount createdAt",
    });
    res.status(200).json({
      success: true, message: `Verification complete. Evidence Sufficiency Gateway decision: ${gatewayDecision}.`,
      claim: publicClaim(completed), verification: verificationRecord,
    });
  } catch (err) {
    if (snapshot && runId) {
      // Conditional cleanup must never reset a newer run or a changed claim.
      // A failed extraction invalidates prior results even at the same revision.
      const reset = { status: err.statusCode === 422 ? "submitted" : previousStatus,
        verificationRunId: null, verificationStartedAt: null };
      if (err.statusCode === 422) reset.latestVerification = null;
      await Claim.updateOne(activeRunFilter(snapshot, runId), { $set: reset }).catch(() => {});
    }
    next(err);
  }
};

export const getClaimVerification = async (req, res, next) => {
  try {
    const claim = await findOwnedClaimOrError(req.params.id, req.user);
    if (!currentVerification(claim)) {
      throw Object.assign(new Error("No current verification. Re-run verification after changes."), { statusCode: 404 });
    }
    res.status(200).json({
      success: true, claimId: claim._id, status: claim.status, verification: claim.latestVerification,
    });
  } catch (err) { next(err); }
};
