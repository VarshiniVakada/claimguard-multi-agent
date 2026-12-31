import mongoose from "mongoose";
import Claim from "../models/Claim.js";
import EvidenceDocument from "../models/Document.js";
import {
  compareClaimApproaches,
  extractDocumentByPath,
} from "../services/aiServiceClient.js";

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
      "Send a formal written demand to the merchant citing the verified invoice, warranty, and order ID.",
      "Request repair, replacement, or full refund within 7 business days.",
      "If unresolved, file a complaint with the National Consumer Helpline (NCH) attaching ClaimGuard's report.",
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

const findOwnedClaim = async (claimId, user) => {
  if (!mongoose.Types.ObjectId.isValid(claimId)) {
    const err = new Error("Invalid claim ID format.");
    err.statusCode = 400;
    throw err;
  }

  const claim = await Claim.findById(claimId);
  if (!claim) {
    const err = new Error("Claim not found.");
    err.statusCode = 404;
    throw err;
  }

  const isOwner = claim.user.toString() === user._id.toString();
  if (!isOwner && user.role !== "admin") {
    const err = new Error("You do not have permission to access this claim.");
    err.statusCode = 403;
    throw err;
  }

  return claim;
};

// POST /api/claims/:id/verify
export const verifyClaim = async (req, res, next) => {
  let claim = null;
  let previousStatus = "submitted";

  try {
    claim = await findOwnedClaim(req.params.id, req.user);
    previousStatus = claim.status;

    const topK = Math.max(1, Math.min(10, Number(req.body?.topK) || 4));
    const runLlm = req.body?.runLlm === undefined ? true : Boolean(req.body.runLlm);

    claim.status = "analyzing";
    await claim.save();

    const docs = await EvidenceDocument.find({ claim: claim._id });
    const allChunks = [];
    const extractionWarnings = [];

    for (const doc of docs) {
      try {
        const extracted = await extractDocumentByPath({
          filePath: doc.filePath,
          documentType: doc.documentType,
          sourceName: doc.originalName,
        });

        doc.extractionStatus = "extracted";
        doc.extractedText = extracted.full_text || "";
        doc.extractedChunksCount = extracted.chunk_count || 0;
        await doc.save();

        if (Array.isArray(extracted.chunks)) {
          allChunks.push(...extracted.chunks);
        }
        if (Array.isArray(extracted.warnings) && extracted.warnings.length > 0) {
          extractionWarnings.push(
            ...extracted.warnings.map((w) => `${doc.originalName}: ${w}`)
          );
        }
      } catch (docErr) {
        doc.extractionStatus = "failed";
        await doc.save();
        extractionWarnings.push(`${doc.originalName}: ${docErr.message}`);
      }
    }

    const aiResult = await compareClaimApproaches({
      complaintText: claim.complaintText,
      chunks: allChunks,
      topK,
      runLlm,
    });

    const gatewayDecision = aiResult.gateway?.decision || "INSUFFICIENT";
    const actionKey = aiResult.gateway?.recommended_action || "ABSTAIN_REQUEST_EVIDENCE";

    const verificationRecord = {
      verifiedAt: new Date().toISOString(),
      runLlm,
      topK,
      documentsProcessed: docs.length,
      totalIndexedChunks: aiResult.total_indexed_chunks ?? allChunks.length,
      claimCount: aiResult.claim_count ?? 0,
      gateway: aiResult.gateway,
      resolutionGuidance: RESOLUTION_GUIDANCE[actionKey] || RESOLUTION_GUIDANCE.ABSTAIN_REQUEST_EVIDENCE,
      claimAssessments: aiResult.claim_assessments || [],
      approaches: aiResult.approaches || {},
      extractionWarnings,
    };

    claim.status = GATEWAY_TO_CLAIM_STATUS[gatewayDecision] || "needs_evidence";
    claim.latestVerification = verificationRecord;
    claim.markModified("latestVerification");
    await claim.save();

    await claim.populate({
      path: "documents",
      select:
        "originalName mimeType sizeBytes documentType sourceLabel extractionStatus extractedChunksCount createdAt",
    });

    res.status(200).json({
      success: true,
      message: `Verification complete. Evidence Sufficiency Gateway decision: ${gatewayDecision}.`,
      claim,
      verification: verificationRecord,
    });
  } catch (err) {
    if (claim && claim.status === "analyzing") {
      claim.status = previousStatus;
      await claim.save().catch(() => {});
    }
    next(err);
  }
};

// GET /api/claims/:id/verification
export const getClaimVerification = async (req, res, next) => {
  try {
    const claim = await findOwnedClaim(req.params.id, req.user);
    if (!claim.latestVerification) {
      const err = new Error("This claim has not been verified yet. Run POST /api/claims/:id/verify first.");
      err.statusCode = 404;
      return next(err);
    }

    res.status(200).json({
      success: true,
      claimId: claim._id,
      status: claim.status,
      verification: claim.latestVerification,
    });
  } catch (err) {
    next(err);
  }
};
