import mongoose from "mongoose";
import Claim from "../models/Claim.js";
import EvidenceDocument, { DOCUMENT_TYPES } from "../models/Document.js";
import { safeUnlinkStored } from "../services/evidenceFiles.js";
import { extractStoredDocument } from "../services/aiServiceClient.js";
import { publicClaim, snapshotFilter, invalidateUpdate, conflictError } from "../services/claimState.js";

const summaryFields = "originalName mimeType sizeBytes documentType sourceLabel extractionStatus extractedChunksCount createdAt";
const badRequest = (message) => Object.assign(new Error(message), { statusCode: 400 });
const MAX_DOCS_PER_CLAIM = 25;

const isValidObjectId = (id) => mongoose.Types.ObjectId.isValid(id);

export const findOwnedClaimOrError = async (claimId, user) => {
  if (!isValidObjectId(claimId)) {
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
  const isAdmin = user.role === "admin";
  if (!isOwner && !isAdmin) {
    const err = new Error("You do not have permission to access this claim.");
    err.statusCode = 403;
    throw err;
  }

  return claim;
};

// Middleware run BEFORE multer writes files to disk
export const verifyClaimOwnership = async (req, _res, next) => {
  try {
    req.claim = await findOwnedClaimOrError(req.params.id, req.user);
    next();
  } catch (err) {
    next(err);
  }
};

// POST /api/claims
export const createClaim = async (req, res, next) => {
  try {
    const {
      title,
      complaintText,
      category,
      merchant,
      orderId,
      claimAmount,
      currency,
      purchaseDate,
    } = req.body || {};

    if (!title || !complaintText) {
      const err = new Error("Please provide both a claim title and complaint description.");
      err.statusCode = 400;
      return next(err);
    }

    const claim = await Claim.create({
      user: req.user._id,
      title: String(title).trim(),
      complaintText: String(complaintText).trim(),
      category: category || "other",
      merchant: merchant ? String(merchant).trim() : "",
      orderId: orderId ? String(orderId).trim() : "",
      claimAmount:
        claimAmount !== undefined && claimAmount !== null && claimAmount !== ""
          ? Number(claimAmount)
          : null,
      currency: currency ? String(currency).trim().toUpperCase() : "INR",
      purchaseDate: purchaseDate ? new Date(purchaseDate) : null,
      status: "submitted",
    });

    res.status(201).json({
      success: true,
      message: "Claim submitted successfully.",
      claim: publicClaim(claim),
    });
  } catch (err) {
    if (err.name === "ValidationError") {
      err.statusCode = 400;
    }
    next(err);
  }
};

// GET /api/claims
export const getClaims = async (req, res, next) => {
  try {
    const filter = req.user.role === "admin" ? {} : { user: req.user._id };

    const claims = await Claim.find(filter)
      .sort({ createdAt: -1 })
      .populate({
        path: "documents",
        select:
          "originalName mimeType sizeBytes documentType sourceLabel extractionStatus extractedChunksCount createdAt",
      });

    res.status(200).json({
      success: true,
      count: claims.length,
      claims: claims.map(publicClaim),
    });
  } catch (err) {
    next(err);
  }
};

// GET /api/claims/:id
export const getClaimById = async (req, res, next) => {
  try {
    const claim = await findOwnedClaimOrError(req.params.id, req.user);
    await claim.populate({
      path: "documents",
      select:
        "originalName mimeType sizeBytes documentType sourceLabel extractionStatus extractedChunksCount createdAt",
    });

    res.status(200).json({
      success: true,
      claim: publicClaim(claim),
    });
  } catch (err) {
    next(err);
  }
};

// PATCH /api/claims/:id
export const updateClaim = async (req, res, next) => {
  try {
    const claim = await findOwnedClaimOrError(req.params.id, req.user);

    const allowedFields = [
      "title",
      "complaintText",
      "category",
      "merchant",
      "orderId",
      "claimAmount",
      "currency",
      "purchaseDate",
    ];

    const changes = {};
    for (const field of allowedFields) {
      if (req.body && Object.prototype.hasOwnProperty.call(req.body, field)) changes[field] = req.body[field];
    }
    if (!Object.keys(changes).length) throw badRequest("No editable claim fields supplied.");
    const updated = await Claim.findOneAndUpdate(
      snapshotFilter(claim), invalidateUpdate({ $set: changes }),
      { new: true, runValidators: true }
    );
    if (!updated) throw conflictError();
    await updated.populate({ path: "documents", select: summaryFields });

    res.status(200).json({
      success: true,
      message: "Claim updated successfully.",
      claim: publicClaim(updated),
    });
  } catch (err) {
    if (err.name === "ValidationError") {
      err.statusCode = 400;
    }
    next(err);
  }
};

// DELETE /api/claims/:id
export const deleteClaim = async (req, res, next) => {
  try {
    const claim = await findOwnedClaimOrError(req.params.id, req.user);
    const removed = await Claim.findOneAndDelete(snapshotFilter(claim));
    if (!removed) throw conflictError();
    // The claim is already inaccessible. Orphan cleanup is best effort, never
    // follow a filesystem path stored in a database record.
    let deletedDocuments = 0;
    try {
      const docs = await EvidenceDocument.find({ claim: claim._id });
      await EvidenceDocument.deleteMany({ claim: claim._id });
      for (const doc of docs) await safeUnlinkStored(doc.storedName);
      deletedDocuments = docs.length;
    } catch {
      console.warn("[Claim cleanup] Database cleanup requires operator review.");
    }
    res.status(200).json({ success: true, message: "Claim deleted.", deletedDocuments });
  } catch (err) { next(err); }
};

// Stage all validated documents, then atomically attach all IDs to the current
// claim revision. Never expose staged records through claim reads/verification.
export const uploadClaimDocuments = async (req, res, next) => {
  const uploadedFiles = req.files || [];
  const plannedIds = uploadedFiles.map(() => new mongoose.Types.ObjectId());
  let attached = false;
  let attachAttempted = false;
  let keepForReconciliation = false;
  try {
    if (!uploadedFiles.length) throw badRequest('Attach 1 to 5 files using the "files" field.');
    const documentType = String(req.body?.documentType || "other").trim();
    if (!DOCUMENT_TYPES.includes(documentType)) throw badRequest("Invalid document type.");
    const sourceLabel = String(req.body?.sourceLabel || "").trim();
    if (sourceLabel.length > 200) throw badRequest("Source label cannot exceed 200 characters.");
    const claim = req.claim;
    if (claim.documents.length + uploadedFiles.length > MAX_DOCS_PER_CLAIM) {
      throw badRequest(`At most ${MAX_DOCS_PER_CLAIM} documents are allowed per claim.`);
    }
    // Parse all files before any document record is committed; AI service is
    // required for uploads, but no embedding/NLI/Ollama model is called here.
    const validated = [];
    for (const [index, file] of uploadedFiles.entries()) {
      const result = await extractStoredDocument({
        storedName: file.filename, sourceName: file.originalname,
        documentId: plannedIds[index], documentType,
      });
      validated.push(result);
    }
    const savedDocs = [];
    for (const [index, file] of uploadedFiles.entries()) {
      const extracted = validated[index];
      const doc = await EvidenceDocument.create({
        _id: plannedIds[index], claim: claim._id, uploadedBy: req.user._id,
        originalName: file.originalname, storedName: file.filename,
        filePath: file.path, mimeType: file.mimetype, sizeBytes: file.size,
        documentType, sourceLabel, extractionStatus: "extracted",
        extractedText: extracted.full_text, extractedChunksCount: extracted.chunks.length,
      });
      savedDocs.push(doc.toPublicJSON());
    }
    attachAttempted = true;
    const updated = await Claim.findOneAndUpdate(
      snapshotFilter(claim), invalidateUpdate({ $push: { documents: { $each: plannedIds } } }),
      { new: true, runValidators: true }
    );
    if (!updated) { attachAttempted = false; throw conflictError(); }
    attached = true;
    res.status(201).json({
      success: true, message: `${savedDocs.length} document(s) uploaded; rerun verification.`,
      documents: savedDocs, inputRevision: updated.inputRevision,
    });
  } catch (err) {
    if (!attached && attachAttempted) {
      // A connection failure can leave the write outcome uncertain. Do not
      // delete files that may already be referenced by a committed claim.
      try {
        const current = await Claim.findById(req.claim._id);
        const refs = new Set((current?.documents || []).map(String));
        keepForReconciliation = plannedIds.some(id => refs.has(String(id)));
      } catch { keepForReconciliation = true; }
    }
    if (!attached && !keepForReconciliation) {
      try { await EvidenceDocument.deleteMany({ _id: { $in: plannedIds } }); }
      catch { console.warn("[Upload cleanup] Staged records require cleanup."); }
      for (const file of uploadedFiles) await safeUnlinkStored(file.filename);
    } else if (keepForReconciliation) {
      console.warn("[Upload cleanup] Attachment outcome uncertain; retained files for reconciliation.");
    }
    next(err);
  }
};

export const deleteClaimDocument = async (req, res, next) => {
  try {
    const claim = await findOwnedClaimOrError(req.params.id, req.user);
    const { docId } = req.params;
    if (!isValidObjectId(docId)) throw badRequest("Invalid document ID format.");
    if (!claim.documents.some(id => String(id) === docId)) {
      throw Object.assign(new Error("Document not found on this claim."), { statusCode: 404 });
    }
    const doc = await EvidenceDocument.findOne({ _id: docId, claim: claim._id });
    if (!doc) throw Object.assign(new Error("Document not found on this claim."), { statusCode: 404 });
    const result = await Claim.findOneAndUpdate(
      snapshotFilter(claim), invalidateUpdate({ $pull: { documents: doc._id } }), { new: true }
    );
    if (!result) throw conflictError();
    // Ref detached first, so failed cleanup cannot leave a visible stale result.
    try { await doc.deleteOne(); } catch { console.warn("[Evidence cleanup] Staged record requires cleanup."); }
    await safeUnlinkStored(doc.storedName);
    res.status(200).json({ success: true, message: "Document removed; rerun verification.", inputRevision: result.inputRevision });
  } catch (err) { next(err); }
};
