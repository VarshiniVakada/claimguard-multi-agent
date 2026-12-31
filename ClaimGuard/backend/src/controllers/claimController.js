import fs from "fs/promises";
import mongoose from "mongoose";
import Claim from "../models/Claim.js";
import EvidenceDocument, { DOCUMENT_TYPES } from "../models/Document.js";

const safeUnlink = async (filePath) => {
  if (!filePath) return;
  try {
    await fs.unlink(filePath);
  } catch (err) {
    if (err.code !== "ENOENT") {
      console.warn(`[Upload Cleanup] Could not delete ${filePath}: ${err.message}`);
    }
  }
};

const isValidObjectId = (id) => mongoose.Types.ObjectId.isValid(id);

const findOwnedClaimOrError = async (claimId, user) => {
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
      claim,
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
      claims,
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
      claim,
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

    for (const field of allowedFields) {
      if (req.body && Object.prototype.hasOwnProperty.call(req.body, field)) {
        claim[field] = req.body[field];
      }
    }

    await claim.save();
    await claim.populate({
      path: "documents",
      select:
        "originalName mimeType sizeBytes documentType sourceLabel extractionStatus extractedChunksCount createdAt",
    });

    res.status(200).json({
      success: true,
      message: "Claim updated successfully.",
      claim,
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
    const docs = await EvidenceDocument.find({ claim: claim._id });

    for (const doc of docs) {
      await safeUnlink(doc.filePath);
    }

    await EvidenceDocument.deleteMany({ claim: claim._id });
    await claim.deleteOne();

    res.status(200).json({
      success: true,
      message: "Claim and attached documents deleted successfully.",
      deletedDocuments: docs.length,
    });
  } catch (err) {
    next(err);
  }
};

// POST /api/claims/:id/documents (expects verifyClaimOwnership + uploadEvidenceFiles before it)
export const uploadClaimDocuments = async (req, res, next) => {
  const uploadedFiles = req.files || [];

  try {
    if (uploadedFiles.length === 0) {
      const err = new Error('No files uploaded. Attach 1 to 5 files using the "files" field.');
      err.statusCode = 400;
      return next(err);
    }

    const rawType = req.body?.documentType ? String(req.body.documentType).trim() : "other";
    const documentType = DOCUMENT_TYPES.includes(rawType) ? rawType : "other";
    const sourceLabel = req.body?.sourceLabel ? String(req.body.sourceLabel).trim() : "";

    const claim = req.claim;
    const savedDocs = [];

    for (const file of uploadedFiles) {
      const doc = await EvidenceDocument.create({
        claim: claim._id,
        uploadedBy: req.user._id,
        originalName: file.originalname,
        storedName: file.filename,
        filePath: file.path,
        mimeType: file.mimetype,
        sizeBytes: file.size,
        documentType,
        sourceLabel,
      });

      claim.documents.push(doc._id);
      savedDocs.push(doc.toPublicJSON());
    }

    await claim.save();

    res.status(201).json({
      success: true,
      message: `${savedDocs.length} document(s) uploaded successfully.`,
      documents: savedDocs,
    });
  } catch (err) {
    for (const file of uploadedFiles) {
      await safeUnlink(file.path);
    }
    next(err);
  }
};

// DELETE /api/claims/:id/documents/:docId
export const deleteClaimDocument = async (req, res, next) => {
  try {
    const claim = await findOwnedClaimOrError(req.params.id, req.user);
    const { docId } = req.params;

    if (!isValidObjectId(docId)) {
      const err = new Error("Invalid document ID format.");
      err.statusCode = 400;
      return next(err);
    }

    const doc = await EvidenceDocument.findOne({ _id: docId, claim: claim._id });
    if (!doc) {
      const err = new Error("Document not found on this claim.");
      err.statusCode = 404;
      return next(err);
    }

    await safeUnlink(doc.filePath);
    await doc.deleteOne();

    claim.documents = claim.documents.filter((id) => id.toString() !== docId);
    await claim.save();

    res.status(200).json({
      success: true,
      message: "Document deleted successfully.",
    });
  } catch (err) {
    next(err);
  }
};
