import mongoose from "mongoose";

export const DOCUMENT_TYPES = [
  "invoice",
  "warranty",
  "bank_statement",
  "delivery_log",
  "service_report",
  "official_email",
  "chat_log",
  "other",
];

const documentSchema = new mongoose.Schema(
  {
    claim: {
      type: mongoose.Schema.Types.ObjectId,
      ref: "Claim",
      required: true,
      index: true,
    },
    uploadedBy: {
      type: mongoose.Schema.Types.ObjectId,
      ref: "User",
      required: true,
    },
    originalName: {
      type: String,
      required: true,
      trim: true,
    },
    storedName: {
      type: String,
      required: true,
      unique: true,
    },
    filePath: {
      type: String,
      required: true,
    },
    mimeType: {
      type: String,
      required: true,
    },
    sizeBytes: {
      type: Number,
      required: true,
    },
    // Tagged document category used by ClaimGuard's Evidence Reliability Scorer (Phase 7)
    documentType: {
      type: String,
      enum: DOCUMENT_TYPES,
      default: "other",
    },
    sourceLabel: {
      type: String,
      trim: true,
      maxlength: [200, "Source label cannot exceed 200 characters"],
      default: "",
    },
    extractionStatus: {
      type: String,
      enum: ["pending", "extracted", "failed"],
      default: "pending",
    },
    extractedText: {
      type: String,
      default: "",
      select: false,
    },
    extractedChunksCount: {
      type: Number,
      default: 0,
    },
  },
  {
    timestamps: true,
  }
);

documentSchema.methods.toPublicJSON = function () {
  return {
    id: this._id,
    claim: this.claim,
    originalName: this.originalName,
    mimeType: this.mimeType,
    sizeBytes: this.sizeBytes,
    documentType: this.documentType,
    sourceLabel: this.sourceLabel,
    extractionStatus: this.extractionStatus,
    extractedChunksCount: this.extractedChunksCount,
    createdAt: this.createdAt,
  };
};

const EvidenceDocument = mongoose.model("EvidenceDocument", documentSchema);

export default EvidenceDocument;
