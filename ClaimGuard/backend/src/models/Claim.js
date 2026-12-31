import mongoose from "mongoose";

export const CLAIM_CATEGORIES = [
  "electronics",
  "appliances",
  "ecommerce",
  "warranty",
  "refund",
  "delivery",
  "billing",
  "other",
];

export const CLAIM_STATUSES = [
  "draft",
  "submitted",
  "analyzing",
  "verified",
  "needs_evidence",
  "contradictory",
  "resolved",
];

const claimSchema = new mongoose.Schema(
  {
    user: {
      type: mongoose.Schema.Types.ObjectId,
      ref: "User",
      required: true,
      index: true,
    },
    title: {
      type: String,
      required: [true, "Claim title is required"],
      trim: true,
      minlength: [5, "Title must be at least 5 characters"],
      maxlength: [160, "Title cannot exceed 160 characters"],
    },
    complaintText: {
      type: String,
      required: [true, "Complaint description is required"],
      trim: true,
      minlength: [20, "Please describe the complaint in at least 20 characters"],
      maxlength: [10000, "Complaint description cannot exceed 10,000 characters"],
    },
    category: {
      type: String,
      enum: CLAIM_CATEGORIES,
      default: "other",
    },
    merchant: {
      type: String,
      trim: true,
      maxlength: [120, "Merchant name cannot exceed 120 characters"],
      default: "",
    },
    orderId: {
      type: String,
      trim: true,
      maxlength: [80, "Order ID cannot exceed 80 characters"],
      default: "",
    },
    claimAmount: {
      type: Number,
      min: [0, "Claim amount cannot be negative"],
      default: null,
    },
    currency: {
      type: String,
      trim: true,
      uppercase: true,
      default: "INR",
    },
    purchaseDate: {
      type: Date,
      default: null,
    },
    status: {
      type: String,
      enum: CLAIM_STATUSES,
      default: "submitted",
    },
    documents: [
      {
        type: mongoose.Schema.Types.ObjectId,
        ref: "EvidenceDocument",
      },
    ],
    inputRevision: { type: Number, default: 0, min: 0 },
    verificationRunId: { type: String, default: null },
    verificationStartedAt: { type: Date, default: null },
    // Stores the latest 3-approach comparison & Evidence Sufficiency Gateway output (Phase 8)
    latestVerification: {
      type: mongoose.Schema.Types.Mixed,
      default: null,
    },
  },
  {
    timestamps: true,
  }
);

const Claim = mongoose.model("Claim", claimSchema);

export default Claim;
