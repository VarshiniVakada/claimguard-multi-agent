import { Router } from "express";
import { protect } from "../middleware/authMiddleware.js";
import { uploadEvidenceFiles } from "../middleware/uploadMiddleware.js";
import {
  verifyClaimOwnership,
  createClaim,
  getClaims,
  getClaimById,
  updateClaim,
  deleteClaim,
  uploadClaimDocuments,
  deleteClaimDocument,
} from "../controllers/claimController.js";
import {
  verifyClaim,
  getClaimVerification,
} from "../controllers/verificationController.js";

const router = Router();

// Every claim endpoint requires a valid JWT Bearer token
router.use(protect);

router.route("/").post(createClaim).get(getClaims);

router.route("/:id").get(getClaimById).patch(updateClaim).delete(deleteClaim);

// verifyClaimOwnership runs BEFORE multer so unauthorized requests never write files to disk
router.post("/:id/documents", verifyClaimOwnership, uploadEvidenceFiles, uploadClaimDocuments);
router.delete("/:id/documents/:docId", deleteClaimDocument);

// Claim verification & 3-approach comparison routes (Phase 8)
router.post("/:id/verify", verifyClaim);
router.get("/:id/verification", getClaimVerification);

export default router;
