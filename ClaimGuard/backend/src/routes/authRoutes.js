import { Router } from "express";
import { registerUser, loginUser, getMe } from "../controllers/authController.js";
import { authRateLimit } from "../middleware/authRateLimit.js";
import { protect } from "../middleware/authMiddleware.js";

const router = Router();

router.post("/register", authRateLimit, registerUser);
router.post("/login", authRateLimit, loginUser);
router.get("/me", protect, getMe);

export default router;
