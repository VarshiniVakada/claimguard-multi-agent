import { Router } from "express";
import env from "../config/env.js";
import { getDatabaseStatus } from "../config/db.js";
import { checkAiServiceHealth } from "../services/aiServiceClient.js";

const router = Router();

// GET /api/health
router.get("/", (req, res) => {
  const db = getDatabaseStatus();

  res.status(200).json({
    success: true,
    service: "ClaimGuard Backend API",
    environment: env.nodeEnv,
    timestamp: new Date().toISOString(),
    uptimeSeconds: Math.round(process.uptime()),
    database: { status: db.status },
  });
});

// GET /api/health/ai
router.get("/ai", async (_req, res) => {
  const aiStatus = await checkAiServiceHealth();
  res.status(aiStatus.online ? 200 : 503).json({
    success: aiStatus.online,
    online: aiStatus.online,
    version: aiStatus.details?.version || null,
  });
});

export default router;
