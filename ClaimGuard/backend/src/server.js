import app from "./app.js";
import env from "./config/env.js";
import connectDB from "./config/db.js";

const startServer = async () => {
  if (env.aiServiceKey.length < 32) throw new Error("Set the same random AI_SERVICE_KEY (32+ characters) in backend and ai-service .env.");
  if (!env.jwtSecret || (env.nodeEnv === "production" && env.jwtSecret.length < 32))
    throw new Error("Configure a strong JWT_SECRET before starting.");
  await connectDB();

  app.listen(env.port, () => {
    console.log(`[Server] ClaimGuard backend running at http://localhost:${env.port}`);
    console.log(`[Server] Health check: http://localhost:${env.port}/api/health`);
  });
};

startServer();
