import app from "./app.js";
import env from "./config/env.js";
import connectDB from "./config/db.js";

const startServer = async () => {
  await connectDB();

  app.listen(env.port, () => {
    console.log(`[Server] ClaimGuard backend running at http://localhost:${env.port}`);
    console.log(`[Server] Health check: http://localhost:${env.port}/api/health`);
  });
};

startServer();
