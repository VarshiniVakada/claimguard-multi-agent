import mongoose from "mongoose";
import env from "./env.js";

const READY_STATE_LABELS = {
  0: "disconnected",
  1: "connected",
  2: "connecting",
  3: "disconnecting",
};

const isPlaceholderUri = (uri) =>
  !uri || uri.includes("<username>") || uri.includes("<password>") || uri.includes("cluster0.xxxxx");

export const getDatabaseStatus = () => {
  if (isPlaceholderUri(env.mongodbUri)) {
    return {
      status: "not_configured",
      database: null,
      host: null,
    };
  }

  return {
    status: READY_STATE_LABELS[mongoose.connection.readyState] || "unknown",
    database: mongoose.connection.name || null,
    host: mongoose.connection.host || null,
  };
};

const connectDB = async () => {
  if (isPlaceholderUri(env.mongodbUri)) {
    console.warn(
      "[DB] MONGODB_URI is not configured yet. Paste your MongoDB Atlas URI into backend/.env and restart the server."
    );
    return false;
  }

  try {
    const conn = await mongoose.connect(env.mongodbUri, {
      serverSelectionTimeoutMS: 8000,
    });
    console.log(`[DB] Connected to MongoDB Atlas: ${conn.connection.host}/${conn.connection.name}`);
    return true;
  } catch (error) {
    console.error(`[DB] Connection failed: ${error.message}`);
    console.error(
      "[DB] Check: (1) username/password in backend/.env, (2) URL-encoded special chars in password, (3) Atlas Network Access allows your IP."
    );
    return false;
  }
};

export default connectDB;
