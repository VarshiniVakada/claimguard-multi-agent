import jwt from "jsonwebtoken";
import env from "../config/env.js";
import User from "../models/User.js";

// Verifies "Authorization: Bearer <token>" and attaches the logged-in user to req.user
export const protect = async (req, res, next) => {
  try {
    const authHeader = req.headers.authorization || "";

    if (!authHeader.startsWith("Bearer ")) {
      const error = new Error("Authentication required. Please provide a Bearer token.");
      error.statusCode = 401;
      return next(error);
    }

    const token = authHeader.split(" ")[1];

    if (!env.jwtSecret) {
      const error = new Error("Server auth configuration error: JWT_SECRET is not set.");
      error.statusCode = 500;
      return next(error);
    }

    const decoded = jwt.verify(token, env.jwtSecret, { algorithms: ["HS256"] });
    const user = await User.findById(decoded.userId);

    if (!user) {
      const error = new Error("User belonging to this token no longer exists.");
      error.statusCode = 401;
      return next(error);
    }

    req.user = user;
    next();
  } catch (err) {
    if (err.name === "TokenExpiredError") {
      const error = new Error("Your session has expired. Please log in again.");
      error.statusCode = 401;
      return next(error);
    }
    if (err.name === "JsonWebTokenError") {
      const error = new Error("Invalid authentication token.");
      error.statusCode = 401;
      return next(error);
    }
    next(err);
  }
};
