import jwt from "jsonwebtoken";
import env from "../config/env.js";

export const generateToken = (user) => {
  if (!env.jwtSecret) {
    throw new Error("JWT_SECRET is missing in backend/.env");
  }

  return jwt.sign(
    {
      userId: user._id.toString(),
      role: user.role,
    },
    env.jwtSecret,
    {
      algorithm: "HS256",
      expiresIn: env.jwtExpiresIn,
    }
  );
};
