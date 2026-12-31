import User from "../models/User.js";
import { generateToken } from "../utils/generateToken.js";

// POST /api/auth/register
export const registerUser = async (req, res, next) => {
  try {
    const { name, email, password } = req.body || {};

    if (!name || !email || !password) {
      const error = new Error("Please provide name, email, and password.");
      error.statusCode = 400;
      return next(error);
    }

    if (String(password).length < 6) {
      const error = new Error("Password must be at least 6 characters long.");
      error.statusCode = 400;
      return next(error);
    }

    const normalizedEmail = String(email).trim().toLowerCase();
    const existingUser = await User.findOne({ email: normalizedEmail });

    if (existingUser) {
      const error = new Error("An account with this email already exists.");
      error.statusCode = 409;
      return next(error);
    }

    const user = await User.create({
      name: String(name).trim(),
      email: normalizedEmail,
      password: String(password),
    });

    const token = generateToken(user);

    res.status(201).json({
      success: true,
      message: "Account registered successfully.",
      token,
      user: user.toPublicJSON(),
    });
  } catch (err) {
    if (err.name === "ValidationError") {
      err.statusCode = 400;
    } else if (err.code === 11000) {
      err.message = "An account with this email already exists.";
      err.statusCode = 409;
    }
    next(err);
  }
};

// POST /api/auth/login
export const loginUser = async (req, res, next) => {
  try {
    const { email, password } = req.body || {};

    if (!email || !password) {
      const error = new Error("Please provide both email and password.");
      error.statusCode = 400;
      return next(error);
    }

    const normalizedEmail = String(email).trim().toLowerCase();
    const user = await User.findOne({ email: normalizedEmail }).select("+password");

    if (!user || !(await user.comparePassword(String(password)))) {
      const error = new Error("Invalid email or password.");
      error.statusCode = 401;
      return next(error);
    }

    const token = generateToken(user);

    res.status(200).json({
      success: true,
      message: "Login successful.",
      token,
      user: user.toPublicJSON(),
    });
  } catch (err) {
    next(err);
  }
};

// GET /api/auth/me (protected)
export const getMe = async (req, res) => {
  res.status(200).json({
    success: true,
    user: req.user.toPublicJSON(),
  });
};
