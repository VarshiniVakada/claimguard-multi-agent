import multer from "multer";
import path from "path";
import fs from "fs";
import crypto from "crypto";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const UPLOAD_DIR = path.resolve(__dirname, "../../uploads");

// Ensure uploads directory always exists
if (!fs.existsSync(UPLOAD_DIR)) {
  fs.mkdirSync(UPLOAD_DIR, { recursive: true });
}

const ALLOWED_EXTENSIONS = new Set([".pdf", ".docx", ".txt"]);
const ALLOWED_MIME_TYPES = new Set([
  "application/pdf",
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
  "text/plain",
]);

const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB per file
const MAX_FILES_PER_REQUEST = 5;

const storage = multer.diskStorage({
  destination: (_req, _file, cb) => {
    cb(null, UPLOAD_DIR);
  },
  filename: (_req, file, cb) => {
    const ext = path.extname(file.originalname).toLowerCase();
    const safeRandom = crypto.randomBytes(8).toString("hex");
    cb(null, `${Date.now()}-${safeRandom}${ext}`);
  },
});

const fileFilter = (_req, file, cb) => {
  const ext = path.extname(file.originalname).toLowerCase();
  if (!ALLOWED_EXTENSIONS.has(ext) || !ALLOWED_MIME_TYPES.has(file.mimetype)) {
    const err = new Error(
      `Unsupported file type for "${file.originalname}". Allowed formats: PDF, DOCX, TXT.`
    );
    err.statusCode = 400;
    return cb(err, false);
  }
  cb(null, true);
};

const uploader = multer({
  storage,
  fileFilter,
  limits: {
    fileSize: MAX_FILE_SIZE_BYTES,
    files: MAX_FILES_PER_REQUEST,
  },
});

// Wrapper converts Multer-specific errors into clean HTTP 400 responses
export const uploadEvidenceFiles = (req, res, next) => {
  uploader.array("files", MAX_FILES_PER_REQUEST)(req, res, (err) => {
    if (!err) return next();

    if (err instanceof multer.MulterError) {
      if (err.code === "LIMIT_FILE_SIZE") {
        err.message = "File is too large. Maximum allowed size is 10 MB per file.";
      } else if (err.code === "LIMIT_FILE_COUNT") {
        err.message = `You can upload at most ${MAX_FILES_PER_REQUEST} files at a time.`;
      } else if (err.code === "LIMIT_UNEXPECTED_FILE") {
        err.message = 'Use the form-data field name "files" when uploading documents.';
      }
      err.statusCode = 400;
    }

    next(err);
  });
};
