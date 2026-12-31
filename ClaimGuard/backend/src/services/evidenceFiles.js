import fs from "node:fs/promises";
import { constants } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const UPLOAD_DIR = fileURLToPath(new URL("../../uploads/", import.meta.url));
export const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024;
const EXTENSIONS = new Set([".pdf", ".docx", ".txt"]);
const badFile = (message) => Object.assign(new Error(message), { statusCode: 400 });

export const storedEvidencePath = (storedName, root = UPLOAD_DIR) => {
  if (typeof storedName !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,254}$/.test(storedName)
      || !EXTENSIONS.has(path.extname(storedName).toLowerCase())) {
    throw badFile("Invalid stored evidence identifier.");
  }
  return path.join(root, storedName);
};

export async function readStoredEvidence(storedName, root = UPLOAD_DIR) {
  const filePath = storedEvidencePath(storedName, root);
  const info = await fs.lstat(filePath);
  if (!info.isFile() || info.isSymbolicLink() || info.size < 1 || info.size > MAX_FILE_SIZE_BYTES)
    throw badFile("Evidence file is unreadable or exceeds the size limit.");
  const [realRoot, realFile] = await Promise.all([fs.realpath(root), fs.realpath(filePath)]);
  if (path.dirname(realFile) !== realRoot) throw badFile("Evidence is outside the upload directory.");
  const file = await fs.open(filePath, constants.O_RDONLY | (constants.O_NOFOLLOW || 0));
  try {
    const opened = await file.stat();
    if (!opened.isFile() || opened.dev !== info.dev || opened.ino !== info.ino || opened.size < 1 || opened.size > MAX_FILE_SIZE_BYTES)
      throw badFile("Invalid evidence file.");
    // Fixed-size read prevents unbounded allocation even if the file grows.
    const bytes = Buffer.alloc(opened.size + 1);
    let length = 0;
    while (length < bytes.length) {
      const { bytesRead } = await file.read(bytes, length, bytes.length - length, length);
      if (!bytesRead) break;
      length += bytesRead;
    }
    if (length !== opened.size) throw badFile("Evidence changed while reading.");
    return bytes.subarray(0, length);
  } finally { await file.close(); }
}

export function validateEvidenceBytes(bytes, originalName) {
  const ext = path.extname(originalName).toLowerCase();
  if (!Buffer.isBuffer(bytes) || bytes.length === 0 || bytes.length > MAX_FILE_SIZE_BYTES || !EXTENSIONS.has(ext))
    throw badFile("Invalid evidence type or file size.");
  if (ext === ".pdf" && (!bytes.subarray(0, 5).equals(Buffer.from("%PDF-")) || !bytes.subarray(-2048).includes(Buffer.from("%%EOF"))))
    throw badFile("Invalid PDF content.");
  if (ext === ".docx" && !bytes.subarray(0, 4).equals(Buffer.from([0x50, 0x4b, 3, 4])))
    throw badFile("Invalid DOCX content.");
  if (ext === ".txt") {
    let decoded;
    try { decoded = new TextDecoder("utf-8", { fatal: true }).decode(bytes); }
    catch { decoded = bytes.toString("latin1"); }
    if (!decoded.trim() || /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]/.test(decoded)) throw badFile("Invalid or empty text document.");
  }
  return ext;
}

export async function safeUnlinkStored(storedName, root = UPLOAD_DIR) {
  try { await fs.unlink(storedEvidencePath(storedName, root)); }
  catch (err) {
    if (err.code !== "ENOENT") console.warn("[Evidence cleanup] File could not be removed; review storage.");
  }
}
