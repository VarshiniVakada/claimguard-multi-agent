// Small bounded in-process limiter for the local/single-instance deployment.
// Distributed deployments should replace this with a shared limiter at the edge.
const WINDOW_MS = 15 * 60_000;
const MAX_ATTEMPTS = 30;
const MAX_KEYS = 10_000;
const buckets = new Map();

export function authRateLimit(req, res, next) {
  const now = Date.now();
  const key = req.ip || req.socket?.remoteAddress || "unknown";
  if (!buckets.has(key) && buckets.size >= MAX_KEYS) {
    for (const [k, b] of buckets) if (b.expires <= now) buckets.delete(k);
    if (buckets.size >= MAX_KEYS) {
      return res.status(429).json({ success: false, message: "Too many authentication requests. Try later." });
    }
  }
  let bucket = buckets.get(key);
  if (!bucket || bucket.expires <= now) {
    bucket = { expires: now + WINDOW_MS, attempts: 0 };
    buckets.set(key, bucket);
  }
  bucket.attempts += 1;
  if (bucket.attempts > MAX_ATTEMPTS) {
    res.set("Retry-After", String(Math.max(1, Math.ceil((bucket.expires - now) / 1000))));
    return res.status(429).json({ success: false, message: "Too many authentication requests. Try later." });
  }
  next();
}
