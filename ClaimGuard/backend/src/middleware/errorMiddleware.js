
export const notFound = (req, res, next) => {
  const error = new Error(`Route not found: ${req.method} ${req.originalUrl}`);
  error.statusCode = 404;
  next(error);
};

// Express recognizes error-handling middleware by its 4 parameters: (err, req, res, next)
export const errorHandler = (err, req, res, _next) => {
  const supplied = err.statusCode || err.status;
  const statusCode = Number.isInteger(supplied) && supplied >= 400 && supplied <= 599 ? supplied : 500;

  const response = {
    success: false,
    message: statusCode >= 500 ? "The request could not be completed. Check server logs." : (err.message || "Invalid request."),
  };

  if (statusCode >= 500) console.error("[API error]", err.name || "Error", statusCode);

  res.status(statusCode).json(response);
};
