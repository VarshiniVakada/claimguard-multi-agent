// A verification is valid only for the complaint/evidence revision it examined.
export const PIPELINE_VERSION = "phase-9a-v1";
export const revisionOf = (claim) => Number.isSafeInteger(claim.inputRevision) ? claim.inputRevision : 0;
export const revisionFilter = (revision) => revision === 0
  ? { $or: [{ inputRevision: 0 }, { inputRevision: { $exists: false } }] }
  : { inputRevision: revision };

export const currentVerification = (claim) =>
  claim.latestVerification?.pipelineVersion === PIPELINE_VERSION &&
  claim.latestVerification?.inputRevision === revisionOf(claim);

export const invalidationFields = () => ({
  status: "submitted", latestVerification: null,
  verificationRunId: null, verificationStartedAt: null,
});

export const invalidateUpdate = (update = {}) => ({
  ...update,
  $set: { ...(update.$set || {}), ...invalidationFields() },
  $inc: { ...(update.$inc || {}), inputRevision: 1 },
});

export const snapshotFilter = (claim) => ({ _id: claim._id, ...revisionFilter(revisionOf(claim)) });
export const activeRunFilter = (claim, runId) => ({
  ...snapshotFilter(claim), verificationRunId: runId, status: "analyzing",
});

export const publicClaim = (claim) => {
  const obj = typeof claim.toObject === "function" ? claim.toObject() : { ...claim };
  if (!currentVerification(obj)) {
    obj.latestVerification = null;
    if (["verified", "contradictory", "needs_evidence"].includes(obj.status)) obj.status = "submitted";
  }
  delete obj.verificationRunId;
  delete obj.verificationStartedAt;
  return obj;
};

export const conflictError = (message = "Claim changed while the operation was running. Reload and try again.") =>
  Object.assign(new Error(message), { statusCode: 409 });
