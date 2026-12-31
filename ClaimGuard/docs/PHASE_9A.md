# ClaimGuard Phase 9A — verification and security hardening

Pipeline version: `phase-9a-v1`. FastAPI service version: `0.8.0`.

This change set is derived from the saved `ClaimGuard (2).zip` source snapshot, not a verified live checkout of GitHub. Its SHA-256 was unchanged before and after the work. The original archive, evaluation scripts, datasets and historical outputs were not edited. The original GitHub repository and the new remote were not written to. The target development branch is `phase-9a-verification-security`.

## What changed

- Conservative atomic decomposition of coordinated clauses and explicit warranty concessions. Original sentence text is retained in `source_text`. Dates including hyphenated named months, currency amounts, order references and product wording are preserved. Attribution/conditional clauses are intentionally not split indiscriminately.
- Basic RAG still uses chunk-level FAISS; Full ClaimGuard uses sentence and adjacent-line evidence windows, exact source IDs, optional PDF page and parent chunk IDs, and semantic retrieval with a modest lexical reranking term. Common extraction and decomposition changes affect the live comparison; historical baseline metrics are not recalculated.
- Eligible entailment is not discarded merely because surface words differ. A neutral premise is not counted as support just because FAISS ranked it highly. Order references, dates, amount roles and currency prevent mismatched evidence. No explicit link or a missing value is insufficient evidence, not a contradiction. Ambiguous refund settlement/delivery differences and different invoice/ledger amount roles require clarification instead of an automatic contradictory label.
- The existing threshold configuration (0.60, 0.40, 0.55 defaults) and main score weights remain in place. Coverage/reliability come from grounded evidence, not arbitrary retrieval. A sufficient outcome requires every factual claim to be supported. Explicit linked contradictions continue to take precedence and route to manual review. Scores are heuristic decision scores, not calibrated probabilities; evidence-type priors do not authenticate a document.
- Full ClaimGuard generates deterministic assessments from verified passages and the Gateway decision. Optional Ollama receives a gateway-compatible recommendation allowlist and may select an action ID only; malformed or out-of-allowlist responses fall back to a deterministic recommendation. The ordinary LLM and Basic RAG remain explicitly unverified comparison approaches.
- Internal AI endpoints require a shared service key; the old path extraction endpoint returns 410. Backend reads only a trusted stored evidence filename rooted in the upload folder and sends authenticated multipart bytes. PDF, DOCX and TXT content is validated; document size, expanded ZIP contents, extraction text/page count and HTTP/body limits are bounded. Uploads require the Python service to be running (not the LLM or embedding models).
- Authenticated ownership remains required. Upload records are staged before one atomic attachment; clear failures roll back staged rows/files. Actual upload/evidence sets are taken from the claim's attached IDs. Claim mutations atomically increment input revision and clear stale verification. A unique run ID and revision-guarded write discard late results. A 20-minute lease allows a crashed verification operation to be replaced. Legacy results cannot be presented as current on the new pipeline.
- The UI uses structured provenance, distinguishes support, conflict, neutral retrieved context and document-level review, and reloads current state. Errors are sanitized; JWT algorithm is pinned; login/register have an in-memory rate limiter.

## Mandatory one-time setup (Windows CMD)

**Use a separate development MongoDB database** (e.g. `claimguard_phase9a`), not the historical production/research database. Copy only development fixtures you are authorized to use; do not overwrite/reset the old database. If using Atlas, set the desired database name in the URI. Keep all real credentials out of Git.

Generate a new inter-service secret:

```cmd
node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"
```

Add **the identical generated value** to your existing `backend/.env` and `ai-service/.env`:

```dotenv
AI_SERVICE_KEY=<generated-secret>
```

Do not replace other values in .env files with example placeholders. Use a strong JWT secret, keep FastAPI and Ollama loopback-only, and keep the service key out of frontend code, public Git, screenshots and Postman exports. If no key is configured, AI routes return 503; incorrect key returns 401. Production backend environment requires a strong JWT secret.

Open three terminals in the updated project. Start Python first, then backend, then frontend:

```cmd
cd ai-service
.venv\Scripts\activate
python -m pip install -r requirements-dev.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```cmd
cd backend
npm ci
npm run dev
```

```cmd
cd frontend
npm install
npm run dev
```

Ollama is optional for gateway-only verification. For the three-approach live narrative comparison, start `ollama serve` if not already running and ensure `llama3.2:3b` is installed. The live embedding and NLI models must be available; model files may need to download the first time. Original uploaded file paths from a different project directory are not followed. Reupload development evidence into this workspace if necessary.

## Postman / API contract

- Backend routes and Bearer JWT authentication are unchanged: upload to `POST http://localhost:5000/api/claims/{claimId}/documents` with multipart `files` (PDF/DOCX/TXT), `documentType` and optional `sourceLabel`. The owner must be authenticated and the AI service must be running.
- Verify: `POST http://localhost:5000/api/claims/{claimId}/verify` with Bearer JWT and JSON `{"topK":4,"runLlm":false}`. Set `runLlm:true` only when Ollama is available.
- Direct AI testing now needs the `X-ClaimGuard-Service-Key` header (value from local AI_SERVICE_KEY). `POST http://127.0.0.1:8000/api/extract`: multipart field `file`, `document_type`, optional `document_id`. Former `/api/extract-path` is intentionally retired. `GET /health` remains available.
- `GET /api/claims/{claimId}/verification` returns 404 for unverified or invalidated/legacy records. A late or overlapping verification returns 409. Reload and retry after evidence mutations.

## Test results from this environment

- Python: `python -m unittest discover -s tests -v` — **35 passed**, including all four ESG decisions, paraphrase handling, monetary role/currency and order isolation, missing evidence/date, report-vs-defect, explicit contradiction, conflicting sources, source identity and page provenance, allowed/rejected Ollama output, FastAPI auth/path retirement, upload size/type/content, and document validation. The NLI/model predictions and FAISS store calls were simulated in dedicated tests; actual PDF, DOCX, TXT extraction and actual FastAPI requests were exercised.
- Node: `npm test` — **15 passed**. Real Express HTTP requests, multipart uploads, JWT, file validation and cleanup exercised; MongoDB operations and AI HTTP responses mocked to test revision guards, rollback, authorization, successful upload/verification and deletion.
- All backend source files passed `node --check`; `git diff --check` passed. Existing backend dependency tree loaded from the baseline ZIP; offline npm installation was unavailable.
- Full live embedding/FAISS/NLI/Ollama inference, live MongoDB integration, current dependency vulnerability scanning, Windows-specific behavior and Vite production build remain unverified. Frontend dependency installation failed in the offline workspace. This is not a research accuracy measurement.

## Local integration gate before Phase 9B

Run from ai-service (in the activated venv):

```cmd
python -m unittest discover -s tests -v
python tests/live_phase9a_smoke.py
python tests/live_phase9a_smoke.py --ollama
```

The smoke case is a new development example with a repair estimate, product defect, warranty and refusal. Inspect factual claims, exact passage citations and Gateway decision; it does not assert an accuracy score. Do not tune on the independent held-out AVeriTeC or synthetic test cases. Run your previous television experiment separately as a development case only if it is not part of a held-out dataset.

Run from backend:

```cmd
npm test
npm audit
```

Run from frontend:

```cmd
npm run build
npm audit
```

Manually test: register in the new database, submit a claim, attach invoice/warranty/service report, verify with `runLlm:false`, verify with `runLlm:true`, remove a document and confirm result disappears; edit complaint and confirm result disappears; test contradictory/insufficient cases with new development data, and verify another account cannot access your claim. Confirm no stale results after concurrent verification and document edit.

Record all future evaluations in a new Phase 9A output directory/version. The reported historical results remain as recorded: consumer held-out accuracy 78.26%, macro F1 85.28%; AVeriTeC development fusion accuracy 70%; AVeriTeC independent holdout accuracy 48.70%, macro F1 44.33%. Do not replace old manifests/results or claim that these metrics improved without evaluation.

## Known limitations / next step

- Claim decomposition and scope checks are conservative rules, not a general linguistic reasoning system. Ambiguous pronouns, multiple transactions, money roles, implicit dates and complex clauses may cause abstention and require human review. NLI and embeddings may still err; exact evidence spans are excerpts, not external document verification.
- Scanned PDFs need OCR (not implemented); unreadable files can be attached with an extraction warning but contribute no text. Formats outside the existing PDF/DOCX/TXT contract are not supported.
- In multi-process deployments use distributed rate limiting, an isolated document-processing sandbox, storage quotas, and an orphan-record reconciliation job. Staging is deliberately compatible with standalone MongoDB, not a cross-collection transaction; a crash/uncertain DB commit can leave inaccessible staging files/rows requiring cleanup. Do not deploy to production without integration and security review.
- No merchant integration and no four-agent architecture were added. Obtain successful local live-model, frontend and database validation before starting Phase 9B.
