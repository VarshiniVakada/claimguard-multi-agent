# Phase 9C — Adaptive orchestration and bounded feedback

## Scope and status

Implemented and offline tests passed. This is an adaptive deterministic
four-agent workflow, not a new LLM, autonomous multi-agent conversation,
or merchant integration. It adds a controlled path for a second evidence
search. The existing gateway remains the authority for the final decision.
No real document authentication or human-review queue is added. Existing
manual-review guidance is used when a contradiction is confirmed.

## State machine

1. Claim Analysis Agent: same factual decomposition as Phase 9B.
2. Evidence Retrieval Agent: same initial top-k sentence retrieval and Basic
   RAG chunk retrieval. Basic RAG results are frozen at this point.
3. Evidence Verification Agent: same claim NLI, reliability, entity checks
   and one independent whole-document consistency review.
4. Orchestrator checks the typed verification outputs:
   - No factual claims or no attached searchable evidence: skip feedback.
   - Any already contradicted claim / hard document conflict: skip feedback;
     final gateway routes to manual review.
   - Record review notes: ask for clarification through the existing policy.
   - All claims supported: skip feedback. This does not guarantee SUFFICIENT
     since the case-level gateway still independently evaluates sufficiency.
   - Unsupported/partially supported claims with more possible spans: target
     only those claims, in original claim order, for one wider retrieval.
   - Otherwise, the candidate pool or search budget is exhausted: stop.
5. At most one feedback pass: top-k = min(20, original top-k + 8).
   At most 10 target claims, at most 8 new spans per claim, at most 20 total
   retrieved spans per claim. These are resource bounds, not tuned scoring
   thresholds. No requests to external evidence sources and no generated
   evidence or query text.
   Run only sentence retrieval; no additional Basic RAG retrieval.
   Skip duplicate document/page/text spans already examined. If no novel
   spans exist, stop without running NLI again. Otherwise run the same
   Evidence Verification Agent on only the new spans of the target claims.
   Do not repeat the independent document consistency check.
6. Merge all original and new findings. Max support, reliability and conflict
   risk across the union give the same result as applying the existing
   max-based claim aggregation to the union. Preserve previous evidence,
   conflict notes and exact source IDs; keep new conflicts even if support
   also improves. No scoring or threshold retuning.
7. Decision & Recommendation Agent: run once with all accumulated evidence.
   Render the existing ESG policy and grounded citations. No added LLM calls.
   A failed agent aborts the run rather than producing a gateway result.

The adaptive trace records stop reason, retry count, target claim IDs,
expanded top-k, number of novel spans and claim-level support gaps before and
after the feedback pass. A gap can disappear by becoming contradicted; this
is not automatically an improvement. Examine the actual final verdict.

## Versioning and research reproducibility

- AI health version: 0.9.1, architecture phase-9c-v1.
- HTTP POST /api/verify/compare now defaults to workflow_mode "adaptive".
  Explicit workflow_mode "sequential" selects Phase 9B-style execution.
- Direct Python compare_all_approaches continues to default to "sequential"
  for old research/evaluation callers; pass workflow_mode="adaptive" for new
  experiments. The old Phase 9B smoke script remains sequential.
- Frontend adds an adaptive-search checkbox (checked by default). Uncheck to
  re-run the same complaint and evidence in sequential mode. The backend
  passes workflowMode as workflow_mode and rejects a different architecture
  if a client explicitly requests a mode. Older clients/results remain
  readable, including older traces at the same input revision. Reverify to
  obtain a new adaptive trace. No stale result changes.
- Scoring/revision contract pipeline_version remains phase-9a-v1. Architecture
  version identifies which retrieval policy was used. Record BOTH versions
  in new evaluations. Adaptive decisions may change because different real
  evidence is examined; do not relabel the historical metrics as adaptive.
- Baseline prompts and evidence stay the same across modes. The decision
  stage still runs once and the ordinary LLM and Basic RAG comparisons remain
  two independent baseline generations, outside the workflow trace.
- The existing data, datasets, historical research metrics, model versions,
  .env files, Mongoose update and dependency locks are not modified.
- Known limits: this policy does not seek extra contradictions for already
  supported claims; an incomplete corpus remains incomplete. Expanded retrieval
  rebuilds the sentence FAISS index once, which can add latency. The 420s
  existing backend timeout and file/request budgets are unchanged; no claim
  of a real-time performance improvement. Counts show operational progress,
  not evidence authenticity. All AI classifications may still be wrong.

## Windows installation

Stop all running application processes. Extract the ZIP and open CMD inside
the extracted folder containing apply_phase9c.py. Run:

```cmd
py apply_phase9c.py --project "C:\Users\varsh\OneDrive\Desktop\ClaimGuard_multiagent"
py apply_phase9c.py --project "C:\Users\varsh\OneDrive\Desktop\ClaimGuard_multiagent" --apply
```

Only run the second command if the read-only preflight succeeds. Branch must
be phase-9c-adaptive-orchestration. The installer checks file contents,
accepts CRLF, handles the nested ClaimGuard source root, refuses local
changes, and does not commit or push. Do not run the application inside
the Downloads update folder. No new credentials or dependencies needed.

## Local validation

In CMD:

```cmd
cd /d "C:\Users\varsh\OneDrive\Desktop\ClaimGuard_multiagent\ClaimGuard\ai-service"
.venv\Scripts\activate
python -m unittest discover -s tests -v
python tests\live_phase9c_smoke.py
```

Expected unit/contract suite: 71 tests. The live smoke script tests the
earlier fictional Nova complaint with 0, 3, 4 and 5 documents.
Report the actual model decisions (targets INSUFFICIENT, PARTIAL,
SUFFICIENT and CONTRADICTORY respectively); the 3-document case may trigger
one targeted retry for the unsupported seller refusal. The missing seller
reply must not be invented. The complete and contradictory cases should
normally skip retries if the first pass matches Phase 9B observations.
Actual live predictions can differ; investigate, do not tune on this
example or on any evaluated held-out case. Use --compare-sequential to run
the same input and initial top-k in both workflows; --ollama enables live
generation. The script validates stage order and retry budget, not accuracy.

In backend folder run npm test (25 expected) and npm audit. In frontend
folder run npm run build and npm audit. Start services from the nested
project exactly as in Phase 9B (AI 8000, backend 5000, frontend 5173).
Check http://localhost:8000/health for version 0.9.1 and architecture
phase-9c-v1. No change to MongoDB Atlas database URI or service keys.

Manually test through UI using the existing development complaint:
- Remove all docs: no retry and INSUFFICIENT.
- Attach invoice, warranty card, service report: inspect retry trace;
  missing seller reply must not be fabricated.
- Attach seller reply as official email: SUFFICIENT target with no retry.
- Attach optional conflicting warranty as warranty: CONTRADICTORY target
  and manual-review guidance, without a retry to obtain a preferred verdict.
- Uncheck adaptive-search option, reverify the same inputs, check that the
  sequential trace and three comparisons remain available. Re-enable it.
- Edit/remove evidence: previous result and trace must disappear; rerun.
- Turn Ollama on once for the full comparison. The allowlisted action guard
  and deterministic fallback still apply.

Review Git diff, verify no private .env, uploads or generated files are
tracked and commit/push only to the new branch after checking local tests.

## Offline completion report

- Python: 71 passed = all 52 Phase 9B tests + 19 new Phase 9C tests.
- Node: 25 passed = all 18 Phase 9B tests + 7 new Phase 9C tests.
- 96 total automated tests. No old tests weakened or skipped.
- New tests cover target selection, exact union scoring, successful missing
  support recovery, no proof, no retry on sufficient/conflict, review notes,
  search exhaustion, duplicate-only retry, new contradiction, fixed
  budgets, malformed retry corpus, inference failure, isolated state,
  same baseline prompts and LLM call count, API workflow modes and guarded
  trace persistence.
- LLM/NLI/semantic retrieval and database operations mocked where needed.
  Actual FastAPI and Express HTTP, document extraction and auth regressions
  executed. Node used available baseline dependency tree rather than the
  user's upgraded installed versions. Live embeddings/NLI/Ollama/Atlas and
  frontend production build require local verification.
- Historical results remain as reported: synthetic held-out accuracy
  78.26%, macro F1 85.28%, AVeriTeC development fusion 70%, independent
  holdout accuracy 48.70% and macro F1 44.33%. No new accuracy claim.
