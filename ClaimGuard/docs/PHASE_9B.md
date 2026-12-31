# Phase 9B — Four-agent verification architecture

Status: implemented, offline regression tests passed. Local live-model and browser
integration are required before declaring the phase locally validated.

## Architecture

The authenticated FastAPI comparison route keeps its request/response contract.
The deterministic Python orchestrator (not an agent) creates a new WorkflowState
per run and invokes exactly these four agents in order:

| Agent | Objective | Tools | Output |
|---|---|---|---|
| Claim Analysis | Preserve factual atomic propositions and entities | Phase 9A claim extractor | ClaimAnalysisOutput |
| Evidence Retrieval | Retrieve source-linked evidence for each claim | Existing chunk FAISS for Basic RAG; sentence FAISS for full | EvidenceRetrievalOutput |
| Evidence Verification | Assign claim support and scoped contradiction; independently review document records | Batched NLI, reliability, entity checks, document consistency review | EvidenceVerificationOutput |
| Decision & Recommendation | Apply ESG to assessed claims, apply review findings, cite exact evidence and produce a guarded resolution | ESG, citation renderer, allowlisted optional Ollama action | DecisionOutput |

Each agent declares its objective, tools, Pydantic input and output contracts.
The hierarchy is agents/base_agent.py, orchestration/contracts.py,
orchestration/workflow_state.py and orchestration/agent_orchestrator.py.
The orchestrator validates stage boundaries, logs only stage IDs/status/duration
and a generated run ID; failure stops downstream processing. Unexpected errors
do not produce a fake evidence verdict. This is a deterministic sequential
four-agent system, not an autonomous conversational agent system. Conditional
rerouting, feedback loops and reviewer workflow are deliberately deferred.

The existing comparator still executes the ordinary LLM and Basic RAG
baselines separately; they never receive NLI or ESG outputs. The full workflow
now executes before the two baseline generations. Baseline prompts/features,
model settings and count of Ollama requests are unchanged. Because scheduling
changed, live latency and stochastic LLM prose need not match earlier runs.
The recorded agent trace includes both retrieval strategies but excludes
the baseline LLM generations; it is not an isolated full-pipeline benchmark.

## Compatibility and safety

- Existing ESG formula, rules, thresholds, support/contradiction scoring,
  sentence retrieval, citation safeguards and action allowlist are unchanged.
- `evaluate_evidence_sufficiency` and `apply_evidence_conflict_review` remain
  compatible service entry points. The former is separated into claim-level
  assessment and gateway aggregation; the latter separates finding from applying.
- `pipeline_version: phase-9a-v1` continues to identify scoring/invalidation
  semantics. New `architecture_version: phase-9b-v1` identifies the workflow.
  AI service health version is 0.9.0.
- The compare response has a new `agent_trace` (four ordered stages and elapsed
  milliseconds). Backend validates and persists only the allowlisted metadata
  under the existing revision/run guard. The frontend shows the trace only for
  a current, traced verification. Phase 9A historical records remain valid but
  have no agent trace until you reverify. Failures do not save a partial trace.
- No new dependencies, secrets, database migrations, integrations, research
  results or datasets are required. Keep the same isolated development database
  and configured service key. Do not upload real .env files to public Git.
- No changes to user-updated package manifests or lockfiles.

## Windows installation and validation

Stop the running AI, backend and frontend processes. Extract the update ZIP;
run these commands in the extracted update folder (not the project):

```cmd
py apply_phase9b.py --project "C:\Users\varsh\OneDrive\Desktop\ClaimGuard_multiagent"
py apply_phase9b.py --project "C:\Users\varsh\OneDrive\Desktop\ClaimGuard_multiagent" --apply
```

The first command is a read-only checksum/branch check; the second writes only
if it passes. Do not bypass a mismatch. Actual source is under
`ClaimGuard_multiagent\ClaimGuard`, not the extracted update package.
There are no changes to .env, MongoDB credentials, research outputs, package
versions or Git history. Restart all three running services from the nested
project. Do not run them from the ZIP folder.

Open CMD at the repository root and run the tests:

```cmd
cd ClaimGuard\ai-service
.venv\Scripts\activate
python -m unittest discover -s tests -v
python tests\live_phase9b_smoke.py
```

The smoke test repeats the fictional Nova development case with zero, three,
four and five attached documents. It prints actual decisions, claim scores and
four-agent traces. Targets are INSUFFICIENT, PARTIAL, SUFFICIENT, CONTRADICTORY.
Actual model decisions may differ; record them, do not tune thresholds on this
example or on any held-out cases. The optional `--ollama` adds live generation.
Expected 52 unit/integration tests, not including smoke tests.

In a separate CMD:

```cmd
cd /d "C:\Users\varsh\OneDrive\Desktop\ClaimGuard_multiagent\ClaimGuard\backend"
npm test
npm audit
```

Expected 18 backend tests. In frontend:

```cmd
cd /d "C:\Users\varsh\OneDrive\Desktop\ClaimGuard_multiagent\ClaimGuard\frontend"
npm run build
npm audit
```

Start services as in Phase 9A (AI on 8000, backend on 5000, frontend on 5173);
ensure the same local service key and isolated development DB. Health endpoint
should return version 0.9.0 and architecture_version phase-9b-v1. Reverify the
previous synthetic complaint with and without the optional warranty conflict.
The UI must show four completed stages, the same three comparison cards,
current citations, and safe abstention when evidence is missing. Change or
delete an attachment and verify that old results and traces disappear.
Confirm that independent conflicting documentation routes to manual review.

## Offline completion report

- AI Python tests: 52 passed (35 inherited + 17 new).
- Backend Node tests: 18 passed (15 inherited, one extended + 3 new).
- Frozen Phase 9A vs Phase 9B comparison: 12/12 matched across six controlled
  development scenarios and both mocked Ollama modes after excluding timing
  and new operational metadata. Included all four decisions, independent
  document review and request-only input.
- Source review confirmed unchanged ESG numerical logic, retrieval and
  grounding behavior. Test model predictions and comparative LLM generations
  were mocked; real file extraction and protected FastAPI/Express API requests
  were tested. Node tests ran against the available baseline dependency tree,
  not the user's locally upgraded Mongoose. No live FAISS/NLI/Ollama, live
  Atlas, or frontend build was available here. Local verification is required.
- Historical results remain untouched: synthetic held-out accuracy 78.26% and
  macro F1 85.28%; AVeriTeC development fusion 70%, independent holdout 48.70%
  and macro F1 44.33%. No new research metric is claimed and no hold-out used.

Once local checks pass, review `git status --short`, `git diff --check` and
`git diff` before staging. Confirm real secrets and generated files are not
tracked, commit to phase-9b-four-agents and push that branch. Do not merge to
main or Phase 9A until explicitly approved.
