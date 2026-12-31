# Phase 10A — Research evaluation framework

## Scope and preservation

This phase adds an offline, in-process Python harness. It uses the installed Phase 9C
pipeline unchanged. No API endpoints, agent logic, model thresholds, frontend, database
settings, dependencies, legacy evaluation scripts, datasets or historical outputs are
modified. There are still exactly four specialized agents. No merchant integration.
There are no new model accuracy results in this update. The tests use development-only
fixtures and mocked model outputs; the actual Nova and historical holdout cases were
not used for model inference.

Reported historical results remain separate: synthetic consumer held-out accuracy
78.26%, macro F1 85.28%; AVeriTeC development fusion accuracy 70%; the independent
460-case AVeriTeC holdout fusion accuracy 48.70%, macro F1 44.33%. These are historical
reported figures, not measurements of Phase 10A. Do not combine the datasets or claim
that the new architecture reproduces or improves these results without a new evaluation.

## Run on Windows CMD

The source lives in the inner ClaimGuard directory. Stop neither the backend nor
frontend unless you want to free CPU/RAM. They are not needed for the offline evaluation.
No change to the existing .env files or MongoDB URI is required. Use the existing Python
virtual environment and installed model dependencies.

```cmd
cd /d "C:\Users\varsh\OneDrive\Desktop\ClaimGuard_multiagent\ClaimGuard\ai-service"
.venv\Scripts\activate
python -m unittest discover -s tests -v
```

Expected total for the delivered source: 98 Python tests (71 inherited + 27 new).
The added tests do not require running Ollama or downloading weights. Run the existing
backend tests separately if desired (`cd ..\backend`, `npm test`: 25 tests).
No new Node or Python dependencies were added.

### Step 1: development-only frozen plan

The two default CSV inputs are in
`ClaimGuard/datasets/claimguard/ClaimGuard_cases_450.csv` and
`ClaimGuard/datasets/claimguard/ClaimGuard_evidence_1350.csv`.
The archive of the earlier project was structurally validated: 450 case rows and
1162 evidence rows despite the evidence filename. Your current CSVs may differ.
Use explicit --cases and --evidence paths if your files are elsewhere.
The default command selects four **train** cases, never test/holdout. It does not
perform model inference, and it does not use the gold labels to balance the sample.

```cmd
python -m evaluation.phase10.experiment_runner plan --split train --limit 4 --gateway-only
```

This prints a second, complete Windows command containing the exact absolute path
to the generated plan.json. Copy that printed command. Do not type a guessed
timestamp or run ID. It runs eight method attempts: four cases, two workflows.
There is no Ollama call in this smoke run. First execution of FAISS/NLI may load
model weights just as the application does. Let it finish.

### Step 2: four-method development smoke (after Step 1 succeeds)

Make sure Ollama is running and the configured model appears under `ollama list`.
The two baseline calls per case use the same structured prompt and Ollama model.
The plan makes a local metadata request to record the configured model digest;
no complaint data or generation is sent at planning time.

```cmd
ollama list
python -m evaluation.phase10.experiment_runner plan --split train --limit 4
```

Again copy the exact run command printed by the planner. Expect 16 attempts:
four methods on each of four train cases. Model loading and local hardware can
make this slow. Unavailable Ollama or malformed JSON is explicitly a failed/invalid
verdict, not a made-up decision. The full methods run run_llm=False, because their
verdicts come from the ESG and their optional Ollama action cannot change the verdict.

Send the new summary.md and test outcome for review; do not paste private document
excerpts or secrets. Local plans and reports are intentionally Git-ignored. Do not
commit raw document text, local paths, or raw model responses to the public repository.

## Method contract

| Method | Information | Decision |
|---|---|---|
| ordinary_llm | Complaint only; no docs | Local Ollama JSON verdict |
| basic_rag | Complaint + up to six deduplicated initial FAISS chunks | Same local Ollama JSON verdict |
| sequential | Same supplied document corpus; sentence retrieval, reliability, NLI, ESG | Original fixed four stages |
| adaptive | Same corpus and settings; bounded existing feedback retry | Existing four-agent adaptive ESG |

The LLM baselines use an **evaluation-only** explicit JSON prompt, not the prose
labels in the UI. They cannot receive gateway results, relevance annotations,
ground truth or expected resolution. Basic RAG uses opaque snippet IDs, with
no annotation metadata. Both full methods share the same original top-k and
effective ESG thresholds; only workflow mode changes. Existing adaptive retries may
increase the number of candidates considered. This is a comparison of methods with
different information and computation, not a matched-token computational ablation.
No claim about end-to-end full-Ollama recommendation quality follows from this benchmark.

## CSV schema

Cases required: case_id, complaint_text, ground_truth_sufficiency_label, split,
evidence_count. Evidence required: case_id, evidence_id, file_name, evidence_type,
evidence_text, split. Additional legacy fields are ignored for model inference.
Allowed labels: SUFFICIENT, PARTIAL, INSUFFICIENT, CONTRADICTORY; legacy CONFLICTED
is mapped to CONTRADICTORY. Zero-document cases are valid. Duplicate IDs,
cross-split identical normalized complaints, orphan documents, split mismatches,
bad counts and empty evidence are rejected. Existing coarse document categories
are mapped just as the original evaluator did; explicitly typed documents are supported.

Optional case column `gold_relevant_evidence_ids` contains a JSON list of
evidence IDs independently annotated relevant to the complaint. Blank means unknown
and [] means annotated with no relevant documents. Do not use all provided evidence
as gold without annotation. No claim-level annotated retrieval or semantic citation
scoring is implemented in this phase. The archive does not provide this explicit annotation.

## Split discipline

- Development: train, validation, development or dev. Seeded case selection without
  using outcome labels. Use --limit 0 for the entire chosen development split.
- Retrospective: existing test/holdout data can only be run in full with
  --purpose retrospective --split test --limit 0 --acknowledge. Do not run this
  yet; preregister the protocol before later retrospective comparison. Do not tune
  on previously evaluated test data or claim it is a new independent validation.
- Independent: requires a new full test/holdout corpus and an explicit acknowledgement,
  plus one or more --exclude-cases paths to prior case CSVs (case_id and complaint_text).
  The default historical consumer cases CSV is automatically excluded if present.
  The framework rejects matching IDs and exactly normalized complaints across these
  inputs. It cannot detect all paraphrase/near duplicates, shared source templates,
  or guarantee that someone has not seen holdout labels. A genuinely unseen dataset,
  source/group disjointness, independent gold adjudication and a preregistered protocol
  remain Phase 10B work. No independent run is performed or recommended in 10A.

A test/holdout plan must include all four methods and all cases. Do not alter
thresholds after inspecting a test result. The plan locks raw dataset SHA-256 hashes,
code hash, exact case order, methods, top-k, seed, runtime package versions, effective
model names, chunk settings, thresholds and Ollama model digest (if needed).
Successful plan creation only reads data/metadata. The run rejects drift. Plans
belong to their own isolated folders, cannot be reused after starting, and do not
overwrite outputs. A local checksum is an accidental-change guard, not a signed
preregistration, and a new plan is technically possible. Store an approved manifest
privately with the research record. The seed controls case selection, not model
decoding. Embedding/NLI weights are not hashed or pinned to immutable revisions;
record their exact snapshots before a final publishable run.

## Outputs

Each fresh plan creates a unique folder under
`ai-service/evaluation/phase10/runs/`:
- plan.json: input hashes, frozen configuration, selected case IDs, class distribution.
- run_started.json: plan hash, start time, actual Git commit.
- predictions.jsonl: one flushed record per attempted method/case; raw LLM JSON and
  grounded evidence details can contain private data (never publish without review).
- predictions.csv: tabular results, structured citations, timing, routing and gateway data.
- metrics.json: failure-inclusive and valid-only accuracy, class-wise precision/recall/F1,
  macro F1, confusion matrix with error/invalid/not-run columns, false contradiction
  and unsafe acceptance, citation source validity, exact quote substring check, document
  retrieval when independently annotated, adaptive routing and paired differences.
- summary.md: readable mid-level report, run completion status and interpretation limits.

On Ctrl+C the harness reports interrupted and counts unattempted planned rows.
An abrupt process kill may leave only the flushed JSONL and start marker. Do not
resume or overwrite. An interrupted run is not final evidence of performance.

## Interpreting metrics

All-selected accuracy uses correct / selected. Failed, invalid and unattempted rows
are incorrect and included as false negatives. Valid-only metrics also show coverage.
The primary macro F1 averages gold-present classes; all-four-class macro is recorded
separately. A PARTIAL prediction is a strict mismatch if no PARTIAL gold exists.
False contradiction = predicted CONTRADICTORY among non-CONTRADICTORY gold;
unsafe sufficient = SUFFICIENT among non-SUFFICIENT gold. Both report denominators,
including valid-only denominators; failures may reduce the all-selected rates.
Paired differences use identical cases and distinguish joint-valid from all-selected.
No significance or confidence interval is claimed in 10A.

Citation ID/source validity and normalized exact-quote accuracy are **not** semantic
citation accuracy or hallucination rate. Those require independently adjudicated
annotations and currently return null. Document retrieval macro recall uses only
valid cases with nonempty annotated relevant ID sets; precision uses valid annotated
cases with nonempty retrieved ID sets. They are document-level, not claim-level Recall@K.
Missing annotation yields null, not zero. Baseline source references are provided by
the model and checked against actually supplied snippets; they are not automatically
considered entailment. No quote is requested from the LLM baseline.
Latency is in-process wall-clock method duration including per-method input preparation
and generation as applicable; not frontend/backend latency. Cold starts, model caches
and baseline text generation differ; method order rotates across seeded case order.
Adaptive retry counts and support gaps are recorded separately from accuracy. A retry
that cannot locate a missing document is not an improvement.

## Later phases

10B: independent consumer validation and annotation protocols.
10C: preregistered four-method comparison with frozen weights and execution settings.
10D: controlled component ablations (no ESG changes here).
10E: error analysis, statistical uncertainty and fair latency experiments.
10F: reviewed research tables/graphs and paper documentation.

No result from a holdout is used for tuning here.
