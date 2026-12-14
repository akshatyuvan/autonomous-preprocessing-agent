# Autonomous Preprocessing & Verification Agent

A LangGraph pipeline that cleans and preprocesses a messy tabular dataset in six stages, with a
**validation gate after every transforming stage**. LLMs only *choose* strategies from fixed
registries; Python applies them. The cleaning gate is a **QLoRA fine-tuned Llama 3.2 3B**,
evaluated against prompting and hybrid retrieval on 100 held-out examples.

| | |
|---|---|
| Fine-tuned validator, served locally (Ollama) | **0.98** accuracy on 100 held-out examples |
| Same model, prompted, same setup | **0.59** (always-"accept" baseline: 0.58) |
| Paired test, fine-tuned vs prompted | 40 vs 1 disagreements won, McNemar p < 0.0001 |
| Tests | 154, all mocked (no model needed), also run inside Docker |

---

## Architecture

```mermaid
flowchart TD
    S([START]) --> P["Profiler<br/>5 deterministic detectors + LLM summary"]
    P --> O{"Orchestrator<br/>next requested stage"}
    O --> C["Cleaner<br/>CLEANING_REGISTRY"]
    O --> E["Encoder<br/>ENCODING_REGISTRY"]
    O --> SC["Scaler<br/>SCALING_REGISTRY"]
    O --> I["Imbalance handler (opt-in)<br/>IMBALANCE_REGISTRY"]
    O --> F["Feature selector<br/>FEATURE_SELECTION_REGISTRY"]
    C --> G{"Critic gate"}
    E --> G
    SC --> G
    I --> G
    F --> G
    G -- "accept" --> O
    G -- "reject, attempts left: redo the same stage" --> O
    G -- "3rd rejection of a stage" --> H([HALT: run stops])
    O -- "all stages done" --> A["Analyst (placeholder)"] --> X([END])
    P -- "dataset unreadable" --> H
```

(A redo goes straight back to the rejected stage; it is drawn via the orchestrator for readability.)

**Stage = registry + one generic runner.** Every stage filters its registry by preconditions
(`requires` / `handles`), shows the LLM only the options that fit, validates the key it returns,
and applies it through one shared dispatcher (`agents/dispatch.py`). If the LLM is down, returns an
unknown key, or picks a strategy that doesn't fit the data, a deterministic fallback takes the first
registry option that applies. Every decision records `chosen_by: llm | fallback`.

**Adding a technique = one registry entry.** The dispatcher, the stage code, the graph and the
prompts don't change: the prompt is built from the registry, and `CleaningDecision.action` is a plain
`str` validated against the registry at runtime (a `Literal` would have forced a schema edit too).

**The gate** (`agents/critic.py`) runs after every transforming stage:

1. **Hard checks** (Python): no before/after evidence, or more than 30% of rows removed in one step
   (duplicate removal exempt) → reject.
2. **Cleaning decisions** → LLM judgment on before/after column statistics, under a written policy
   (`agents/critic_policy.py`). The judge never sees the Cleaner's justification: it judges what the
   change *did*, not how it was argued.
3. **Other stages** → deterministic invariants (no rows lost, no new missing values). The LLM only
   judges the stage whose accuracy was measured.
4. One rejected decision rejects the stage; the stage is redone with the gate's reasons in its prompt.
   The cap is **3 attempts per stage**; the 3rd rejection halts the run before the next stage.
5. Unparseable LLM output → the decision passes **unverified** and is counted (never silently).

---

## Results

### Evaluation set

400 examples, built **without hand-labelling** (`evaluation/critic_dataset.py`, seed 42):
generate a clean synthetic table → inject one known corruption → run the **real detectors** → apply
one strategy (correct or deliberately wrong) through the **real dispatcher** → build the Critic's
input with the **same evidence builder** the live Critic uses → label it with the written policy.

- Split: 300 train / 100 test, stratified by scenario and label. Test: 58 accept / 42 reject.
- **25 of the 100 test examples are borderline** (|skew| within 0.7–1.3, or affected share within
  5–15%, around the policy thresholds) and are reported separately.
- The retrieval store and the fine-tuning data use the **train split only**; a test checks no overlap.

### Controlled comparison: all four conditions in one environment

Kaggle, Tesla T4, `meta-llama/Llama-3.2-3B-Instruct` @ `0cb88a4f`, 4-bit NF4, same prompt and
parser for all four rows (`notebooks/critic-qlora.ipynb`, results in `evaluation/results/kaggle_*.json`).

| Condition | Accuracy | Reject precision | Reject recall | Malformed | Lookup rules (1–2) | Threshold rules (3–8) |
|---|---|---|---|---|---|---|
| Prompted | 0.58 | 0.500 | 0.286 | 0.01 | 0.690 | 0.535 |
| Prompted + hybrid retrieval | 0.72 | 0.889 | 0.381 | 0.00 | 0.862 | 0.662 |
| **QLoRA fine-tuned** | **1.00** | **1.000** | **1.000** | 0.00 | 1.000 | 1.000 |
| Fine-tuned + hybrid retrieval | 0.86 | 0.889 | 0.762 | 0.00 | 0.966 | 0.817 |

Always-"accept" baseline: 0.58.

Paired McNemar tests on the same 100 rows (`evaluation/compare.py`, `evaluation/kaggle/comparisons.json`):

| Comparison | Rows only A got right / only B got right | p |
|---|---|---|
| Prompted → prompted + retrieval | 7 / 21 | 0.0125 |
| Prompted → fine-tuned | 0 / 42 | < 0.0001 |
| Fine-tuned → fine-tuned + retrieval | 14 / 0 | 0.0001 (retrieval **hurt**) |

### As served in the pipeline (local, Ollama)

| Critic | Accuracy | Reject precision | Reject recall | Malformed | Threshold rules |
|---|---|---|---|---|---|
| Prompted `llama3.2:3b` (tool calling) | 0.59 | 0.509 | 0.667 | 0.00 | 0.423 |
| Prompted + hybrid retrieval | 0.65 | 0.569 | 0.690 | 0.00 | 0.507 |
| **Fine-tuned `critic-ft` (in production)** | **0.98** | **0.976** | **0.976** | 0.00 | 0.972 |

- Prompted vs fine-tuned: 1 / 40, p < 0.0001. Prompted vs prompted + retrieval: 7 / 13, p = 0.26
  (not significant locally).
- Kaggle fine-tuned (1.00) vs local `critic-ft` (0.98): 2 / 0, p = 0.5, so no measurable loss from
  merging the adapter and re-quantizing to GGUF Q4_K_M.

### What the numbers say

1. **Prompting alone was unreliable**, measured twice in two different setups: 0.59 and 0.58,
   indistinguishable from always answering "accept". The prompted model got name-only rules right
   (`no_action` → reject) but failed rules that need a share computed and compared with a threshold.
2. **Fine-tuning fixed the task.** The fine-tuned model writes the computed share in its reason
   (e.g. *"rule 7: drop_rows_missing affected 9.4% <= 10%"* on a held-out example).
3. **Retrieval helps a prompted model but hurt the fine-tuned one.** The adapter was trained without
   retrieved context, so retrieved cases are out-of-distribution input: it sometimes copied a retrieved
   case's reason or verdict. To combine them, train with retrieved context. The live Critic therefore
   runs the fine-tuned model **without** retrieval, and the code enforces it.
4. **Malformed output was not the problem**: 1 in 700 judgments across all runs.

### Live pipeline runs (`data/raw/sample.csv`, 305 rows, 8 detected issues)

- **Prompted gate** (`docs/first_real_run.txt`): rejected the Cleaner 3 times with mostly wrong
  reasons (e.g. called a skew of −0.03 implausible) → **run halted**. False rejections compound:
  one rejected decision rejects the stage.
- **Fine-tuned gate** (`docs/finetuned_run.txt`): all four stages accepted on the first attempt.
  Re-applying the written policy to the 8 live cleaning decisions agrees **8/8**. The feature
  selector's LLM asked to drop 5 features; each drop strategy checks its own rule and refused, so
  the fallback kept them. This run shows the gate doesn't block good work; catching bad work is
  what the 100-row evaluation measures (reject recall 0.976).

### Fine-tuning setup

QLoRA on Kaggle T4: 4-bit NF4 base (double quantization, fp16 compute), LoRA r = 16, α = 32,
dropout 0.05 on `q,k,v,o,gate,up,down` projections → **24.3M trainable parameters (0.75%)**.
300 examples, 3 epochs, 57 steps, effective batch 16, lr 2e-4 cosine with warmup, loss only on the
answer tokens. Loss 1.33 → 0.004 in 22 minutes. Training log: `evaluation/kaggle/training_log.json`.

Serving: Ollama removed adapter loading, so the adapter was merged into the fp16 base
(`merge_and_unload`), checked (16/16 on test rows), converted to GGUF and quantized to Q4_K_M with
llama.cpp (`notebooks/critic-merge.ipynb`), then imported with `Modelfile`. The fine-tuned Critic is
prompted in the exact plain-JSON format it was trained on.

### Adaptive retrieval (corrective relevance gate + router)

Same 100 test rows, local Ollama, store frozen to the 300 train cases (`CASE_STORE=train`).
Source files: `evaluation/results/*_corrective_*.json`, `finetuned_hybrid_always.json`,
`knn_corrective.json`; McNemar tests in `evaluation/comparisons/adaptive_rag.json`.

**Corrective retrieval** keeps a fused candidate only if it has the same strategy and issue type and
its policy-relevant numbers (missing share, |skew|, affected share, fill-in-range) are within a
tolerance. It never reads a case's label or any policy threshold (tested with a flipped-label store).
Tolerances (share 0.15, skew 0.5) were chosen by leave-one-out on the 300 train cases only
(`evaluation/tuning/tolerance_loo.json`). The raw best grid point (0.5 / 2.0, score 855) sat at the
grid edge, so the smallest tolerance within 1% of the best score was taken (score 851); both are
recorded. **Routers:** `always` searches every row; `rule` searches only when the deciding number is
near its threshold; `llm` lets `llama3.2:3b` choose SEARCH/DECIDE and write the query.

| Run | Acc. | Reject P / R | Search rate | Acc. searched / direct | LLM calls/row | Malformed | Wall time |
|---|---|---|---|---|---|---|---|
| kNN control (no LLM: label of nearest relevant case) | **0.99** | 1.000 / 0.976 | 1.00 | 0.99 / – | 0 | 0 | 22 s |
| Prompted + corrective, always | 0.64 | 0.547 / 0.833 | 1.00 | 0.64 / – | 1.0 | 0 | 990 s |
| Prompted + corrective, rule | 0.60 | 0.517 / 0.738 | 0.26 | 0.577 / 0.608 | 1.0 | 0 | 671 s |
| Prompted + corrective, llm | 0.61 | 0.525 / 0.762 | 0.29 | 0.517 / 0.648 | 2.0 | 0 | 1193 s |
| Fine-tuned + hybrid (old retrieval), always | 0.82 | 0.816 / 0.738 | 1.00 | 0.82 / – | 1.0 | 0 | 1121 s |
| Fine-tuned + corrective, always | 0.97 | 0.976 / 0.952 | 1.00 | 0.97 / – | 1.0 | 0 | 794 s |
| Fine-tuned + corrective, rule | 0.97 | 0.953 / 0.976 | 0.26 | 0.962 / 0.973 | 1.0 | 0 | 426 s |
| Fine-tuned + corrective, llm | **1.00** | 1.000 / 1.000 | 0.29 | 1.00 / 1.00 | 2.0 | 0 | 1032 s |

llm-router rows are after the route-timeout fix (below). Before it, the same runs scored 0.57 and
0.95 with 8 malformed rows each (`evaluation/archive/*_prefix.json`).

McNemar (rows only A right / only B right, p):

| Comparison | A / B | p |
|---|---|---|
| Fine-tuned + hybrid vs fine-tuned + corrective, always | 0 / 15 | 0.0001 |
| Fine-tuned + hybrid vs fine-tuned + corrective, rule | 1 / 16 | 0.0003 |
| Fine-tuned + hybrid vs fine-tuned + corrective, llm | 0 / 18 | < 0.0001 |
| Fine-tuned (no retrieval, 0.98) vs + corrective always / rule / llm | 3/2, 1/0, 0/2 | 1.0, 1.0, 0.5 |
| Fine-tuned (no retrieval) vs fine-tuned + hybrid | 17 / 1 | 0.0001 |
| Prompted (0.59) vs + corrective always / rule / llm | 9/14, 6/7, 4/6 | 0.40, 1.0, 0.75 |
| Prompted + hybrid (0.65) vs + corrective always / rule / llm | 8/7, 13/8, 11/7 | 1.0, 0.38, 0.48 |
| Rule vs llm router: prompted / fine-tuned | 6/7, 0/3 | 1.0, 0.25 |
| kNN control vs fine-tuned (no retrieval) | 2 / 1 | 1.0 |
| kNN control vs fine-tuned + corrective, llm (best LLM run) | 0 / 1 | 1.0 |
| kNN control vs prompted + corrective, always | 36 / 1 | < 0.0001 |

What this shows:

1. **The relevance gate fixed the damage retrieval did to the fine-tuned model.** Plain hybrid
   retrieval dropped it to 0.82 locally (17 / 1 vs no retrieval, p = 0.0001, matching the Kaggle
   finding). With corrective retrieval it is 0.97 (15 / 0 vs hybrid, p = 0.0001), statistically
   indistinguishable from no retrieval (0.98, p = 1.0). The llm-router run reached 1.00, but against
   no retrieval that is 2 rows (0 / 2, p = 0.5): **no significant improvement** over no retrieval.
2. **Retrieval still does not make the prompted 3B model reliable.** 0.64 / 0.60 / 0.61 vs 0.59
   without retrieval and 0.65 with hybrid; no difference is significant. On rows where it was shown
   cases, the prompted llm-router run was right only half the time (0.50).
3. **The gain is from retrieval, not the model.** The no-LLM kNN control (copy the nearest relevant
   case's label) scores 0.99. It was right on every one of the 99 rows that got a case; its one error (`ex_0102`) is the row where no case survived
   and it defaulted to accept. The prompted model shown the same cases gets 0.64 (36 / 1, p < 0.0001).
   On this synthetic, policy-generated data the case store already encodes the answer; the 3B
   prompted model does not use it.
4. **Routing saves time, not accuracy.** The rule router searched 26% of rows and cut wall time
   (fine-tuned 794 s → 426 s; prompted 990 s → 671 s) at no significant accuracy cost.
   The llm router searched 29% at 2.0 LLM calls/row and took longer than `always` (fine-tuned
   1032 s vs 794 s; prompted 1193 s vs 990 s); its difference from the rule router is not
   significant (prompted 6 / 7, p = 1.0; fine-tuned 0 / 3, p = 0.25).
5. **The llm router had a robustness bug, now fixed.** In the first runs, 8 route calls (the same 8
   ids in both runs) made `llama3.2:3b` repeat itself until the client timeout, so those rows got no
   verdict. Fix: a failed route call falls back to the rule router (counted as `route_failed`), and
   the route output is capped at 128 tokens. After the fix: 0 malformed, 0 failed routes in both
   runs. Because the store is searched over the full fused ranking, the router's own query text only
   changes tie order, so the llm router's "query writing" adds nothing measurable here.

Default stays `CRITIC_ROUTER=always`, `CRITIC_RETRIEVAL_MODE` unset: the live fine-tuned Critic still
runs without retrieval unless `CRITIC_RETRIEVAL_MODE=corrective` is set explicitly.

**Growing case store.** After each live run, LLM-judged decisions go to
`data/case_store/pending.jsonl`; `python -m vector_store.case_store review` promotes a case only if a
human approves it, and always stores the policy label, never the Critic's verdict. Duplicates and
any evidence matching a test row are refused. Live runs use train + verified (`CASE_STORE=live`,
persistent Chroma); evaluation always uses the frozen 300 train cases.

---

## Status

| Component | Status |
|---|---|
| Profiler: 5 deterministic detectors (duplicates, missing incl. placeholders, numbers/dates as text, IQR ∪ modified Z outliers, category variants) + LLM summary | Built, tested |
| Cleaner: 14 strategies, LLM choice + deterministic fallback, parquet snapshots | Built, tested |
| Encoder, scaler, feature selector, imbalance handler (one generic stage runner) | Built, tested |
| Critic gate: hard checks, per-stage redo cap, halt, unverified counting | Built, tested |
| Labelled dataset (400 examples, borderline cases) | Built |
| Prompted / retrieval / fine-tuned Critic evaluation | **Measured** (tables above) |
| Hybrid retrieval: ChromaDB dense + hand-written BM25 + hand-written Reciprocal Rank Fusion (k = 60) | Built, measured |
| QLoRA fine-tune, merged and served via Ollama as the live gate | Built, measured |
| FastAPI (`POST /pipeline/run`, path-traversal guard) | Built, tested (thin, synchronous) |
| MLflow logging of every evaluation run (idempotent) | Built |
| Docker image (pinned lock file, non-root user) running the full test suite | Built |
| Analyst agent | **Planned** (placeholder) |
| Per-decision Docker sandbox, downstream model-score check | **Planned** |
| Adaptive RAG: corrective relevance gate, always/rule/llm router, human-verified growing case store | Built, measured (branch `adaptive-rag`) |
| Async job queue for the API, self-correction loop, live visual grid, deployment | **Planned** |

---

## Limitations (read before quoting numbers)

- **Synthetic, policy-labelled data.** Train and test come from the same generator and the same
  deterministic policy. 1.00 / 0.98 means the model learned *this task*; it is not evidence of
  accuracy on arbitrary real-world data. The live run on `sample.csv` (8/8) is one small check.
- **The policy is code**, so it could be applied without an LLM. The experiment measures whether a
  3B model can reliably apply a stated policy to structured evidence, the prerequisite for trusting it
  where rules don't cover a case. Part of the policy *is* enforced in code (the hard checks).
- **100 test rows** limit statistical power (local prompted vs retrieval was not significant).
- **The kNN control scores 0.99** on the same rows, so on this synthetic data a retrieved case's
  label nearly is the answer; adaptive-retrieval gains may not transfer to real data where they differ.
- **llm-router fix was made after seeing test results** (a crash fix, not a tuning change); both
  pre-fix result files are kept in `evaluation/archive/`.
- **No subtle corruptions:** the detectors flagged every injected corruption (0 discards).
- **Detector gaps:** impossible-but-in-range values (age −3) are not flagged; outlier *capping* uses
  IQR fences while detection uses IQR ∪ modified Z-score.
- **Target encoding** is fitted on the full data (leaks the target if you then train and evaluate on
  the same rows).
- **Serving differences:** the live model is merged into fp16 and re-quantized to Q4_K_M, and Ollama's
  chat template omits the training template's `Today Date` line. Measured effect: 1.00 → 0.98, p = 0.5.
- The API is synchronous: one request runs the whole pipeline (minutes with a local 3B model).

---

## Run it

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                      # 227 tests, no model needed
python scripts/make_sample_data.py       # data/raw/sample.csv
python main.py                           # needs Ollama running (see .env.example)
```

Key settings (`.env`, see `.env.example`): `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=llama3.2:3b`,
`CRITIC_MODEL=critic-ft` (empty = prompted Critic), `CRITIC_RETRIEVAL=true|false` (prompted Critic only).

```bash
python -m evaluation.critic_dataset                           # rebuild the 400-example dataset
python -m evaluation.run_critic_eval                          # evaluate the configured Critic
python -m evaluation.compare prompted_ollama finetuned_ollama  # paired McNemar test
CRITIC_MODEL=critic-ft python -m evaluation.run_critic_eval --retrieval-mode corrective --router rule  # adaptive RAG
python -m evaluation.run_critic_eval --knn                    # no-LLM kNN control
python -m evaluation.compare --suite adaptive                 # all adaptive-RAG McNemar tests
python -m vector_store.tune_tolerance                         # leave-one-out tolerance search (train only)
python -m vector_store.case_store review                      # approve/reject pending live cases
python -m evaluation.log_to_mlflow                            # log results; mlflow ui --backend-store-uri sqlite:///mlflow.db
uvicorn api.main:app                                          # API docs at http://127.0.0.1:8000/docs
docker build -t preprocessing-agent .
docker run --rm preprocessing-agent python -m pytest -q
```

`critic-ft` is built from the LoRA adapter produced by `notebooks/critic-qlora.ipynb`, merged and
converted by `notebooks/critic-merge.ipynb`, then `ollama create critic-ft -f Modelfile`. Model
weights are not committed.

Built with Llama. Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright © Meta
Platforms, Inc. All Rights Reserved.
