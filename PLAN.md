# PLAN: Label-efficient error control for local document QA

This is the build spec for Claude Code. Read it fully before writing code.

## 1. Problem statement

Teams using local LLMs to answer questions over private documents need to know which answers to trust. A confidence threshold tuned on one document type can fail silently on another, and labelling examples for every new type is expensive.

**How many labelled examples does a new document domain need to keep the error rate on accepted answers below 5%, with 95% confidence? How far can labels from other domains reduce that number without breaking the limit or sacrificing coverage?**

| Term | Meaning here |
|---|---|
| Domain | One dataset / document collection |
| Error | The answer does not match the gold answer under that dataset's grader |
| Coverage | Accepted questions / all questions |
| Selective risk | Errors among accepted / accepted |
| Violation | A threshold whose true selective risk is above the target |
| Certified | The method found a threshold it is willing to use; otherwise it refuses everything |

Constants: `ALPHA = 0.05` (risk target), `DELTA = 0.05` (allowed failure probability). Also report `ALPHA = 0.10` as a secondary result.

**Hypotheses**
- H1: a single global threshold violates the limit on some unseen domains.
- H2: transfer-then-test needs fewer labels than per-domain calibration at equal validity.
- H3: hierarchical shrinkage gives coverage below 59 labels when domains are similar, and violates the limit when they are not.

A negative answer to any of these is a valid result. Do not tune until a hypothesis passes.

## 2. Working rules for Claude Code

1. Work one milestone at a time. At the end of each, run the tests, show the acceptance checks, and stop for review.
2. Never invent results. Every number in the README or plots must come from a saved run file.
3. Never use a held-out domain's labels to choose features, thresholds, prompts, priors or hyperparameters. The only exception is the label budget a method is explicitly given.
4. Confirm library and llama.cpp API parameters against current docs or a live call. Do not rely on memory.
5. Save raw model output. Never overwrite a completed run; write a new run ID.
6. Log seed, git commit, model file SHA-256, llama.cpp version, backend and prompt version with every run.
7. Keep functions small and typed. Test statistics code before using it on real data.
8. Ask before adding a dependency not listed here, or changing anything in sections 1, 5 or 6.
9. Do not commit model files, datasets or secrets.

## 3. Hardware and stack

- **Laptop:** Dell Latitude, Intel i7, Iris Xe, Windows. RAM not yet confirmed. Used for development, analysis and the demo.
- **Kaggle GPU notebook:** all bulk generation. About 30 GPU hours a week and 12-hour sessions, so generation must be resumable.
- **Model:** Qwen3.5 4B, Q4_K_M GGUF, thinking off. Use the same file on both machines.
- **Inference:** `llama-server` from llama.cpp. CPU or Vulkan on the laptop, CUDA on Kaggle.
- **Python 3.11+:** numpy, scipy, pandas, pyarrow, scikit-learn, PyMC, ArviZ, matplotlib, pydantic, httpx, datasets, pytest, ruff.
- **Later milestones only:** FastAPI, Postgres + pgvector, LangGraph, MLflow, Streamlit, Docker, GitHub Actions.

Generate all experiment data on Kaggle. Laptop generation is only for smoke tests and the demo.

## 4. Data

**Do not use RAGBench as the main dataset.** Its `response` field is LLM-generated and its card lists no gold-answer field, so new answers from our model could not be graded against it. Use original datasets that have gold answers.

Candidates. Before using each one, verify its licence, access, gold field and size, and record this in `docs/datasets.md`:

| Dataset | Documents | Answer type |
|---|---|---|
| FinQA | Financial reports | Number |
| TAT-QA | Financial tables and text | Number or span |
| PubMedQA (human-labelled set) | Biomedical abstracts | Yes / no / maybe |
| CovidQA | COVID papers | Span |
| CUAD | Contracts | Span, or no answer |
| ContractNLI | NDAs | Three classes |
| PolicyQA | Privacy policies | Span |
| Qasper | NLP papers | Mixed; keep gradable types |
| HotpotQA | Wikipedia, multi-hop | Short span |
| SQuAD 2.0 | Wikipedia | Span, or no answer |
| DROP | Wikipedia, numeric reasoning | Number or span |
| BoolQ | Wikipedia | Yes / no |

Rules:
- Target at least 8 usable domains, ideally 12, with 1,000 questions each. Sample with a fixed seed.
- FinQA and TAT-QA are both finance, and several sets use Wikipedia. Also run a leave-one-**family**-out test, holding out all related sets together.
- Answer type is confounded with document type. Report results by answer type and say so in the limitations.

**Common schema:** `domain, family, question_id, question, documents[], gold_answers[], answer_type, answerable`

**Context:** chunk each question's own supplied document(s) and retrieve the top k chunks within them. Many questions make no sense without knowing the document, so corpus-wide retrieval belongs only in the demo. Record whether the gold evidence was retrieved, where the dataset allows it.

### Grading

- Number: parse units, percentages, signs and scale; use a documented tolerance.
- Class or yes/no: exact match after normalisation.
- Span: normalised exact match or a documented token-F1 cutoff. Report sensitivity to the cutoff.
- Unanswerable: correct only if the model says there is no answer. Such an output counts as an answer and may be accepted.
- Unparseable output: error.

The owner hand-checks at least 100 grades, stratified by domain. Export a CSV for this. Report grader agreement and fix graders before the main run. Freeze them afterwards.

## 5. Confidence score

For each question save:
1. One greedy answer with token log probabilities.
2. Five sampled answers at temperature 0.7 with recorded seeds.
3. A self-check: ask whether the answer is supported by the context, and store the probability of "yes".

Features: mean token log probability, minimum token log probability, share of samples agreeing with the greedy answer, self-check probability.

Combine them into **one score in [0, 1]** with regularised logistic regression that predicts correctness. Refit for each held-out domain using **source domains only**. Weight source domains equally. Cross-fit the source scores: when a method uses source scores, each source domain is scored by a model trained on the other source domains only. Also run each single feature as a baseline.

## 6. The four threshold methods

All share one interface:

```python
class ThresholdMethod(Protocol):
    def select(
        self,
        source: SourceData,          # labelled data from other domains
        target_scores: np.ndarray,   # unlabelled scores from the new domain
        label_oracle: LabelOracle,   # returns labels and counts every request
        budget: int,
        alpha: float,
        delta: float,
        rng: np.random.Generator,
    ) -> Decision:                   # threshold or None, labels_used, diagnostics
        ...
```

`LabelOracle` must raise an error if a method exceeds its budget. It draws questions independently **with replacement**, optionally restricted to scores above a threshold. Every draw counts towards the budget, including repeats.

### M1. Global
Pool the source domains with equal weight. Choose the lowest threshold with empirical risk at or below `alpha`. Uses no target labels.

### M2. Per-domain
Target labels only. Draw labels at random from all target questions. Test a small grid of thresholds fixed in advance at target score quantiles giving 100%, 80%, 60%, 40% and 20% coverage. For each, compute the exact binomial p-value for "risk is at least alpha". Apply a Holm correction across the grid. Choose the certified threshold with most coverage, else return None.

### M3. Transfer then test
1. Use source domains only to pick **one** candidate threshold, aiming for a stricter source risk of 2%.
2. Spend the whole target budget on questions scoring above it.
3. Accept if the exact one-sided binomial test rejects "risk is at least alpha" at level `delta`; otherwise return None.

There is only one test, so no multiplicity correction is needed. Never try a second threshold on the same labels.

Chance that M3 certifies, by true risk at the candidate threshold:

| Labels | Errors allowed | Risk 1% | Risk 2% | Risk 3% |
|---|---|---|---|---|
| 58 or fewer | Cannot certify | 0% | 0% | 0% |
| 59 | 0 | 55% | 30% | 17% |
| 100 | 1 | 74% | 40% | 19% |
| 200 | 4 | 95% | 63% | 28% |
| 400 | 12 | >99% | 94% | 58% |

Use these as unit-test values.

### Baseline. Fixed threshold then test (`fixed_test`)
Uses no source data. Take the threshold at the target score quantile giving 50% coverage, fixed in advance. Spend the whole budget on questions scoring above it and apply the same single exact test as M3. M2 against this baseline shows the benefit of sampling only above the threshold; this baseline against M3 shows the benefit of the source domains.

### M4. Hierarchical shrinkage
Model: `logit P(error) = a_d + b_d * standardised_score`, with `(a_d, b_d)` drawn from a shared bivariate normal across domains.

1. For each held-out domain, fit the source domains **once** in PyMC. Check R-hat, effective sample size and divergences.
2. Draw `(a, b)` for a new domain from the posterior predictive distribution. Approximate this with a smooth density on a 2-D grid.
3. For each label draw, update the grid with the target labels. Do not rerun MCMC.
4. For each threshold, compute the posterior distribution of mean error probability over accepted target scores.
5. Choose the lowest threshold where `P(risk <= alpha) >= 1 - delta`, else None.

Draw target labels at random from all target questions. Standardise scores using source statistics only.

**M4 has no distribution-free guarantee.** It depends on the domains being exchangeable and the logistic form fitting. Say this wherever its results appear. Validate the grid update against full MCMC on at least five cases.

## 7. Experiment

For each held-out domain, refit the score and the source models on the rest, then for each budget in `0, 10, 25, 50, 60, 100, 200, 400` run 1,000 random label draws per method.

**How true risk is measured:** treat all graded questions in the held-out domain as the target population. Because calibration questions are drawn independently from it, the risk of any threshold can be computed exactly on that population. This avoids mistaking test-set noise for a violation. As a robustness check, repeat with a disjoint calibration/test split and report its uncertainty.

**Report per method, domain and budget:**
- violation rate, with a confidence interval (refusing everything is not a violation). M1 uses no target labels, so report yes or no per domain and put its interval on the share of domains violated
- mean coverage, counting refusals as zero
- certification rate
- mean true risk when certified
- smallest budget reaching 50% and 80% of oracle coverage; the oracle uses the best threshold with true risk at or below alpha

Show every domain separately, plus the average and the worst domain. An average alone can hide a failing domain.

**Main figures**
1. Label budget against coverage, one line per method.
2. Label budget against violation rate, with the 5% limit marked.
3. Violation rate by domain and method, as a heatmap.
4. Risk-coverage curve per domain.
5. M4 violation rate against how unusual the held-out domain is compared with the sources.

**Ablations:** each single score feature; leave-one-family-out; 3, 5 and all source domains; alpha of 10%.

## 8. Repository

```
.
|-- CLAUDE.md            # section 2, commands, current milestone
|-- PLAN.md
|-- README.md
|-- pyproject.toml
|-- configs/             # model, datasets, experiment settings
|-- docs/                # datasets.md, decisions.md, limitations.md
|-- notebooks/           # thin Kaggle runner only
|-- src/labelbudget/
|   |-- data/            # loaders and common schema
|   |-- retrieval/
|   |-- generate/        # llama-server client, resumable runner
|   |-- grade/
|   |-- score/
|   |-- methods/         # m1_global, m2_domain, m3_transfer, m4_hier
|   |-- evaluate/
|   `-- app/             # API and demo
|-- tests/
`-- results/             # small summary files and figures only
```

Expose one CLI: `prepare`, `generate`, `grade`, `score`, `experiment`, `report`. Each takes a config file and a `--limit` option.

Store generations as Parquet shards, keyed by a hash of question, model, prompt version and settings. On restart, skip completed keys.

## 9. Milestones

### M0. Setup (days 1-2)
Repository, config, linting, tests, CI, `CLAUDE.md`. Connect to `llama-server`.
**Accept when:** CI passes, and one call returns an answer with token log probabilities and no thinking text.

### M1. Statistics on simulated data (week 1)
Build M1-M3, the label oracle and the evaluator. Simulate domains with known risk.
**Accept when:** M3 matches the table in section 6; M2 and M3 have violation rates consistent with 5% or less in simulation, including cases where true risk is just above 5%; the budget cannot be exceeded.

### M2. Two-domain pilot (weeks 2-3)
FinQA and PubMedQA, 200 questions each: loaders, retrieval, generation, grading, score, risk-coverage curves.
**Accept when:** a run resumes after being killed; the owner has checked 100 grades; seconds per question is measured and the full run is estimated.

**GO / NO-GO:** is there a threshold with 5% error or less at 20% coverage or more? With 200 questions this is only a rough check. If not, try in order: fix grading or retrieval bugs, improve the prompt on development data, use the 9B model, move the main target to 10%. Record the choice in `docs/decisions.md`.

### M3. Full data (week 4)
Add the remaining domains and run them on Kaggle.
**Accept when:** at least 8 domains are complete, graded and documented; failure and unparseable rates are reported.

### M4. Hierarchical method (week 5)
**Accept when:** it recovers known parameters in simulation; the grid matches MCMC; a deliberately unusual simulated domain shows how it fails.

### M5. Main experiment (week 6)
**Accept when:** one command rebuilds every figure from saved data, and a leakage test proves that changing unused target labels changes no threshold.

### M6. Demo (week 7)
Upload documents, ask a question, and see **answer**, **refuse** or **send to a person**, with sources. Use LangGraph for this flow, FastAPI for the API, pgvector for search and Streamlit for the page. Include a labelling screen that shows labels used and whether the domain is certified. An uncertified domain must be shown as uncertified.
**Accept when:** it runs on the laptop with no network access after setup, and 50 questions rerun on the laptop are compared with Kaggle for score and decision differences.

### M7. Publish (week 8)
Docker Compose, README, two-page write-up, two-minute demo video, limitations. Add a CI check that fails if M3's simulated violation rate exceeds tolerance.
**Accept when:** someone else can run it from the README.

**If time runs short, cut in this order:** Streamlit polish, MLflow, LangGraph, extra ablations, domains beyond 8. Never cut M1's tests, the grade check or the per-domain results.

## 10. Limitations to state

- The guarantee covers questions like those sampled. It does not cover a domain that changes later.
- Error means a mismatch with the gold answer. It does not directly measure whether an answer is supported by the source.
- Public benchmarks may appear in the model's training data and are not the same as private company documents.
- Results are for one small model and one compression level.
- With 8-12 domains, the estimate of how much domains vary is itself uncertain.
- Conformal abstention for RAG already exists. The contribution is measuring label cost and transfer failure across domains. Do a proper literature search before claiming novelty.

## 11. First task

Do **M0 only**. First list any questions or conflicts you see in this plan. Then create the repository and `CLAUDE.md`, get the tests running, and stop for review.
