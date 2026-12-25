# CLAUDE.md

Full spec: `PLAN.md`. **Current milestone: M2 (two-domain pilot).** Do not start the next one without the owner's approval.

"M1"-"M4" name both methods and milestones in the plan. Write "milestone M1" or the method name (`m1_global`, `m2_domain`, `m3_transfer`, `m4_hier`; baseline `fixed_test`).

## Commands

```
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m ruff format --check .
.venv\Scripts\python -m pytest
.venv\Scripts\python -m labelbudget.generate.smoke configs/model.toml --backend cpu
.venv\Scripts\python -m labelbudget.evaluate.simulate configs/simulation.toml
.venv\Scripts\labelbudget prepare configs/pilot.toml
.venv\Scripts\labelbudget generate configs/pilot.toml --backend cpu --limit 4 [--run RUN]
.venv\Scripts\labelbudget grade configs/pilot.toml --run RUN
.venv\Scripts\labelbudget score configs/pilot.toml --run RUN
.venv\Scripts\labelbudget report configs/pilot.toml --run RUN [--hand-check CSV]
```

Bulk generation runs on Kaggle with `notebooks/kaggle_pilot.ipynb`; laptop generation is only for smoke tests.

The smoke check needs a running `llama-server`; see `README.md`.

## Working rules (PLAN.md section 2)

1. Work one milestone at a time. At the end of each, run the tests, show the acceptance checks, and stop for review.
2. Never invent results. Every number in the README or plots must come from a saved run file.
3. Never use a held-out domain's labels to choose features, thresholds, prompts, priors or hyperparameters. The only exception is the label budget a method is explicitly given.
4. Confirm library and llama.cpp API parameters against current docs or a live call. Do not rely on memory.
5. Save raw model output. Never overwrite a completed run; write a new run ID.
6. Log seed, git commit, model file SHA-256, llama.cpp version, backend and prompt version with every run.
7. Keep functions small and typed. Test statistics code before using it on real data.
8. Ask before adding a dependency not listed here, or changing anything in sections 1, 5 or 6.
9. Do not commit model files, datasets or secrets.
