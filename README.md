# labelbudget

How many labelled examples does a new document domain need to keep the error rate on accepted answers of a local LLM below 5%, with 95% confidence? See `PLAN.md`.

Status: milestone M1 (statistics on simulated data). There are no results on real documents yet.

## Setup

Needs Python 3.11 or newer.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```

## Live model check

1. Get `llama-server` from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) and the exact model file named in `configs/model.toml`.
2. Start the server:

   ```powershell
   llama-server -m models\Qwen3.5-4B-Q4_K_M.gguf --port 8080 -c 4096 -np 1 --offline
   ```

3. Run the check in a second terminal. It verifies the model's SHA-256, makes one call and saves the raw output under `runs/`:

   ```powershell
   .venv\Scripts\python -m labelbudget.generate.smoke configs/model.toml --backend cpu
   ```
