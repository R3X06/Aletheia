"""Milestone M0 check: one live call must return an answer with logprobs and no thinking.

Usage: python -m labelbudget.generate.smoke configs/model.toml --backend cpu
"""

import argparse
from pathlib import Path

import httpx

from labelbudget.config import ModelConfig, load_model_config
from labelbudget.generate.client import Answer, LlamaClient, build_greedy_request, parse_answer
from labelbudget.generate.runlog import git_state, new_run_dir, sha256_file, write_json

PROMPT_VERSION = "smoke-v1"
MESSAGES = [
    {"role": "system", "content": "Answer using only the context. Reply with the answer only."},
    {
        "role": "user",
        "content": "Context: The lease starts on 1 March 2021 and runs for five years.\n\n"
        "Question: How long does the lease run?",
    },
]


def run_smoke(
    config: ModelConfig, client: LlamaClient, backend: str, runs_root: Path
) -> tuple[Answer, Path]:
    props = client.props()
    actual_sha = sha256_file(Path(props["model_path"]))
    if actual_sha != config.model.sha256:
        raise ValueError(f"model SHA-256 {actual_sha} does not match config {config.model.sha256}")

    request = build_greedy_request(MESSAGES, config.generation)
    run_dir = new_run_dir(runs_root, "smoke")
    write_json(
        run_dir / "meta.json",
        {
            "seed": config.generation.seed,
            "git": git_state(Path(__file__).parent),
            "model_sha256": actual_sha,
            "llama_cpp": props["build_info"],
            "backend": backend,
            "prompt_version": PROMPT_VERSION,
        },
    )
    write_json(run_dir / "request.json", request)
    raw = client.chat(request)
    write_json(run_dir / "response.json", raw)  # saved before parsing, so failures are kept
    return parse_answer(raw), run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--backend", choices=["cpu", "vulkan", "cuda"], required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()

    config = load_model_config(args.config)
    with httpx.Client(
        base_url=config.server.base_url, timeout=config.server.timeout_seconds
    ) as http:
        answer, run_dir = run_smoke(config, LlamaClient(http), args.backend, args.runs)

    print(f"answer: {answer.text!r} (finish_reason={answer.finish_reason})")
    for t in answer.tokens:
        print(f"  {t.token!r:>14}  {t.logprob:.4f}")
    print(f"saved: {run_dir}")


if __name__ == "__main__":
    main()
