"""Simulated domains with known risk, and the milestone M1 simulation run.

Usage: python -m labelbudget.evaluate.simulate configs/simulation.toml
"""

import argparse
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.special import expit

from labelbudget.evaluate.evaluator import (
    CellResult,
    evaluate_cell,
    smallest_budget_reaching,
    violated_domain_share,
)
from labelbudget.methods.base import DomainData, SourceData, ThresholdMethod
from labelbudget.methods.fixed_test import FixedThenTest
from labelbudget.methods.m1_global import GlobalThreshold
from labelbudget.methods.m2_domain import PerDomain
from labelbudget.methods.m3_transfer import TransferThenTest
from labelbudget.runlog import git_state, new_run_dir, write_json

METHODS: tuple[ThresholdMethod, ...] = (
    GlobalThreshold(),
    PerDomain(),
    TransferThenTest(),
    FixedThenTest(),
)
SLOPE = -6.0
TYPICAL_INTERCEPT = -2.5
SHIFTED_INTERCEPT = -1.0


class SimulationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    alpha: float
    delta: float
    budgets: tuple[int, ...]
    source_domains: int
    questions_per_domain: int
    repetitions: int
    boundary_risk: float
    boundary_questions: int
    boundary_repetitions: int


@dataclass(frozen=True)
class Scenario:
    name: str
    cases: tuple[tuple[SourceData, DomainData], ...]  # (sources, held-out target)
    repetitions: int


def logistic_domain(name: str, intercept: float, n: int, rng: np.random.Generator) -> DomainData:
    """Uniform scores with P(error) = expit(intercept + SLOPE * (score - 0.5))."""
    scores = rng.random(n)
    errors = rng.random(n) < expit(intercept + SLOPE * (scores - 0.5))
    return DomainData(name, scores, errors)


def flat_domain(name: str, risk: float, n: int) -> DomainData:
    """Uninformative scores: at every threshold the risk is at least `risk`, by under 1/accepted."""
    accepted = np.arange(n + 1)
    # Rounding guards against products such as 0.07 * 100 = 7.000000000000001.
    errors_so_far = np.ceil(np.round(accepted * risk, 9))
    return DomainData(name, 1 - (accepted[:-1] + 0.5) / n, np.diff(errors_so_far) > 0)


def build_scenarios(config: SimulationConfig, rng: np.random.Generator) -> list[Scenario]:
    n, k = config.questions_per_domain, config.source_domains
    varied = [
        logistic_domain(f"varied_{i}", a, n, rng) for i, a in enumerate(np.linspace(-3.5, -1.5, k))
    ]
    typical = SourceData(
        tuple(logistic_domain(f"typical_{i}", TYPICAL_INTERCEPT, n, rng) for i in range(k))
    )
    shifted = logistic_domain("shifted", SHIFTED_INTERCEPT, n, rng)
    boundary = flat_domain("just_above", config.boundary_risk, config.boundary_questions)
    held_out = tuple(
        (SourceData(tuple(d for d in varied if d is not target)), target) for target in varied
    )
    return [
        Scenario("varied", held_out, config.repetitions),
        Scenario("shifted", ((typical, shifted),), config.repetitions),
        Scenario("just_above", ((typical, boundary),), config.boundary_repetitions),
    ]


def run_scenario(
    scenario: Scenario, config: SimulationConfig, rng: np.random.Generator
) -> list[CellResult]:
    return [
        evaluate_cell(
            method, source, target, budget, config.alpha, config.delta, scenario.repetitions, cell
        )
        for source, target in scenario.cases
        for method in METHODS
        for budget, cell in zip(config.budgets, rng.spawn(len(config.budgets)), strict=True)
    ]


def summarise(cells: list[CellResult], budgets: tuple[int, ...]) -> dict[str, object]:
    global_cells = [c for c in cells if c.method == "m1_global" and c.budget == budgets[0]]
    share, interval = violated_domain_share(global_cells)
    label_budgets = [
        {
            "method": method.name,
            "domain": domain,
            **{
                f"budget_for_{int(s * 100)}pct_of_oracle": smallest_budget_reaching(
                    [c for c in cells if c.method == method.name and c.domain == domain], s
                )
                for s in (0.5, 0.8)
            },
        }
        for method in METHODS
        for domain in dict.fromkeys(c.domain for c in cells)
    ]
    return {
        "m1_global_violated_domains": {"share": share, "interval": interval},
        "label_budgets": label_budgets,
    }


def print_table(name: str, cells: list[CellResult]) -> None:
    print(f"\n{name}: averages over held-out domains, and the worst domain's violation rate")
    print(
        f"{'method':<12}{'budget':>7}{'violation':>11}{'worst':>8}{'certified':>11}{'coverage':>10}"
    )
    for method in METHODS:
        for budget in dict.fromkeys(c.budget for c in cells):
            group = [c for c in cells if c.method == method.name and c.budget == budget]
            violation = [c.violation_rate for c in group]
            print(
                f"{method.name:<12}{budget:>7}{np.mean(violation):>11.4f}{max(violation):>8.4f}"
                f"{np.mean([c.certification_rate for c in group]):>11.3f}"
                f"{np.mean([c.mean_coverage for c in group]):>10.3f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()

    with args.config.open("rb") as f:
        config = SimulationConfig.model_validate(tomllib.load(f))
    data_rng, *scenario_rngs = np.random.default_rng(config.seed).spawn(4)
    results = {}
    run_dir = new_run_dir(args.runs, "simulation")
    write_json(
        run_dir / "meta.json",
        {"git": git_state(Path(__file__).parent), "config": config.model_dump(mode="json")},
    )
    scenarios = build_scenarios(config, data_rng)
    # Each scenario has its own random stream, so running them in parallel changes nothing.
    with ProcessPoolExecutor(max_workers=len(scenarios)) as pool:
        all_cells = pool.map(run_scenario, scenarios, repeat(config), scenario_rngs)
        finished = list(zip(scenarios, all_cells, strict=True))
    for scenario, cells in finished:
        results[scenario.name] = {
            "summary": summarise(cells, config.budgets),
            "cells": [c.model_dump(mode="json") for c in cells],
        }
        print_table(scenario.name, cells)
    write_json(run_dir / "results.json", results)
    print(f"\nsaved: {run_dir}")


if __name__ == "__main__":
    main()
