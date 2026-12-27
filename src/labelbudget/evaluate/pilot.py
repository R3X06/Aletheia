"""Pilot report: accuracy, risk-coverage curves, GO / NO-GO check and timing."""

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

from labelbudget.generate.runner import read_generations
from labelbudget.grade.run import (
    GradedRow,
    hand_check_agreement,
    latest_output,
    new_output,
    read_grades,
)
from labelbudget.methods.base import RISK_TOLERANCE, DomainData, FloatArray
from labelbudget.runlog import git_state, write_json
from labelbudget.score.features import FEATURES
from labelbudget.score.run import ScoredRow, read_scores

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 - the backend must be set first

ALPHA = 0.05
MIN_COVERAGE = 0.2
FULL_RUN_QUESTIONS = 12 * 1000  # PLAN.md section 4: ideally 12 domains of 1,000 questions

SERIES, LIMIT, INK, MUTED, GRID = "#257de0", "#dc3c3d", "#191919", "#666666", "#e4e4e4"


def coverages(domain: DomainData) -> FloatArray:
    """Coverage at each threshold of the domain's risk curve."""
    ranked = np.sort(domain.scores)
    return 1 - np.searchsorted(ranked, domain.curve.thresholds, side="left") / ranked.size


def go_check(domain: DomainData) -> dict[str, Any]:
    """Is there a threshold with risk at most ALPHA and coverage at least MIN_COVERAGE?

    Looks at the same questions many times, so it is optimistic: a rough check only.
    """
    coverage, risk = coverages(domain), domain.curve.risks
    usable = coverage >= MIN_COVERAGE - 1e-9
    passing = usable & (risk <= ALPHA + RISK_TOLERANCE)
    return {
        "go": bool(passing.any()),
        "best_coverage_within_limit": float(coverage[passing].max()) if passing.any() else None,
        "lowest_risk_at_min_coverage": float(risk[usable].min()),
    }


def _domain_data(name: str, rows: list[ScoredRow], column: str) -> DomainData:
    values = [r.score if column == "score" else r.features[column] for r in rows]
    return DomainData(name, np.array(values, dtype=float), np.array([not r.correct for r in rows]))


def _grade_summary(rows: list[GradedRow]) -> dict[str, Any]:
    evidence = [r.evidence_retrieved for r in rows if r.evidence_retrieved is not None]
    return {
        "questions": len(rows),
        "accuracy": float(np.mean([r.grade.correct for r in rows])),
        "unparseable_rate": float(np.mean([r.grade.status == "unparseable" for r in rows])),
        "no_answer_rate": float(np.mean([r.grade.status == "no_answer" for r in rows])),
        "all_evidence_retrieved_rate": float(np.mean(evidence)) if evidence else None,
    }


def timing(run_dir: Path) -> dict[str, Any]:
    """Speed from every saved question, so a killed session still counts.

    Each question's own duration is divided by how many ran at once. Domains count equally,
    because their context lengths differ. Server start-up and idle slots are not included.
    """
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    seconds: dict[str, list[float]] = {}
    for row in read_generations(run_dir):
        seconds.setdefault(row["domain"], []).append(row["seconds"])
    concurrency = run["config"]["concurrency"]
    per_domain = {name: float(np.mean(s)) / concurrency for name, s in seconds.items()}
    mean = float(np.mean(list(per_domain.values())))
    return {
        "backend": run["backend"],
        "concurrency": concurrency,
        "seconds_per_question": per_domain,
        "full_run_questions": FULL_RUN_QUESTIONS,
        "full_run_hours": mean * FULL_RUN_QUESTIONS / 3600,
    }


def plot_curves(domains: list[DomainData], path: Path) -> None:
    fig, axes = plt.subplots(
        1, len(domains), figsize=(4.6 * len(domains), 3.8), sharey=True, squeeze=False
    )
    for ax, domain in zip(axes[0], domains, strict=True):
        ax.axhline(ALPHA, color=LIMIT, linewidth=1.2, linestyle=(0, (4, 3)))
        ax.text(0.99, ALPHA + 0.012, "5% limit", ha="right", color=MUTED, fontsize=9)
        ax.plot(coverages(domain), domain.curve.risks, color=SERIES, linewidth=2)
        ax.set_title(f"{domain.name} (n={domain.scores.size})", loc="left", color=INK, fontsize=11)
        ax.set_xlabel("Coverage: share of questions accepted", color=MUTED)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.xaxis.set_major_formatter("{x:.0%}")
        ax.yaxis.set_major_formatter("{x:.0%}")
        ax.tick_params(colors=MUTED, length=0)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    axes[0][0].set_ylabel("Error rate among accepted answers", color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def report_run(run_dir: Path, hand_check: Path | None) -> Path:
    grades = read_grades(latest_output(run_dir, "grades"))
    scores = read_scores(latest_output(run_dir, "scores"))
    names = list(dict.fromkeys(r.domain for r in scores))
    scored = {name: [r for r in scores if r.domain == name] for name in names}
    summary: dict[str, Any] = {
        "git": git_state(Path(__file__).parent),
        "domains": {
            name: {
                **_grade_summary([g for g in grades if g.domain == name]),
                "score": go_check(_domain_data(name, scored[name], "score")),
                "single_features": {
                    f: go_check(_domain_data(name, scored[name], f)) for f in FEATURES
                },
            }
            for name in names
        },
        "timing": timing(run_dir),
        "hand_check_file": hand_check.name if hand_check else None,
        "hand_check": hand_check_agreement(hand_check, grades) if hand_check else None,
    }
    out = new_output(run_dir, "reports")
    write_json(out / "summary.json", summary)
    plot_curves(
        [_domain_data(name, scored[name], "score") for name in names], out / "risk_coverage.png"
    )
    print(json.dumps(summary, indent=2))
    print(f"-> {out}")
    return out
