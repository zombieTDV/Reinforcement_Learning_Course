"""Run the Lab 1 reference experiment, bin and sample budget comparisons."""

import argparse
import csv
import io
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np

from labs.lab1_rl_foundations.legacy.config import (
    CONFIG_PATH,
    DEFAULT_BIN_SWEEP,
    DEFAULT_BUDGET_SWEEP,
    DEFAULT_ROOT,
    DEFAULT_SEEDS,
    load_settings,
)
from labs.lab1_rl_foundations.legacy.reporting import (
    COLORS,
    LABELS,
    export_discrete_state_table,
    plt,
)
from labs.lab1_rl_foundations.legacy.run_lab1 import now, run_experiment
from src.utils.run_logger import write_json, write_text

SEEDS = DEFAULT_SEEDS
BINS = DEFAULT_BIN_SWEEP
BUDGETS = DEFAULT_BUDGET_SWEEP
METHODS = ("value_iteration", "policy_iteration")
_NON_SCALAR_SETTINGS = {"seeds", "bin_sweep", "budget_sweep", "discretization_low", "discretization_high"}


def _extract(directory, root):
    summary = json.loads((directory / "metrics" / "summary.json").read_text(encoding="utf-8"))
    scalar_settings = {
        key: value for key, value in summary["settings"].items()
        if key not in _NON_SCALAR_SETTINGS
    }
    row = {"run": directory.relative_to(root).as_posix(), **scalar_settings}
    model = summary["empirical_model"]
    row.update({
        key: value for key, value in model.items()
        if key not in {"held_out_fit", "discretization_low", "discretization_high"}
    })
    row.update({f"held_out_{key}": value for key, value in model["held_out_fit"].items()})
    row.update(summary["dp_agreement"])
    for strategy, result in summary["strategies"].items():
        row.update({f"{strategy}_{metric}": value for metric, value in result.items()})
    row.update({f"{method}_paired_gain": value for method, value in summary["paired_mean_gain"].items()})
    return row, summary["runtime"]


def _metric(rows, field):
    values = [row[field] for row in rows if row[field] is not None]
    if not values:
        return {"mean": None, "sd_across_seeds": None, "n": 0}
    return {"mean": float(np.mean(values)),
            "sd_across_seeds": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "n": len(values)}


def _aggregate(rows):
    metrics = [field for field, value in rows[0].items()
               if (type(value) in (int, float) or value is None)
               and field not in {"seed", "bins_per_dimension", "model_collection_episodes"}]
    return {field: _metric(rows, field) for field in metrics}


def _plot_sweep(groups, x_key, path):
    x = sorted(groups)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for method in METHODS:
        for ax, metric in ((axes[0, 0], "mean_reward"), (axes[1, 1], "wall_seconds")):
            data = [groups[point][f"{method}_{metric}"] for point in x]
            ax.errorbar(x, [m["mean"] for m in data],
                        yerr=[m["sd_across_seeds"] or 0 for m in data], marker="o",
                        linestyle="--" if method == "policy_iteration" else "-",
                        label=LABELS[method], color=COLORS[method], capsize=3)
    axes[0, 0].axhline(groups[x[0]]["cartpole_random_mean_reward"]["mean"],
                       color=COLORS["cartpole_random"], linestyle=":", label="Random")
    axes[0, 0].set_ylabel("CartPole mean return")
    axes[1, 1].set_ylabel("Planning wall time (s)")
    for ax, field, label in (
        (axes[0, 1], "pair_coverage", "Training grid pairs observed"),
        (axes[1, 0], "held_out_next_state_top1_accuracy", "Held-out next-bin accuracy"),
    ):
        values = [groups[point][field] for point in x]
        ax.errorbar(x, [100 * m["mean"] if m["mean"] is not None else np.nan for m in values],
                    yerr=[100 * (m["sd_across_seeds"] or 0) for m in values],
                    marker="o", color="#455891", capsize=3)
        ax.set_ylabel(label + " (%)")
    for ax in axes.flat:
        ax.set_xlabel(x_key)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize="small")
    axes[1, 1].legend(fontsize="small")
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def run_study(base, root, seeds, bins, budgets, resume):
    root = root.resolve()
    for sub in ("results", "plots"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    bin_values = sorted(set(bins) | {base.bins_per_dimension})
    budget_values = sorted(set(budgets) | {base.model_collection_episodes})
    cases = sorted(
        {(b, base.model_collection_episodes) for b in bin_values}
        | {(base.bins_per_dimension, n) for n in budget_values},
        key=lambda pair: (pair != (base.bins_per_dimension, base.model_collection_episodes), pair),
    )
    rows = []
    sample_run = None
    runtime = None
    for b, n in cases:
        for seed in seeds:
            settings = replace(base, seed=seed, bins_per_dimension=b, model_collection_episodes=n)
            try:
                directory = run_experiment(settings, root, resume=True if resume else None)
            except FileNotFoundError:
                if not resume:
                    raise
                directory = run_experiment(settings, root)
            if sample_run is None:
                sample_run = directory
            row, runtime = _extract(directory, root)
            rows.append(row)

    bin_groups = {b: _aggregate([row for row in rows if row["bins_per_dimension"] == b
                                 and row["model_collection_episodes"] == base.model_collection_episodes])
                  for b in bin_values}
    budget_groups = {n: _aggregate([row for row in rows if row["model_collection_episodes"] == n
                                    and row["bins_per_dimension"] == base.bins_per_dimension])
                     for n in budget_values}
    csv_buffer = io.StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_text(root / "results" / "study_runs.csv", csv_buffer.getvalue())
    write_json(root / "results" / "study_summary.json", {
        "5W1H": {
            "what": "Per-seed performance, model coverage and fit, and DP work and wall time",
            "why": "Assess discretization, sample budget, and VI versus PI",
            "when": now(),
            "where": "Per-run artifacts in runs/ and plots from this experiment",
            "who": "Lab 1 team with Codex assistance, for course evaluation",
            "how": "Mean and sample SD across seeds, with only one sweep factor changed at a time",
        },
        "runtime": runtime,
        "design": {
            "reference_bins": base.bins_per_dimension, "reference_budget_episodes": base.model_collection_episodes,
            "seeds": list(seeds), "budget_episodes": budget_values, "bins": bin_values,
            "discretization_low": list(base.discretization_low),
            "discretization_high": list(base.discretization_high),
            "baseline_episodes_per_seed": base.baseline_episodes,
            "policy_evaluation_episodes_per_seed": base.evaluation_episodes,
            "held_out_episodes_per_seed": base.model_validation_episodes,
            "gamma": base.gamma, "tolerance": base.tolerance,
            "reference_plot_seed": seeds[0],
        },
        "reference": bin_groups[base.bins_per_dimension],
        "bin_sweep": bin_groups, "sample_budget_sweep": budget_groups,
        "runs": [row["run"] for row in rows],
    })
    for filename in sorted((sample_run / "plots").glob("*.png")):
        shutil.copyfile(filename, root / "plots" / filename.name)
    export_discrete_state_table(
        sample_run / "metrics" / "empirical_mdp.npz",
        root / "results" / "discrete_state_space_table.csv",
    )
    _plot_sweep(bin_groups, "Bins per dimension", root / "plots" / "bin_sweep.png")
    _plot_sweep(budget_groups, "Model collection episodes", root / "plots" / "sample_budget_sweep.png")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--bins", type=int, nargs="+", default=None)
    parser.add_argument("--budgets", type=int, nargs="+", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    base = load_settings(args.config)
    seeds = tuple(dict.fromkeys(base.seeds if args.seeds is None else args.seeds))
    bins = base.bin_sweep if args.bins is None else args.bins
    budgets = base.budget_sweep if args.budgets is None else args.budgets
    n = run_study(base, args.output_root, seeds, bins, budgets, args.resume)
    print(f"Lab 1 study completed: {n} runs")


if __name__ == "__main__":
    main()
