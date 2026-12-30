"""CLI runner for Lab 1 Phase 2: Model-Based MDP estimation (P_hat, R_hat),
Coverage vs lambda (Q1), and Random Policy rollout distribution check (Q2) — strictly NO DP/VI.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from labs.lab1_rl_foundations.legacy.audit_plots import (
    plot_coverage_vs_lambda,
    plot_model_vs_real_distribution,
)
from labs.lab1_rl_foundations.legacy.config import CSR_CONFIG_PATH, load_csr_config
from labs.lab1_rl_foundations.legacy.model_audit import (
    CARTPOLE_AUDIT_BOUNDS,
    SamplingMode,
    StateDiscretizer,
    build_empirical_model_audit,
    compare_length_distributions,
    evaluate_real_random_episodes,
    generate_raw_cartpole_dataset,
    load_raw_dataset,
    save_nb_audit_artifacts,
    save_raw_dataset,
    simulate_random_episodes_in_model,
)
from src.utils.run_logger import RunLogger, write_json, write_text

LAB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = LAB_ROOT.parents[1]
DEFAULT_EXPERIMENT_ROOT = LAB_ROOT / "docs" / "exp" / "phase2_model_audit"
DEFAULT_BINS_GRID: tuple[int, ...] = (4, 6, 8, 10, 14, 18)
DEFAULT_N_GRID: tuple[int, ...] = (10_000, 50_000, 100_000, 250_000, 500_000)


def _save_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_text(csv_path, buf.getvalue())


def _load_or_generate_raw(
    raw_path: Path,
    meta_dir: Path,
    n_samples: int,
    sampling: SamplingMode,
    seed: int,
    force_regen: bool,
    bounds: tuple[tuple[float, float], ...] = CARTPOLE_AUDIT_BOUNDS,
):
    meta_path = meta_dir / f"{raw_path.stem}.meta.json"
    can_reuse = False
    if not force_regen and raw_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_bounds = tuple((float(lo), float(hi)) for lo, hi in meta.get("bounds", []))
        if (
            meta.get("sampling") == sampling
            and int(meta.get("seed", -1)) == seed
            and int(meta.get("n_samples", -1)) == n_samples
            and len(meta_bounds) == len(bounds)
            and all(
                np.isclose(m_lo, b_lo, atol=1e-9) and np.isclose(m_hi, b_hi, atol=1e-9)
                for (m_lo, m_hi), (b_lo, b_hi) in zip(meta_bounds, bounds, strict=True)
            )
        ):
            can_reuse = True

    if can_reuse:
        return load_raw_dataset(raw_path, verify_sha256=True, meta_dir=meta_dir)

    dataset = generate_raw_cartpole_dataset(
        n_samples=n_samples,
        sampling=sampling,
        bounds=bounds,
        seed=seed,
    )
    saved = save_raw_dataset(
        dataset=dataset,
        npz_path=raw_path,
        sampling=sampling,
        seed=seed,
        bounds=bounds,
        repo_root=REPO_ROOT,
        meta_dir=meta_dir,
    )
    return dataset, saved.metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CSR_CONFIG_PATH)
    parser.add_argument("--sampling", choices=("uniform", "rollout"), default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--bins", type=int, nargs="+", default=None)
    parser.add_argument("--n-grid", type=int, nargs="+", default=None)
    parser.add_argument("--real-episodes", type=int, default=None)
    parser.add_argument("--model-episodes", type=int, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_EXPERIMENT_ROOT)
    parser.add_argument("--force-regen", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_csr_config(args.config)
    p2 = cfg["phase2"]
    args.sampling = p2["sampling"] if args.sampling is None else args.sampling
    args.seed = cfg["seed"] if args.seed is None else args.seed
    args.n_samples = p2["n_samples"] if args.n_samples is None else args.n_samples
    args.bins = list(p2["bins"]) if args.bins is None else args.bins
    args.n_grid = list(p2["n_grid"]) if args.n_grid is None else args.n_grid
    args.real_episodes = p2["real_episodes"] if args.real_episodes is None else args.real_episodes
    args.model_episodes = p2["model_episodes"] if args.model_episodes is None else args.model_episodes
    args.bounds = p2["bounds"]
    return args


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    args = parse_args()
    bins_grid = [int(b) for b in args.bins]
    n_grid = [int(n) for n in args.n_grid]
    if max(n_grid) > args.n_samples:
        raise ValueError(f"Max N in --n-grid ({max(n_grid)}) exceeds --n-samples ({args.n_samples}).")

    output_root = args.output_root.resolve()
    results_dir = output_root / "results"
    plots_dir = output_root / "plots"
    runs_dir = output_root / "runs"
    for folder in (results_dir, plots_dir, runs_dir):
        folder.mkdir(parents=True, exist_ok=True)

    raw_path = results_dir / f"cartpole_{args.n_samples // 1000}k.npz" if args.n_samples % 1000 == 0 else results_dir / f"cartpole_{args.n_samples}.npz"
    run_name = f"phase2_audit_{args.sampling}_seed{args.seed}"

    with RunLogger(output_root, run_name) as run:
        dataset, raw_meta = _load_or_generate_raw(
            raw_path=raw_path,
            meta_dir=results_dir,
            n_samples=args.n_samples,
            sampling=args.sampling,
            seed=args.seed,
            force_regen=args.force_regen,
            bounds=args.bounds,
        )
        run.info(
            "Loaded raw dataset %s: N=%d, sampling=%s, terminated=%.2f%%",
            raw_path.name,
            args.n_samples,
            args.sampling,
            raw_meta["terminated_rate_pct"],
        )

        real_lengths = evaluate_real_random_episodes(
            env_id="CartPole-v1",
            num_episodes=args.real_episodes,
            seed=args.seed,
        )
        real_mean = float(np.mean(real_lengths))
        real_std = float(np.std(real_lengths))
        run.info("Real CartPole-v1 Random (%d ep): mean=%.2f ± %.2f", args.real_episodes, real_mean, real_std)

        grid_rows: list[dict[str, Any]] = []
        summary_rows: list[dict[str, Any]] = []
        model_plot_entries: dict[int, dict[str, Any]] = {}

        for nb in bins_grid:
            discretizer = StateDiscretizer(bins=nb, bounds=args.bounds)
            s_ids_full = discretizer.encode_batch(dataset.s)
            s2_ids_full = discretizer.encode_batch(dataset.s2)
            s2_ids_full = np.where(dataset.terminated, discretizer.terminal_state, s2_ids_full)
            pre_encoded = (s_ids_full, s2_ids_full)

            full_audit = None
            for n_sub in n_grid:
                audit = build_empirical_model_audit(
                    discretizer=discretizer,
                    dataset=dataset,
                    n_samples=n_sub,
                    pre_encoded=pre_encoded,
                )
                grid_rows.append(
                    {
                        "nb": nb,
                        "n_states": discretizer.n_states,
                        "n_samples": n_sub,
                        "lam": audit.lam,
                        "nnz": audit.nnz,
                        "coverage_pct": audit.coverage_pct,
                        "coverage_theory_pct": audit.coverage_theory_pct,
                        "coverage_ge10_pct": audit.coverage_ge10_pct,
                        "n_min": audit.n_min,
                        "se_mean": audit.se_mean,
                        "se_worst": audit.se_worst if audit.se_worst is not None else "N/A",
                    }
                )
                if n_sub == args.n_samples:
                    full_audit = audit

            if full_audit is None:
                full_audit = build_empirical_model_audit(
                    discretizer=discretizer,
                    dataset=dataset,
                    n_samples=args.n_samples,
                    pre_encoded=pre_encoded,
                )

            rollout_res = simulate_random_episodes_in_model(
                discretizer=discretizer,
                P=full_audit.P,
                num_episodes=args.model_episodes,
                max_steps=500,
                seed=args.seed + nb,
            )
            dist_stats = compare_length_distributions(real_lengths=real_lengths, model_lengths=rollout_res.lengths)

            summary_rows.append(
                {
                    "nb": nb,
                    "n_states": discretizer.n_states,
                    "n_samples": full_audit.n_samples,
                    "lam": full_audit.lam,
                    "nnz": full_audit.nnz,
                    "coverage_pct": full_audit.coverage_pct,
                    "coverage_theory_pct": full_audit.coverage_theory_pct,
                    "coverage_ge10_pct": full_audit.coverage_ge10_pct,
                    "n_min": full_audit.n_min,
                    "n_median": full_audit.n_median,
                    "se_mean": full_audit.se_mean,
                    "se_worst": full_audit.se_worst if full_audit.se_worst is not None else "N/A",
                    "r_hat_mean": full_audit.r_hat_mean,
                    "real_mean": dist_stats["real_mean"],
                    "real_std": dist_stats["real_std"],
                    "real_se": dist_stats["real_se"],
                    "model_mean": dist_stats["model_mean"],
                    "model_std": dist_stats["model_std"],
                    "model_se": dist_stats["model_se"],
                    "model_median": dist_stats["model_median"],
                    "mean_diff": dist_stats["mean_diff"],
                    "ks_stat": dist_stats["ks_stat"],
                    "ks_pvalue": dist_stats["ks_pvalue"],
                    "wasserstein_dist": dist_stats["wasserstein_dist"],
                    "unseen_stop_pct": rollout_res.unseen_stop_pct,
                    "max_step_stops": rollout_res.max_step_stops,
                }
            )

            metrics_payload = {
                "raw_dataset": {
                    "file": raw_meta["file_name"],
                    "sha256": raw_meta["sha256"],
                    "sampling": raw_meta["sampling"],
                    "seed": raw_meta["seed"],
                    "terminated_rate_pct": raw_meta["terminated_rate_pct"],
                },
                "discretization": {
                    "nb": nb,
                    "n_states": discretizer.n_states,
                    "terminal_state": discretizer.terminal_state,
                    "total_states": discretizer.total_states,
                },
                "q1_coverage": {
                    "n_samples": full_audit.n_samples,
                    "lam": full_audit.lam,
                    "nnz": full_audit.nnz,
                    "visited_sa": full_audit.visited_sa,
                    "coverage_pct": full_audit.coverage_pct,
                    "coverage_theory_pct": full_audit.coverage_theory_pct,
                    "coverage_ge10_pct": full_audit.coverage_ge10_pct,
                    "n_min": full_audit.n_min,
                    "n_median": full_audit.n_median,
                    "se_mean": full_audit.se_mean,
                    "se_worst": full_audit.se_worst,
                    "r_hat_min": full_audit.r_hat_min,
                    "r_hat_mean": full_audit.r_hat_mean,
                    "r_hat_max": full_audit.r_hat_max,
                },
                "q2_random_rollout_comparison": {
                    **dist_stats,
                    "term_stops": rollout_res.term_stops,
                    "unseen_stops": rollout_res.unseen_stops,
                    "unseen_stop_pct": rollout_res.unseen_stop_pct,
                    "max_step_stops": rollout_res.max_step_stops,
                },
            }
            save_nb_audit_artifacts(audit=full_audit, metrics_payload=metrics_payload, nb_dir=results_dir / f"nb_{nb}")

            model_plot_entries[nb] = {
                "lengths": rollout_res.lengths,
                "lam": full_audit.lam,
                "model_mean": dist_stats["model_mean"],
                "model_std": dist_stats["model_std"],
                "wasserstein_dist": dist_stats["wasserstein_dist"],
                "ks_stat": dist_stats["ks_stat"],
                "unseen_stop_pct": rollout_res.unseen_stop_pct,
            }
            run.info(
                "NB=%2d | S=%7d | lam=%6.2f | cov=%6.2f%% | n_min=%3d | Model=%.2f±%.1f | unseen=%.2f%%",
                nb,
                discretizer.n_states,
                full_audit.lam,
                full_audit.coverage_pct,
                full_audit.n_min,
                dist_stats["model_mean"],
                dist_stats["model_std"],
                rollout_res.unseen_stop_pct,
            )

        summary_csv = results_dir / "summary.csv"
        grid_csv = results_dir / "coverage_grid.csv"
        q1_plot = plots_dir / "q1_coverage_vs_lambda.png"
        q2_plot = plots_dir / "q2_model_vs_real_dist.png"

        _save_csv(summary_rows, summary_csv)
        _save_csv(grid_rows, grid_csv)
        plot_coverage_vs_lambda(grid_rows=grid_rows, output_path=q1_plot)
        plot_model_vs_real_distribution(real_lengths=real_lengths, model_results_by_nb=model_plot_entries, output_path=q2_plot)

        write_json(
            run.directory / "metrics" / f"{run_name}_config.json",
            {
                "config_file": args.config.name,
                "sampling": args.sampling,
                "seed": args.seed,
                "n_samples": args.n_samples,
                "bins": bins_grid,
                "n_grid": n_grid,
                "real_episodes": args.real_episodes,
                "model_episodes": args.model_episodes,
                "5W1H": {
                    "what": "Empirical Model-Based MDP (P_hat, R_hat), Q1 Coverage vs lambda, Q2 Model vs Real Random distribution",
                    "why": "Validate Lab 1 Phase 2 (Mục 4.1-4.3) strictly without DP/VI",
                    "when": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "where": "CartPole-v1 on CPU",
                    "who": "Lab 1 team, for course evaluation",
                    "how": "500k uniform samples across 6 NB grids and 5 sample prefixes, 10k pure model rollouts vs 10k real rollouts",
                },
                "outputs": [
                    "results/summary.csv",
                    "results/coverage_grid.csv",
                    "plots/q1_coverage_vs_lambda.png",
                    "plots/q2_model_vs_real_dist.png",
                ],
            },
        )
        print(summary_csv)


if __name__ == "__main__":
    main()
