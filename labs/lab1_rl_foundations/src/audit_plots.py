"""Headless Agg plotting helpers for Lab 1 Phase 2 Model-Based MDP audit (Q1 and Q2)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np


def plot_coverage_vs_lambda(
    grid_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
    title: str | None = None,
    dpi: int = 150,
) -> Path:
    """Plot empirical (s,a) Coverage vs lambda = N / (2 * NB^4) against theory 1 - exp(-lambda)."""
    if not grid_rows:
        raise ValueError("grid_rows must be non-empty.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(10.0, 5.8))
    FigureCanvasAgg(fig)
    ax = fig.subplots(1, 1)

    by_nb: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    all_lams: list[float] = []
    for row in grid_rows:
        nb = int(row["nb"])
        lam = float(row["lam"])
        by_nb[nb].append(row)
        all_lams.append(lam)

    lam_min = max(min(all_lams) * 0.75, 1e-4)
    lam_max = max(all_lams) * 1.35
    lam_curve = np.logspace(np.log10(lam_min), np.log10(lam_max), 400)
    theory_cov = 100.0 * (1.0 - np.exp(-lam_curve))

    ax.plot(
        lam_curve,
        theory_cov,
        color="#111111",
        linestyle="--",
        linewidth=2.0,
        label=r"Theory: $1 - e^{-\lambda}$",
        zorder=5,
    )

    palette = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B"]
    markers = ["o", "s", "^", "D", "v", "P"]

    for idx, nb in enumerate(sorted(by_nb)):
        rows = sorted(by_nb[nb], key=lambda r: float(r["lam"]))
        xs = np.array([float(r["lam"]) for r in rows], dtype=np.float64)
        ys = np.array([float(r["coverage_pct"]) for r in rows], dtype=np.float64)
        ax.plot(
            xs,
            ys,
            color=palette[idx % len(palette)],
            marker=markers[idx % len(markers)],
            linestyle="none",
            markersize=7.0,
            markeredgecolor="white",
            markeredgewidth=0.5,
            alpha=0.92,
            label=f"NB={nb} ($S={nb**4:,}$)",
            zorder=6,
        )

    ax.axvline(5.0, color="#666666", linestyle=":", linewidth=1.2, alpha=0.8)
    ax.text(5.4, 28.0, r"$\lambda=5$" + "\n(99.3% cov)", fontsize=8.5, color="#444444")

    ax.axvline(25.0, color="#2CA02C", linestyle=":", linewidth=1.3, alpha=0.85)
    ax.text(27.0, 28.0, r"$\lambda=25$" + "\n(NB=10 @ 500k)", fontsize=8.5, color="#1B6E1B")

    ax.set_xscale("log")
    ax.set_xlim(lam_min, lam_max)
    ax.set_ylim(-2.0, 105.0)
    ax.set_xlabel(r"Average samples per $(s, a)$ pair: $\lambda = N / (2 \times NB^4)$ (log scale)")
    ax.set_ylabel("Empirical $(s, a)$ Coverage (%)")
    ax.grid(True, which="both", linestyle=":", alpha=0.55)
    ax.legend(loc="lower right", ncol=2, fontsize=8.5, framealpha=0.95)
    ax.set_title(
        title
        or r"Q1: Coverage vs $\lambda$ across $NB \in \{4..18\}$ & $N \in \{10\text{k}..500\text{k}\}$ (Collapse onto $1 - e^{-\lambda}$)",
        fontsize=11.0,
        fontweight="bold",
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    return output_path


def plot_model_vs_real_distribution(
    real_lengths: np.ndarray,
    model_results_by_nb: Mapping[int, Mapping[str, Any]],
    output_path: Path,
    title: str | None = None,
    dpi: int = 150,
) -> Path:
    """Plot 2x3 overlaid histograms (% of episodes) comparing Random Policy lengths: Model P_hat vs Real Env."""
    if not model_results_by_nb:
        raise ValueError("model_results_by_nb must be non-empty.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sorted_nbs = sorted(model_results_by_nb)
    n_panels = len(sorted_nbs)
    n_cols = 3 if n_panels >= 3 else n_panels
    n_rows = (n_panels + n_cols - 1) // n_cols

    fig = Figure(figsize=(4.6 * n_cols, 3.8 * n_rows))
    FigureCanvasAgg(fig)
    axes_grid = fig.subplots(n_rows, n_cols, sharex=True, sharey=True)
    axes_flat = np.atleast_1d(axes_grid).ravel()

    real_arr = np.asarray(real_lengths, dtype=np.float64)
    real_mean = float(np.mean(real_arr))
    real_std = float(np.std(real_arr))

    p99_values = [float(np.percentile(real_arr, 99.5))]
    for nb in sorted_nbs:
        m_arr = np.asarray(model_results_by_nb[nb]["lengths"], dtype=np.float64)
        p99_values.append(float(np.percentile(m_arr, 99.0)))
    x_upper = min(max(80.0, max(p99_values) * 1.05), 140.0)
    bins = np.linspace(0.0, x_upper, 29)

    for idx, nb in enumerate(sorted_nbs):
        ax = axes_flat[idx]
        entry = model_results_by_nb[nb]
        m_arr = np.asarray(entry["lengths"], dtype=np.float64)
        m_mean = float(entry["model_mean"])
        m_std = float(entry["model_std"])
        lam = float(entry["lam"])
        unseen_pct = float(entry.get("unseen_stop_pct", 0.0))

        m_weights = np.full(m_arr.size, 100.0 / float(m_arr.size), dtype=np.float64)
        r_weights = np.full(real_arr.size, 100.0 / float(real_arr.size), dtype=np.float64)

        ax.hist(
            np.clip(m_arr, 0.0, x_upper),
            bins=bins,
            weights=m_weights,
            color="#4C78A8",
            alpha=0.55,
            edgecolor="#2B4C7E",
            linewidth=0.6,
            label=f"Model $\\hat{{P}}$ ({m_arr.size:,} ep)",
        )
        ax.hist(
            np.clip(real_arr, 0.0, x_upper),
            bins=bins,
            weights=r_weights,
            histtype="step",
            color="#E45756",
            linewidth=2.0,
            label=f"Real Env ({real_arr.size:,} ep)",
        )

        ax.axvline(m_mean, color="#1F4E79", linestyle="--", linewidth=1.6)
        ax.axvline(real_mean, color="#C0392B", linestyle="-", linewidth=1.6)

        stats_lines = [
            f"Real : {real_mean:.1f} ± {real_std:.1f}",
            f"Model: {m_mean:.1f} ± {m_std:.1f}",
            f"unseen stop: {unseen_pct:.1f}%",
        ]
        ax.text(
            0.97,
            0.95,
            "\n".join(stats_lines),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "#CCCCCC"},
        )
        ax.set_title(f"NB = {nb} ($\\lambda = {lam:.2f}$)", fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
        if idx == 0:
            ax.legend(loc="center right", fontsize=8.0, framealpha=0.92)

    for idx in range(n_panels, len(axes_flat)):
        axes_flat[idx].axis("off")

    for r in range(n_rows):
        axes_flat[r * n_cols].set_ylabel("Episodes (%)")
    for c in range(n_cols):
        bottom_idx = (n_rows - 1) * n_cols + c
        if bottom_idx < n_panels:
            axes_flat[bottom_idx].set_xlabel("Episode Length (steps, clipped at plot max)")

    first_model_n = int(np.asarray(model_results_by_nb[sorted_nbs[0]]["lengths"]).size)
    fig.suptitle(
        title
        or (
            f"Q2: Random Policy Episode Length Distribution — "
            f"Model $\\hat{{P}}$ ({first_model_n:,} ep) vs Real CartPole-v1 ({real_arr.size:,} ep)"
        ),
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_path, dpi=dpi)
    return output_path
