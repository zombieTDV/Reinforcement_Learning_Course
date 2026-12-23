"""Lab 1 Phase 3 Dynamic Programming visualizations (convergence, resources, eval boxplot, V/pi heatmap)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from labs.lab1_rl_foundations.legacy.model_audit import StateDiscretizer


def _create_figure(figsize: tuple[float, float], show: bool):
    if show:
        import matplotlib.pyplot as plt

        return plt.figure(figsize=figsize)
    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    return fig


def _finalize_figure(fig: Figure, output_path: Path, show: bool, dpi: int) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    if show:
        import matplotlib.pyplot as plt

        if matplotlib.get_backend().lower() != "agg":
            plt.show()
        plt.close(fig)
    return output_path


def plot_dp_convergence(
    vi_history: Sequence[Mapping[str, Any]],
    pi_iter_history: Sequence[Mapping[str, Any]],
    pi_direct_history: Sequence[Mapping[str, Any]],
    nb: int,
    eps: float,
    output_path: Path,
    eps_eval: float | None = None,
    show: bool = False,
    dpi: int = 150,
) -> Path:
    """Chart 1 (Q1): max|ΔV| (log Y-axis) vs cumulative total sweeps for VI, PI-iter, and PI-spsolve."""
    fig = _create_figure((10.0, 5.4), show=show)
    ax = fig.subplots(1, 1)

    vi_x = np.array([int(r["sweep"]) for r in vi_history], dtype=np.int64)
    vi_y = np.maximum(np.array([float(r["delta"]) for r in vi_history], dtype=np.float64), 1e-16)
    ax.plot(
        vi_x,
        vi_y,
        color="#1F77B4",
        linewidth=2.0,
        label=f"Value Iteration ({len(vi_history)} sweeps)",
        zorder=4,
    )

    if pi_iter_history:
        pii_x = np.array([int(r["total_sweep"]) for r in pi_iter_history], dtype=np.int64)
        pii_y = np.maximum(np.array([float(r["delta"]) for r in pi_iter_history], dtype=np.float64), 1e-16)
        n_outer_iter = max(int(r["outer_iter"]) for r in pi_iter_history)
        ax.plot(
            pii_x,
            pii_y,
            color="#FF7F0E",
            linewidth=1.5,
            alpha=0.9,
            label=f"PI-iter ({n_outer_iter} outer / {len(pi_iter_history)} total sweeps)",
            zorder=3,
        )
        outer_starts = [r for r in pi_iter_history if int(r["inner_sweep"]) == 1]
        ax.scatter(
            [int(r["total_sweep"]) for r in outer_starts],
            [max(float(r["delta"]), 1e-16) for r in outer_starts],
            color="#D95F02",
            s=28,
            zorder=5,
            label="PI-iter outer policy update",
        )

    if pi_direct_history:
        pid_x = np.array([int(r["total_sweep"]) for r in pi_direct_history], dtype=np.int64)
        pid_y = np.maximum(np.array([float(r["delta"]) for r in pi_direct_history], dtype=np.float64), 1e-16)
        ax.plot(
            pid_x,
            pid_y,
            color="#2CA02C",
            marker="s",
            markersize=6.0,
            linewidth=2.0,
            label=f"PI-spsolve ({len(pi_direct_history)} direct linear solves)",
            zorder=6,
        )

    ax.axhline(eps, color="#D62728", linestyle="--", linewidth=1.3, label=f"VI tolerance ε = {eps:.0e}")
    if eps_eval is not None and not math.isclose(eps_eval, eps):
        ax.axhline(
            eps_eval,
            color="#9467BD",
            linestyle=":",
            linewidth=1.3,
            label=f"PI-iter eval tolerance ε_eval = {eps_eval:.0e}",
        )
    ax.set_yscale("log")
    ax.set_xlabel("Cumulative Sweeps (VI sweeps / PI-iter total inner sweeps / PI-spsolve outer solves)")
    ax.set_ylabel(r"$\max_s |\Delta V(s)|$ (log scale)")
    ax.grid(True, which="both", linestyle=":", alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.95)
    ax.set_title(
        f"Q1: Convergence Speed — max|ΔV| vs Cumulative Sweeps (NB = {nb}, S = {nb**4:,})",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    return _finalize_figure(fig, output_path, show=show, dpi=dpi)


def plot_dp_resources(
    resource_rows: Sequence[Mapping[str, Any]],
    nb: int,
    output_path: Path,
    show: bool = False,
    dpi: int = 150,
) -> Path:
    """Chart 2 (Q2): Wall-clock time (mean ± std) and Peak RSS memory (MB) across DP methods."""
    fig = _create_figure((11.5, 4.8), show=show)
    ax_time, ax_ram = fig.subplots(1, 2)

    labels = [str(r["label"]) for r in resource_rows]
    colors = ["#1F77B4", "#FF7F0E", "#2CA02C"][: len(labels)]
    x_pos = np.arange(len(labels))

    time_means = [float(r["time_mean_sec"]) if r.get("time_mean_sec") is not None else 0.0 for r in resource_rows]
    time_stds = [float(r["time_std_sec"]) if r.get("time_std_sec") is not None else 0.0 for r in resource_rows]
    rss_peaks = [float(r["peak_rss_mb"]) if r.get("peak_rss_mb") is not None else 0.0 for r in resource_rows]
    rss_deltas = [float(r["delta_rss_mb"]) if r.get("delta_rss_mb") is not None else 0.0 for r in resource_rows]

    bars_t = ax_time.bar(x_pos, time_means, yerr=time_stds, capsize=5, color=colors, alpha=0.88, edgecolor="#222222")
    ax_time.set_xticks(x_pos)
    ax_time.set_xticklabels(labels)
    ax_time.set_ylabel("Wall-Clock Time (seconds, mean ± std)")
    ax_time.set_ylim(0.0, max(max(time_means) * 1.28, 0.05))
    ax_time.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax_time.set_title("Wall-Clock Time (≥ 3 isolated runs)", fontsize=10.5)

    for bar, r in zip(bars_t, resource_rows):
        if r.get("status", "ok") != "ok":
            ax_time.text(bar.get_x() + bar.get_width() / 2.0, 0.02, str(r["status"]), ha="center", va="bottom", color="#D62728", fontweight="bold")
        else:
            t_m = float(r["time_mean_sec"])
            t_s = float(r["time_std_sec"])
            ax_time.text(
                bar.get_x() + bar.get_width() / 2.0,
                t_m + t_s + max(time_means) * 0.03,
                f"{t_m:.3f}s\n(±{t_s:.3f})",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    bars_r = ax_ram.bar(x_pos, rss_peaks, color=colors, alpha=0.88, edgecolor="#222222")
    ax_ram.set_xticks(x_pos)
    ax_ram.set_xticklabels(labels)
    ax_ram.set_ylabel("Peak RSS Memory (MB, subprocess psutil)")
    ax_ram.set_ylim(0.0, max(max(rss_peaks) * 1.25, 10.0))
    ax_ram.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax_ram.set_title("Peak Process RSS (includes C/SuperLU native RAM)", fontsize=10.5)

    for bar, r, peak, delta in zip(bars_r, resource_rows, rss_peaks, rss_deltas):
        if r.get("status", "ok") != "ok":
            ax_ram.text(bar.get_x() + bar.get_width() / 2.0, 2.0, str(r["status"]), ha="center", va="bottom", color="#D62728", fontweight="bold")
        else:
            ax_ram.text(
                bar.get_x() + bar.get_width() / 2.0,
                peak + max(rss_peaks) * 0.025,
                f"{peak:.1f} MB\n(+{delta:.1f} MB)",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.suptitle(
        f"Q2: Resource Cost Comparison — Time & Peak RSS (NB = {nb}, S = {nb**4:,})",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    return _finalize_figure(fig, output_path, show=show, dpi=dpi)


def plot_eval_vs_random(
    dp_returns: np.ndarray,
    random_returns: np.ndarray,
    nb: int,
    output_path: Path,
    show: bool = False,
    dpi: int = 150,
) -> Path:
    """Chart 3 (Mục 4.5): Boxplot comparing real CartPole-v1 episode lengths of pi_DP vs Random Agent."""
    fig = _create_figure((8.8, 5.2), show=show)
    ax = fig.subplots(1, 1)

    r_arr = np.asarray(random_returns, dtype=np.float64)
    d_arr = np.asarray(dp_returns, dtype=np.float64)

    bp = ax.boxplot(
        [r_arr, d_arr],
        tick_labels=[
            f"Random Agent\n({r_arr.size:,} ep)",
            f"DP Policy ($\\pi_{{VI}}$, NB={nb})\n({d_arr.size:,} ep)",
        ],
        patch_artist=True,
        widths=0.45,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "#D62728", "markeredgecolor": "#222222", "markersize": 7},
        medianprops={"color": "#111111", "linewidth": 2.0},
    )
    bp["boxes"][0].set_facecolor("#A6CEE3")
    bp["boxes"][1].set_facecolor("#B2DF8A")

    ax.axhline(500.0, color="#2CA02C", linestyle="--", linewidth=1.4, label="Max CartPole-v1 return (500)")

    r_mean, r_std = float(np.mean(r_arr)), float(np.std(r_arr))
    d_mean, d_std = float(np.mean(d_arr)), float(np.std(d_arr))
    d_min = float(np.min(d_arr))
    d_pct500 = float(100.0 * np.mean(d_arr >= 500.0))

    summary_text = (
        f"Random : {r_mean:.1f} ± {r_std:.1f} (0.0% at 500)\n"
        f"DP (NB={nb}): {d_mean:.1f} ± {d_std:.1f} | min={d_min:.0f} | {d_pct500:.1f}% at 500"
    )
    ax.text(
        0.03,
        0.84,
        summary_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.94, "edgecolor": "#CCCCCC"},
    )

    ax.set_ylabel("Episode Length / Total Return (real CartPole-v1)")
    ax.set_ylim(0.0, 565.0)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    ax.set_title(
        f"Mục 4.5: Real CartPole-v1 Evaluation — DP Policy vs Random Agent (NB = {nb})",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    return _finalize_figure(fig, output_path, show=show, dpi=dpi)


def plot_value_policy_heatmap(
    V: np.ndarray,
    pi: np.ndarray,
    discretizer: StateDiscretizer,
    nb: int,
    output_path: Path,
    show: bool = False,
    dpi: int = 150,
) -> Path:
    """Chart 4: 2D (theta x theta_dot) slice of V(s) and decision boundary pi(s) at middle (x, x_dot) bins.

    Reshapes strictly in (x, x_dot, theta, theta_dot) order matching np.ravel_multi_index in Phase 2.
    """
    n_nonterm = nb**4
    mid = nb // 2

    v_grid = np.asarray(V[:n_nonterm], dtype=np.float64).reshape(nb, nb, nb, nb)
    pi_grid = np.asarray(pi[:n_nonterm], dtype=np.int64).reshape(nb, nb, nb, nb)

    v_slice = v_grid[mid, mid, :, :].T
    pi_slice = pi_grid[mid, mid, :, :].T

    th_lo_deg = math.degrees(discretizer.bounds[2][0])
    th_hi_deg = math.degrees(discretizer.bounds[2][1])
    om_lo, om_hi = discretizer.bounds[3]

    th_centers = np.linspace(th_lo_deg, th_hi_deg, nb + 1)
    th_centers = 0.5 * (th_centers[:-1] + th_centers[1:])
    om_centers = np.linspace(om_lo, om_hi, nb + 1)
    om_centers = 0.5 * (om_centers[:-1] + om_centers[1:])

    fig = _create_figure((8.4, 6.4), show=show)
    ax = fig.subplots(1, 1)

    im = ax.imshow(
        v_slice,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        extent=[th_lo_deg, th_hi_deg, om_lo, om_hi],
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r"Optimal State Value $V^*(s)$")

    xx, yy = np.meshgrid(th_centers, om_centers)
    if np.min(pi_slice) < 0.5 < np.max(pi_slice):
        ax.contour(
            xx,
            yy,
            pi_slice,
            levels=[0.5],
            colors=["white"],
            linewidths=2.4,
            linestyles="-",
        )

    font_sz = 7.5 if nb <= 10 else 6.0
    v_mid_color = 0.5 * (float(np.min(v_slice)) + float(np.max(v_slice)))
    for r_i in range(nb):
        for c_i in range(nb):
            act_char = "R" if int(pi_slice[r_i, c_i]) == 1 else "L"
            txt_color = "#111111" if float(v_slice[r_i, c_i]) > v_mid_color else "#FFFFFF"
            ax.text(
                th_centers[c_i],
                om_centers[r_i],
                act_char,
                ha="center",
                va="center",
                fontsize=font_sz,
                fontweight="bold",
                color=txt_color,
                alpha=0.85,
            )

    ax.axvline(0.0, color="#FFFFFF", linestyle=":", linewidth=0.9, alpha=0.6)
    ax.axhline(0.0, color="#FFFFFF", linestyle=":", linewidth=0.9, alpha=0.6)
    ax.set_xlabel(r"Pole Angle $\theta$ (degrees)")
    ax.set_ylabel(r"Pole Angular Velocity $\dot{\theta}$ (rad/s)")
    ax.set_title(
        f"Optimal Value $V^*$ & Policy Boundary $\\pi^*$ (L=0, R=1) — NB = {nb} (slice x_bin={mid}, v_bin={mid})",
        fontsize=10.8,
        fontweight="bold",
    )
    fig.tight_layout()
    return _finalize_figure(fig, output_path, show=show, dpi=dpi)


def plot_visited_nsa_histogram(
    visited_nsa: np.ndarray,
    nb: int,
    output_path: Path,
    show: bool = False,
    dpi: int = 150,
) -> Path:
    """Diagnostic chart: histogram of Phase 2 n(s,a) counts at states visited by pi_DP on real env."""
    fig = _create_figure((8.5, 4.6), show=show)
    ax = fig.subplots(1, 1)

    arr = np.asarray(visited_nsa, dtype=np.int64)
    span = int(arr.max() - arr.min()) if arr.size else 0
    bins: Any = np.arange(int(arr.min()), int(arr.max()) + 2) - 0.5 if span <= 45 else 30
    ax.hist(arr, bins=bins, color="#4C78A8", alpha=0.82, edgecolor="#222222")
    ax.axvline(float(np.mean(arr)), color="#D62728", linestyle="--", linewidth=1.6, label=f"Mean n(s,a) = {np.mean(arr):.1f}")
    ax.set_xlabel(r"Phase 2 Sample Count $n(s, a)$ at Real On-Policy Steps")
    ax.set_ylabel("Number of Real Steps")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title(
        f"Diagnostic: Phase 2 Sample Density n(s,a) Visited by DP Policy (NB = {nb}, unseen={100.0 * np.mean(arr == 0):.2f}%)",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout()
    return _finalize_figure(fig, output_path, show=show, dpi=dpi)
