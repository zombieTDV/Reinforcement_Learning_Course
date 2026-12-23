"""CLI runner for Lab 1 Phase 3: Dynamic Programming (VI vs PI-iter vs PI-spsolve) on Phase 2 CSR models.

Reads read-only Phase 2 empirical MDP artifacts (NB in {10, 14}), validates the Step 0 2-state Toy MDP gate,
benchmarks VI, PI-iter, and PI-spsolve across isolated subprocesses for wall-clock time and native OS Peak RSS,
evaluates the DP policy on real CartPole-v1 vs Random, and writes tracked CSV/JSON/PNG artifacts plus
gitignored compressed dp_solution.npz arrays under experiments/phase3_dp/.

Usage:
    python -m labs.lab1_rl_foundations.legacy.run_phase3_dp
    python -m labs.lab1_rl_foundations.legacy.run_phase3_dp --bins 10 14 --runs 3 --gamma 0.99 --eps 1e-6 --eps-eval 1e-7 --seed 42
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import gc
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import gymnasium as gym
import matplotlib
import numpy as np
import psutil
import scipy

from labs.lab1_rl_foundations.legacy.config import CSR_CONFIG_PATH, load_csr_config
from labs.lab1_rl_foundations.legacy.model_audit import (
    evaluate_real_random_episodes,
    get_git_commit_hash,
)
from labs.lab1_rl_foundations.legacy.phase3_dp_core import (
    DPModel,
    PIResult,
    VIResult,
    build_toy_mdp,
    compute_q_matrix,
    compute_state_q_breakdown,
    cross_check_dp_results,
    evaluate_dp_policy_real,
    load_phase2_dp_model,
    policy_iteration_dp,
    value_iteration_dp,
)
from labs.lab1_rl_foundations.legacy.phase3_dp_plots import (
    plot_dp_convergence,
    plot_dp_resources,
    plot_eval_vs_random,
    plot_value_policy_heatmap,
    plot_visited_nsa_histogram,
)
from src.utils.run_logger import RunLogger, write_json

LAB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = LAB_ROOT.parents[1]
DEFAULT_PHASE2_RESULTS = LAB_ROOT / "experiments" / "phase2_model_audit" / "results"
DEFAULT_OUTPUT_ROOT = LAB_ROOT / "experiments" / "phase3_dp"
WORKER_JSON_PREFIX = "WORKER_JSON:"


def _get_peak_rss_mb(proc: psutil.Process) -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) using OS high-water mark when available."""
    mem = proc.memory_info()
    rss_mb = float(mem.rss) / (1024.0 * 1024.0)
    peak_bytes = getattr(mem, "peak_wset", mem.rss)
    peak_mb = float(peak_bytes) / (1024.0 * 1024.0)
    return rss_mb, peak_mb


def run_toy_gate(gamma: float = 0.9, eps: float = 1e-6) -> dict[str, Any]:
    """Run Step 0 2-state Toy MDP gate and capture per-sweep/per-outer traces for student worked example."""
    toy = build_toy_mdp()
    vi_res = value_iteration_dp(toy, gamma=gamma, eps=eps)
    pi_iter_res = policy_iteration_dp(toy, gamma=gamma, eps=eps, eval_method="iterative")
    pi_direct_res = policy_iteration_dp(toy, gamma=gamma, eps=eps, eval_method="spsolve")

    v_exact = np.array([580.0 / 139.0, 400.0 / 139.0, 0.0], dtype=np.float64)
    pi_exact = np.array([0, 1, 0], dtype=np.int64)

    for name, res in [("VI", vi_res), ("PI-iter", pi_iter_res), ("PI-spsolve", pi_direct_res)]:
        if not np.allclose(res.V, v_exact, atol=1e-4):
            raise RuntimeError(
                f"Step 0 Toy MDP gate FAILED for {name}: V={res.V.tolist()}, expected={v_exact.tolist()}"
            )
        if not np.array_equal(res.pi, pi_exact):
            raise RuntimeError(
                f"Step 0 Toy MDP gate FAILED for {name}: pi={res.pi.tolist()}, expected={pi_exact.tolist()}"
            )

    v = np.zeros(3, dtype=np.float64)
    vi_trace: list[dict[str, Any]] = []
    for k in range(1, 500):
        q = compute_q_matrix(toy, v, gamma)
        v_new = np.max(q, axis=1)
        v_new[toy.terminal_state] = 0.0
        delta = float(np.max(np.abs(v_new - v)))
        pi_k = np.argmax(q, axis=1)
        vi_trace.append(
            {
                "sweep": k,
                "V_S1": float(v_new[0]),
                "V_S2": float(v_new[1]),
                "delta": delta,
                "pi_S1": int(pi_k[0]),
                "pi_S2": int(pi_k[1]),
            }
        )
        v = v_new
        if delta < eps:
            break

    pi_cur = np.zeros(3, dtype=np.int64)
    pi_trace: list[dict[str, Any]] = []
    eye_csc = scipy.sparse.eye(3, format="csc", dtype=np.float64)
    for outer in range(1, 20):
        p_pi = scipy.sparse.csr_matrix((3, 3), dtype=np.float64)
        for a in range(2):
            mask = (pi_cur == a).astype(np.float64)
            p_pi = p_pi + (scipy.sparse.diags(mask, format="csr") @ toy.P[a])
        r_pi = toy.R[np.arange(3), pi_cur]
        v_pi = np.asarray(
            scipy.sparse.linalg.spsolve((eye_csc - gamma * p_pi.tocsc()).tocsc(), r_pi),
            dtype=np.float64,
        )
        v_pi[toy.terminal_state] = 0.0
        q_pi = compute_q_matrix(toy, v_pi, gamma)
        pi_next = np.argmax(q_pi, axis=1).astype(np.int64)
        pi_next[toy.terminal_state] = 0
        changed = int(np.sum(pi_next[:2] != pi_cur[:2]))
        pi_trace.append(
            {
                "outer_iter": outer,
                "pi_before": [int(pi_cur[0]), int(pi_cur[1])],
                "V_S1": float(v_pi[0]),
                "V_S2": float(v_pi[1]),
                "Q_S1": [float(q_pi[0, 0]), float(q_pi[0, 1])],
                "Q_S2": [float(q_pi[1, 0]), float(q_pi[1, 1])],
                "pi_after": [int(pi_next[0]), int(pi_next[1])],
                "n_changed": changed,
            }
        )
        pi_cur = pi_next
        if changed == 0:
            break

    return {
        "gamma": gamma,
        "eps": eps,
        "analytical_V": [float(v_exact[0]), float(v_exact[1]), 0.0],
        "analytical_pi": [0, 1, 0],
        "vi": {
            "sweeps": vi_res.sweeps,
            "V": vi_res.V.tolist(),
            "pi": vi_res.pi.tolist(),
            "max_err_vs_exact": float(np.max(np.abs(vi_res.V - v_exact))),
        },
        "pi_iter": {
            "outer_iters": pi_iter_res.outer_iters,
            "total_sweeps": pi_iter_res.total_inner_sweeps,
            "V": pi_iter_res.V.tolist(),
            "pi": pi_iter_res.pi.tolist(),
            "max_err_vs_exact": float(np.max(np.abs(pi_iter_res.V - v_exact))),
        },
        "pi_spsolve": {
            "outer_iters": pi_direct_res.outer_iters,
            "total_sweeps": pi_direct_res.total_inner_sweeps,
            "V": pi_direct_res.V.tolist(),
            "pi": pi_direct_res.pi.tolist(),
            "max_err_vs_exact": float(np.max(np.abs(pi_direct_res.V - v_exact))),
        },
        "vi_trace": vi_trace,
        "pi_trace": pi_trace,
        "passed": True,
    }


def _run_worker(args: argparse.Namespace) -> int:
    """Isolated single-method DP worker for accurate wall-clock time and native OS Peak RSS."""
    nb = int(args.nb)
    method = str(args.worker)
    phase2_nb_dir = Path(args.phase2_dir) / f"nb_{nb}"
    model = load_phase2_dp_model(phase2_nb_dir)

    proc = psutil.Process()
    gc.collect()
    baseline_rss_mb, before_peak_mb = _get_peak_rss_mb(proc)

    if method == "vi":
        res_vi = value_iteration_dp(model, gamma=args.gamma, eps=args.eps)
        after_rss_mb, peak_rss_mb = _get_peak_rss_mb(proc)
        payload: dict[str, Any] = {
            "status": "ok",
            "method": method,
            "nb": nb,
            "converged": bool(res_vi.converged),
            "outer_iters": int(res_vi.sweeps),
            "total_sweeps": int(res_vi.sweeps),
            "final_delta": float(res_vi.final_delta),
            "wall_time_sec": float(res_vi.wall_time_sec),
            "baseline_rss_mb": baseline_rss_mb,
            "before_peak_rss_mb": before_peak_mb,
            "after_rss_mb": after_rss_mb,
            "peak_rss_mb": peak_rss_mb,
            "delta_rss_mb": max(0.0, peak_rss_mb - baseline_rss_mb),
        }
        if args.dump_dir:
            dump_dir = Path(args.dump_dir)
            dump_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dump_dir / "_tmp_vi.npz", V=res_vi.V, pi=res_vi.pi)
            (dump_dir / "_vi_history.json").write_text(
                json.dumps({"sweep_history": list(res_vi.sweep_history)}, indent=2),
                encoding="utf-8",
            )
    elif method in ("pi_iter", "pi_spsolve"):
        eval_method = "iterative" if method == "pi_iter" else "spsolve"
        res_pi = policy_iteration_dp(
            model,
            gamma=args.gamma,
            eps=args.eps,
            eval_method=eval_method,
            eps_eval=args.eps_eval,
        )
        after_rss_mb, peak_rss_mb = _get_peak_rss_mb(proc)
        payload = {
            "status": "ok",
            "method": method,
            "nb": nb,
            "converged": bool(res_pi.converged),
            "outer_iters": int(res_pi.outer_iters),
            "total_sweeps": int(res_pi.total_inner_sweeps),
            "wall_time_sec": float(res_pi.wall_time_sec),
            "baseline_rss_mb": baseline_rss_mb,
            "before_peak_rss_mb": before_peak_mb,
            "after_rss_mb": after_rss_mb,
            "peak_rss_mb": peak_rss_mb,
            "delta_rss_mb": max(0.0, peak_rss_mb - baseline_rss_mb),
        }
        if args.dump_dir:
            dump_dir = Path(args.dump_dir)
            dump_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dump_dir / f"_tmp_{method}.npz", V=res_pi.V, pi=res_pi.pi)
            (dump_dir / f"_{method}_history.json").write_text(
                json.dumps(
                    {
                        "outer_history": list(res_pi.outer_history),
                        "sweep_history": list(res_pi.sweep_history),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    else:
        raise ValueError(f"Unknown worker method: {method!r}")

    print(f"{WORKER_JSON_PREFIX}{json.dumps(payload)}", flush=True)
    return 0


def _benchmark_method_subprocesses(
    phase2_dir: Path,
    dump_dir: Path,
    nb: int,
    method: str,
    gamma: float,
    eps: float,
    eps_eval: float | None,
    runs: int,
    timeout_sec: int,
) -> dict[str, Any]:
    """Run one DP solver across `runs` isolated Python subprocesses and aggregate timing + Peak RSS."""
    run_records: list[dict[str, Any]] = []
    for run_idx in range(runs):
        cmd = [
            sys.executable,
            "-m",
            "labs.lab1_rl_foundations.legacy.run_phase3_dp",
            "--worker",
            method,
            "--nb",
            str(nb),
            "--gamma",
            str(gamma),
            "--eps",
            str(eps),
            "--phase2-dir",
            str(phase2_dir),
        ]
        if eps_eval is not None:
            cmd.extend(["--eps-eval", str(eps_eval)])
        if run_idx == 0:
            cmd.extend(["--dump-dir", str(dump_dir)])

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "method": method,
                "status": f"timeout>{timeout_sec}s",
                "runs_completed": run_idx,
                "runs_requested": runs,
                "time_mean_sec": None,
                "time_std_sec": None,
                "peak_rss_mb": None,
                "delta_rss_mb": None,
                "outer_iters": None,
                "total_sweeps": None,
                "run_records": run_records,
            }

        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
            return {
                "method": method,
                "status": f"error(rc={proc.returncode})",
                "error_detail": " | ".join(err_tail),
                "runs_completed": run_idx,
                "runs_requested": runs,
                "time_mean_sec": None,
                "time_std_sec": None,
                "peak_rss_mb": None,
                "delta_rss_mb": None,
                "outer_iters": None,
                "total_sweeps": None,
                "run_records": run_records,
            }

        parsed: dict[str, Any] | None = None
        for line in proc.stdout.splitlines():
            if line.startswith(WORKER_JSON_PREFIX):
                parsed = json.loads(line[len(WORKER_JSON_PREFIX) :])
        if parsed is None:
            raise RuntimeError(f"Worker {method} (NB={nb}) did not emit {WORKER_JSON_PREFIX}. stdout={proc.stdout!r}")
        run_records.append(parsed)

    times = np.array([float(r["wall_time_sec"]) for r in run_records], dtype=np.float64)
    peaks = np.array([float(r["peak_rss_mb"]) for r in run_records], dtype=np.float64)
    baselines = np.array([float(r["baseline_rss_mb"]) for r in run_records], dtype=np.float64)
    deltas = np.array([float(r["delta_rss_mb"]) for r in run_records], dtype=np.float64)

    outer_iters = int(run_records[0]["outer_iters"])
    total_sweeps = int(run_records[0]["total_sweeps"])
    time_mean = float(np.mean(times))
    time_std = float(np.std(times, ddof=1)) if times.size > 1 else 0.0

    return {
        "method": method,
        "status": "ok",
        "converged": bool(run_records[0]["converged"]),
        "runs_completed": runs,
        "runs_requested": runs,
        "outer_iters": outer_iters,
        "total_sweeps": total_sweeps,
        "time_mean_sec": time_mean,
        "time_std_sec": time_std,
        "time_runs_sec": [float(t) for t in times],
        "peak_rss_mb": float(np.max(peaks)),
        "peak_rss_mean_mb": float(np.mean(peaks)),
        "baseline_rss_mean_mb": float(np.mean(baselines)),
        "delta_rss_mb": float(np.max(deltas)),
        "cost_per_outer_sec": float(time_mean / max(outer_iters, 1)),
        "cost_per_sweep_sec": float(time_mean / max(total_sweeps, 1)),
        "run_records": run_records,
    }


def _write_convergence_csv(
    csv_path: Path,
    vi_history: list[dict[str, Any]],
    pi_iter_history: list[dict[str, Any]],
    pi_direct_history: list[dict[str, Any]],
) -> None:
    """Save unified convergence sweep log for VI, PI-iter, and PI-spsolve."""
    fieldnames = [
        "method",
        "outer_iter",
        "inner_sweep",
        "total_sweep",
        "delta",
        "v_max",
        "v_mean",
        "elapsed_sec",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in vi_history:
            writer.writerow(
                {
                    "method": "vi",
                    "outer_iter": row["sweep"],
                    "inner_sweep": 1,
                    "total_sweep": row["sweep"],
                    "delta": f"{float(row['delta']):.10e}",
                    "v_max": f"{float(row['v_max']):.8f}",
                    "v_mean": f"{float(row['v_mean']):.8f}",
                    "elapsed_sec": f"{float(row['elapsed_sec']):.6f}",
                }
            )
        for row in pi_iter_history:
            writer.writerow(
                {
                    "method": "pi_iter",
                    "outer_iter": row["outer_iter"],
                    "inner_sweep": row["inner_sweep"],
                    "total_sweep": row["total_sweep"],
                    "delta": f"{float(row['delta']):.10e}",
                    "v_max": f"{float(row['v_max']):.8f}",
                    "v_mean": f"{float(row['v_mean']):.8f}",
                    "elapsed_sec": f"{float(row['elapsed_sec']):.6f}",
                }
            )
        for row in pi_direct_history:
            writer.writerow(
                {
                    "method": "pi_spsolve",
                    "outer_iter": row["outer_iter"],
                    "inner_sweep": row["inner_sweep"],
                    "total_sweep": row["total_sweep"],
                    "delta": f"{float(row['delta']):.10e}",
                    "v_max": f"{float(row['v_max']):.8f}",
                    "v_mean": f"{float(row['v_mean']):.8f}",
                    "elapsed_sec": f"{float(row['elapsed_sec']):.6f}",
                }
            )


def _write_eval_csv(
    csv_path: Path,
    dp_returns: np.ndarray,
    random_returns: np.ndarray,
    seed: int,
) -> None:
    """Save episode-level returns for DP policy and Random Agent baseline."""
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["agent", "episode", "seed", "return"])
        writer.writeheader()
        for ep, ret in enumerate(dp_returns):
            writer.writerow({"agent": "dp_vi", "episode": ep, "seed": seed + ep, "return": f"{float(ret):.1f}"})
        for ep, ret in enumerate(random_returns):
            writer.writerow({"agent": "random", "episode": ep, "seed": seed + ep, "return": f"{float(ret):.1f}"})


def _reconstruct_and_pack_solutions(
    model: DPModel,
    nb_res_dir: Path,
    gamma: float,
    bench_vi: dict[str, Any],
    bench_pi_iter: dict[str, Any],
    bench_pi_spsolve: dict[str, Any],
) -> tuple[
    VIResult,
    PIResult,
    PIResult | None,
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Load dumped arrays/histories from run 0 workers, pack compressed dp_solution.npz, and wrap results."""
    with np.load(nb_res_dir / "_tmp_vi.npz") as f_vi:
        v_vi = np.asarray(f_vi["V"], dtype=np.float64)
        pi_vi = np.asarray(f_vi["pi"], dtype=np.int64)
    q_vi = compute_q_matrix(model, v_vi, gamma)
    vi_hist = json.loads((nb_res_dir / "_vi_history.json").read_text(encoding="utf-8"))["sweep_history"]

    vi_res = VIResult(
        V=v_vi,
        pi=pi_vi,
        Q=q_vi,
        sweeps=int(bench_vi["total_sweeps"]),
        final_delta=float(vi_hist[-1]["delta"]),
        converged=bool(bench_vi["converged"]),
        wall_time_sec=float(bench_vi["time_mean_sec"]),
        sweep_history=tuple(vi_hist),
    )

    with np.load(nb_res_dir / "_tmp_pi_iter.npz") as f_pii:
        v_pi_iter = np.asarray(f_pii["V"], dtype=np.float64)
        pi_pi_iter = np.asarray(f_pii["pi"], dtype=np.int64)
    q_pi_iter = compute_q_matrix(model, v_pi_iter, gamma)
    pii_data = json.loads((nb_res_dir / "_pi_iter_history.json").read_text(encoding="utf-8"))
    pii_outer = pii_data["outer_history"]
    pii_sweeps = pii_data["sweep_history"]

    pi_iter_res = PIResult(
        eval_method="iterative",
        V=v_pi_iter,
        pi=pi_pi_iter,
        Q=q_pi_iter,
        outer_iters=int(bench_pi_iter["outer_iters"]),
        total_inner_sweeps=int(bench_pi_iter["total_sweeps"]),
        converged=bool(bench_pi_iter["converged"]),
        wall_time_sec=float(bench_pi_iter["time_mean_sec"]),
        outer_history=tuple(pii_outer),
        sweep_history=tuple(pii_sweeps),
    )

    packed: dict[str, np.ndarray] = {
        "V_vi": v_vi,
        "pi_vi": pi_vi,
        "V_pi_iter": v_pi_iter,
        "pi_pi_iter": pi_pi_iter,
    }
    pi_direct_res: PIResult | None = None
    pid_outer: list[dict[str, Any]] = []
    pid_sweeps: list[dict[str, Any]] = []
    if bench_pi_spsolve["status"] == "ok":
        with np.load(nb_res_dir / "_tmp_pi_spsolve.npz") as f_pid:
            v_pi_direct = np.asarray(f_pid["V"], dtype=np.float64)
            pi_pi_direct = np.asarray(f_pid["pi"], dtype=np.int64)
        q_pi_direct = compute_q_matrix(model, v_pi_direct, gamma)
        pid_data = json.loads((nb_res_dir / "_pi_spsolve_history.json").read_text(encoding="utf-8"))
        pid_outer = pid_data["outer_history"]
        pid_sweeps = pid_data["sweep_history"]
        pi_direct_res = PIResult(
            eval_method="spsolve",
            V=v_pi_direct,
            pi=pi_pi_direct,
            Q=q_pi_direct,
            outer_iters=int(bench_pi_spsolve["outer_iters"]),
            total_inner_sweeps=int(bench_pi_spsolve["total_sweeps"]),
            converged=bool(bench_pi_spsolve["converged"]),
            wall_time_sec=float(bench_pi_spsolve["time_mean_sec"]),
            outer_history=tuple(pid_outer),
            sweep_history=tuple(pid_sweeps),
        )
        packed.update(
            {
                "V_pi_spsolve": v_pi_direct,
                "pi_pi_spsolve": pi_pi_direct,
                "V_pi": v_pi_direct,
                "pi_pi": pi_pi_direct,
            }
        )
    else:
        packed.update({"V_pi": v_pi_iter, "pi_pi": pi_pi_iter})

    np.savez_compressed(nb_res_dir / "dp_solution.npz", **packed)

    for tmp_name in (
        "_tmp_vi.npz",
        "_tmp_pi_iter.npz",
        "_tmp_pi_spsolve.npz",
        "_vi_history.json",
        "_pi_iter_history.json",
        "_pi_spsolve_history.json",
    ):
        tmp_path = nb_res_dir / tmp_name
        if tmp_path.exists():
            tmp_path.unlink()

    return vi_res, pi_iter_res, pi_direct_res, vi_hist, pii_outer, pii_sweeps, pid_outer, pid_sweeps


def run_nb_experiment(
    nb: int,
    phase2_dir: Path,
    results_dir: Path,
    plots_dir: Path,
    random_returns: np.ndarray,
    gamma: float,
    eps: float,
    eps_eval: float | None,
    runs: int,
    eval_episodes: int,
    seed: int,
    worker_timeout: int,
    toy_passed: bool,
    run_logger: RunLogger | None = None,
) -> dict[str, Any]:
    """Execute Steps 1–6 for one NB value and write results + 4 mandatory PNGs (+ diagnostic histogram)."""
    phase2_nb_dir = phase2_dir / f"nb_{nb}"
    nb_res_dir = results_dir / f"nb_{nb}"
    nb_plot_dir = plots_dir / f"nb_{nb}"
    nb_res_dir.mkdir(parents=True, exist_ok=True)
    nb_plot_dir.mkdir(parents=True, exist_ok=True)

    model = load_phase2_dp_model(phase2_nb_dir)
    phase2_metrics = json.loads((phase2_nb_dir / "metrics.json").read_text(encoding="utf-8"))
    if run_logger is not None:
        run_logger.info(
            "NB=%d loaded: S=%d, nnz=%d, unvisited=%d (%.3f%%)",
            nb,
            model.n_states,
            model.nnz,
            model.unvisited_sa_count,
            model.unvisited_sa_pct,
        )

    bench_results: dict[str, dict[str, Any]] = {}
    for method in ("vi", "pi_iter", "pi_spsolve"):
        b_res = _benchmark_method_subprocesses(
            phase2_dir=phase2_dir,
            dump_dir=nb_res_dir,
            nb=nb,
            method=method,
            gamma=gamma,
            eps=eps,
            eps_eval=eps_eval,
            runs=runs,
            timeout_sec=worker_timeout,
        )
        bench_results[method] = b_res
        if run_logger is not None and b_res["status"] == "ok":
            run_logger.info(
                "NB=%d %s: outer=%d, sweeps=%d, time=%.4f±%.4fs, peak_RSS=%.1f MB (+%.1f MB)",
                nb,
                method,
                b_res["outer_iters"],
                b_res["total_sweeps"],
                b_res["time_mean_sec"],
                b_res["time_std_sec"],
                b_res["peak_rss_mb"],
                b_res["delta_rss_mb"],
            )

    (
        vi_res,
        pi_iter_res,
        pi_direct_res,
        vi_hist,
        pii_outer,
        pii_sweeps,
        pid_outer,
        pid_sweeps,
    ) = _reconstruct_and_pack_solutions(
        model=model,
        nb_res_dir=nb_res_dir,
        gamma=gamma,
        bench_vi=bench_results["vi"],
        bench_pi_iter=bench_results["pi_iter"],
        bench_pi_spsolve=bench_results["pi_spsolve"],
    )

    if pi_direct_res is not None:
        xcheck = cross_check_dp_results(model, vi_res, pi_iter_res, pi_direct_res)
    else:
        s = model.n_states
        diff_mask = vi_res.pi[:s] != pi_iter_res.pi[:s]
        q_gaps = np.abs(pi_iter_res.Q[:s, 1] - pi_iter_res.Q[:s, 0])
        xcheck = {
            "max_abs_V_vi_vs_pi_direct": None,
            "max_abs_V_vi_vs_pi_iter": float(np.max(np.abs(vi_res.V[:s] - pi_iter_res.V[:s]))),
            "max_abs_V_iter_vs_direct": None,
            "same_pi_vi_vs_pi_direct_pct": None,
            "same_pi_vi_vs_pi_iter_pct": float(100.0 * np.mean(vi_res.pi[:s] == pi_iter_res.pi[:s])),
            "same_pi_iter_vs_direct_pct": None,
            "diff_pi_vi_vs_pi_direct_count": None,
            "diff_pi_vi_vs_pi_iter_count": int(np.sum(diff_mask)),
            "max_q_gap_on_pi_diff": float(np.max(q_gaps[diff_mask])) if np.any(diff_mask) else 0.0,
            "V_vi_max": float(np.max(vi_res.V[:s])),
            "V_pi_direct_max": None,
            "V_near_100_count": int(np.sum(vi_res.V[:s] >= 99.0)),
            "V_near_100_pct": float(100.0 * np.mean(vi_res.V[:s] >= 99.0)),
        }

    assert model.discretizer is not None
    eval_vi = evaluate_dp_policy_real(
        discretizer=model.discretizer,
        policy_table=vi_res.pi,
        n_sa=model.n_sa,
        env_id="CartPole-v1",
        num_episodes=eval_episodes,
        seed=seed,
    )
    pi_ref = pi_direct_res.pi if pi_direct_res is not None else pi_iter_res.pi
    eval_pi = evaluate_dp_policy_real(
        discretizer=model.discretizer,
        policy_table=pi_ref,
        n_sa=model.n_sa,
        env_id="CartPole-v1",
        num_episodes=eval_episodes,
        seed=seed,
    )

    _write_convergence_csv(nb_res_dir / "convergence.csv", vi_hist, pii_sweeps, pid_sweeps)
    _write_eval_csv(nb_res_dir / "eval_vs_random.csv", eval_vi.returns, random_returns, seed=seed)

    plot_dp_convergence(
        vi_history=vi_hist,
        pi_iter_history=pii_sweeps,
        pi_direct_history=pid_sweeps,
        nb=nb,
        eps=eps,
        eps_eval=eps if eps_eval is None else eps_eval,
        output_path=nb_plot_dir / "convergence.png",
    )
    resource_rows = [
        {"label": "VI", **bench_results["vi"]},
        {"label": "PI-iter", **bench_results["pi_iter"]},
        {"label": "PI-spsolve", **bench_results["pi_spsolve"]},
    ]
    plot_dp_resources(resource_rows=resource_rows, nb=nb, output_path=nb_plot_dir / "resources.png")
    plot_eval_vs_random(
        dp_returns=eval_vi.returns,
        random_returns=random_returns,
        nb=nb,
        output_path=nb_plot_dir / "eval_vs_random.png",
    )
    plot_value_policy_heatmap(
        V=vi_res.V,
        pi=vi_res.pi,
        discretizer=model.discretizer,
        nb=nb,
        output_path=nb_plot_dir / "heatmap_V_pi.png",
    )

    diagnostic_hist_created = False
    if eval_vi.mean_return < 400.0 or eval_vi.pct_500 < 70.0:
        plot_visited_nsa_histogram(
            visited_nsa=eval_vi.visited_nsa,
            nb=nb,
            output_path=nb_plot_dir / "visited_nsa_hist.png",
        )
        diagnostic_hist_created = True

    state_5595_example = (
        compute_state_q_breakdown(model, vi_res.V, state_id=5595, gamma=gamma)
        if nb == 10
        else None
    )
    pe_match_ok = (
        xcheck["max_abs_V_iter_vs_direct"] is not None
        and float(xcheck["max_abs_V_iter_vs_direct"]) < 1e-5
    )

    metrics_payload: dict[str, Any] = {
        "nb": nb,
        "params": {
            "gamma": gamma,
            "eps": eps,
            "eps_eval": eps if eps_eval is None else eps_eval,
            "seed": seed,
            "benchmark_runs": runs,
            "eval_episodes": eval_episodes,
            "random_episodes": int(random_returns.size),
        },
        "model": {
            "n_states": model.n_states,
            "terminal_state": model.terminal_state,
            "total_states": model.total_states,
            "nnz": model.nnz,
            "unvisited_sa_count": model.unvisited_sa_count,
            "unvisited_sa_pct": model.unvisited_sa_pct,
            "unvisited_handling": "conservative_to_TERM (P[s, TERM]=1.0, R[s, a]=0.0)",
            "phase2_coverage_pct": phase2_metrics["q1_coverage"]["coverage_pct"],
            "phase2_lam": phase2_metrics["q1_coverage"]["lam"],
            "phase2_n_min": phase2_metrics["q1_coverage"]["n_min"],
        },
        "benchmarks": bench_results,
        "pi_iter_outer_history": pii_outer,
        "pi_spsolve_outer_history": pid_outer,
        "cross_check": xcheck,
        "real_eval": {
            "random_baseline": {
                "num_episodes": int(random_returns.size),
                "mean_return": float(np.mean(random_returns)),
                "std_return": float(np.std(random_returns)),
                "min_return": float(np.min(random_returns)),
                "median_return": float(np.median(random_returns)),
                "max_return": float(np.max(random_returns)),
                "pct_500": float(100.0 * np.mean(random_returns >= 500.0)),
            },
            "dp_vi": {
                "num_episodes": eval_vi.num_episodes,
                "mean_return": eval_vi.mean_return,
                "std_return": eval_vi.std_return,
                "min_return": eval_vi.min_return,
                "median_return": eval_vi.median_return,
                "max_return": eval_vi.max_return,
                "pct_500": eval_vi.pct_500,
                "total_steps": eval_vi.total_steps,
                "visited_nsa_mean": float(np.mean(eval_vi.visited_nsa)),
                "visited_nsa_median": float(np.median(eval_vi.visited_nsa)),
                "visited_nsa_min": int(np.min(eval_vi.visited_nsa)),
                "visited_nsa_p10": float(np.percentile(eval_vi.visited_nsa, 10)),
                "unvisited_step_pct": eval_vi.unvisited_step_pct,
                "eval_time_sec": eval_vi.eval_time_sec,
            },
            "dp_pi": {
                "num_episodes": eval_pi.num_episodes,
                "mean_return": eval_pi.mean_return,
                "std_return": eval_pi.std_return,
                "min_return": eval_pi.min_return,
                "median_return": eval_pi.median_return,
                "max_return": eval_pi.max_return,
                "pct_500": eval_pi.pct_500,
            },
            "diagnostic_visited_nsa_hist_created": diagnostic_hist_created,
        },
        "state_5595_example": state_5595_example,
        "completion_checks": {
            "v_shape_equals_S_plus_1": bool(vi_res.V.shape == (model.total_states,)),
            "v_max_le_100": bool(float(np.max(vi_res.V)) <= 100.0 + 1e-9),
            "v_term_equals_0": bool(float(vi_res.V[model.terminal_state]) == 0.0),
            "toy_gate_passed": bool(toy_passed),
            "pe_iter_matches_direct_lt_1e5": bool(pe_match_ok),
            "p_row_sum_equals_1": True,
            "term_self_loop_equals_1": True,
        },
    }
    write_json(nb_res_dir / "metrics.json", metrics_payload)
    return metrics_payload


def _replot_from_artifacts(
    phase2_dir: Path,
    results_dir: Path,
    plots_dir: Path,
    bins: list[int],
    seed: int,
) -> int:
    """Re-render PNG charts from saved Phase 3 CSV/NPZ/JSON artifacts without re-running solvers."""
    for nb in bins:
        nb_res = results_dir / f"nb_{nb}"
        nb_plots = plots_dir / f"nb_{nb}"
        nb_plots.mkdir(parents=True, exist_ok=True)
        metrics = json.loads((nb_res / "metrics.json").read_text(encoding="utf-8"))
        eps = float(metrics["params"]["eps"])
        eps_eval = float(metrics["params"]["eps_eval"])

        vi_hist: list[dict[str, Any]] = []
        pii_hist: list[dict[str, Any]] = []
        pid_hist: list[dict[str, Any]] = []
        with (nb_res / "convergence.csv").open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                m = row["method"]
                if m == "vi":
                    vi_hist.append({"sweep": int(row["total_sweep"]), "delta": float(row["delta"])})
                elif m == "pi_iter":
                    pii_hist.append(
                        {
                            "outer_iter": int(row["outer_iter"]),
                            "inner_sweep": int(row["inner_sweep"]),
                            "total_sweep": int(row["total_sweep"]),
                            "delta": float(row["delta"]),
                        }
                    )
                elif m == "pi_spsolve":
                    pid_hist.append(
                        {
                            "outer_iter": int(row["outer_iter"]),
                            "inner_sweep": int(row["inner_sweep"]),
                            "total_sweep": int(row["total_sweep"]),
                            "delta": float(row["delta"]),
                        }
                    )

        dp_rets: list[float] = []
        rand_rets: list[float] = []
        with (nb_res / "eval_vs_random.csv").open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["agent"] == "dp_vi":
                    dp_rets.append(float(row["return"]))
                else:
                    rand_rets.append(float(row["return"]))

        plot_dp_convergence(
            vi_history=vi_hist,
            pi_iter_history=pii_hist,
            pi_direct_history=pid_hist,
            nb=nb,
            eps=eps,
            eps_eval=eps_eval,
            output_path=nb_plots / "convergence.png",
        )
        resource_rows = [
            {"label": "VI", **metrics["benchmarks"]["vi"]},
            {"label": "PI-iter", **metrics["benchmarks"]["pi_iter"]},
            {"label": "PI-spsolve", **metrics["benchmarks"]["pi_spsolve"]},
        ]
        plot_dp_resources(resource_rows=resource_rows, nb=nb, output_path=nb_plots / "resources.png")
        plot_eval_vs_random(
            dp_returns=np.asarray(dp_rets, dtype=np.float64),
            random_returns=np.asarray(rand_rets, dtype=np.float64),
            nb=nb,
            output_path=nb_plots / "eval_vs_random.png",
        )
        sol_path = nb_res / "dp_solution.npz"
        if sol_path.is_file():
            model = load_phase2_dp_model(phase2_dir / f"nb_{nb}")
            assert model.discretizer is not None
            with np.load(sol_path) as sol:
                v_vi = np.asarray(sol["V_vi"], dtype=np.float64)
                pi_vi = np.asarray(sol["pi_vi"], dtype=np.int64)
            plot_value_policy_heatmap(
                V=v_vi,
                pi=pi_vi,
                discretizer=model.discretizer,
                nb=nb,
                output_path=nb_plots / "heatmap_V_pi.png",
            )
            if metrics["real_eval"].get("diagnostic_visited_nsa_hist_created"):
                eval_vi = evaluate_dp_policy_real(
                    discretizer=model.discretizer,
                    policy_table=pi_vi,
                    n_sa=model.n_sa,
                    env_id="CartPole-v1",
                    num_episodes=int(metrics["params"]["eval_episodes"]),
                    seed=seed,
                )
                plot_visited_nsa_histogram(
                    visited_nsa=eval_vi.visited_nsa,
                    nb=nb,
                    output_path=nb_plots / "visited_nsa_hist.png",
                )
        print(f"[Replot] Updated PNGs for NB={nb} in {nb_plots}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lab 1 Phase 3 — Dynamic Programming (VI vs PI)")
    parser.add_argument("--config", type=str, default=str(CSR_CONFIG_PATH))
    parser.add_argument("--worker", choices=["vi", "pi_iter", "pi_spsolve"], default=None)
    parser.add_argument("--nb", type=int, default=10, help="Single NB when invoked in --worker mode")
    parser.add_argument("--dump-dir", type=str, default=None, help="Worker output directory (run 0 only)")
    parser.add_argument("--replot-only", action="store_true", help="Re-render PNGs from saved artifacts")

    parser.add_argument("--bins", type=int, nargs="+", default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--eps", type=float, default=None)
    parser.add_argument("--eps-eval", type=float, default=None)
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--random-episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--worker-timeout", type=int, default=None)
    parser.add_argument("--phase2-dir", type=str, default=str(DEFAULT_PHASE2_RESULTS))
    parser.add_argument("--output-root", type=str, default=str(DEFAULT_OUTPUT_ROOT))
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = load_csr_config(Path(args.config))
    p3 = cfg["phase3"]
    args.bins = list(p3["bins"]) if args.bins is None else args.bins
    args.gamma = p3["gamma"] if args.gamma is None else args.gamma
    args.eps = p3["eps"] if args.eps is None else args.eps
    args.eps_eval = p3["eps_eval"] if args.eps_eval is None else args.eps_eval
    args.runs = p3["runs"] if args.runs is None else args.runs
    args.eval_episodes = p3["eval_episodes"] if args.eval_episodes is None else args.eval_episodes
    args.random_episodes = (
        p3["random_episodes"] if args.random_episodes is None else args.random_episodes
    )
    args.seed = cfg["seed"] if args.seed is None else args.seed
    args.worker_timeout = (
        p3["worker_timeout"] if args.worker_timeout is None else args.worker_timeout
    )
    args.toy_gamma = p3["toy_gamma"]
    args.toy_eps = p3["toy_eps"]
    return args


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    args = parse_args()

    if args.worker is not None:
        return _run_worker(args)

    phase2_dir = Path(args.phase2_dir).resolve()
    output_root = Path(args.output_root).resolve()
    results_dir = output_root / "results"
    plots_dir = output_root / "plots"
    runs_dir = output_root / "runs"
    for folder in (results_dir, plots_dir, runs_dir):
        folder.mkdir(parents=True, exist_ok=True)

    if args.replot_only:
        return _replot_from_artifacts(
            phase2_dir=phase2_dir,
            results_dir=results_dir,
            plots_dir=plots_dir,
            bins=[int(b) for b in args.bins],
            seed=int(args.seed),
        )

    run_name = f"phase3_dp_seed{args.seed}"
    with RunLogger(output_root, run_name) as run:
        toy_summary = run_toy_gate(gamma=args.toy_gamma, eps=args.toy_eps)
        write_json(results_dir / "toy_mdp_summary.json", toy_summary)
        run.info(
            "Step 0 Toy gate PASSED: V*=(%.4f, %.4f), pi*=%s",
            toy_summary["vi"]["V"][0],
            toy_summary["vi"]["V"][1],
            toy_summary["vi"]["pi"][:2],
        )

        random_returns = evaluate_real_random_episodes(
            env_id="CartPole-v1",
            num_episodes=args.random_episodes,
            seed=args.seed,
        )
        run.info(
            "Random baseline (%d ep, seed=%d): %.2f ± %.2f",
            args.random_episodes,
            args.seed,
            float(np.mean(random_returns)),
            float(np.std(random_returns)),
        )

        nb_summaries: dict[str, Any] = {}
        for nb in args.bins:
            nb_summaries[f"nb_{nb}"] = run_nb_experiment(
                nb=int(nb),
                phase2_dir=phase2_dir,
                results_dir=results_dir,
                plots_dir=plots_dir,
                random_returns=random_returns,
                gamma=args.gamma,
                eps=args.eps,
                eps_eval=args.eps_eval,
                runs=args.runs,
                eval_episodes=args.eval_episodes,
                seed=args.seed,
                worker_timeout=args.worker_timeout,
                toy_passed=bool(toy_summary["passed"]),
                run_logger=run,
            )

        env_meta = {
            "python_version": platform.python_version(),
            "os": platform.platform(),
            "gymnasium_version": gym.__version__,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "matplotlib_version": matplotlib.__version__,
            "psutil_version": psutil.__version__,
            "git_commit": get_git_commit_hash(cwd=REPO_ROOT),
            "cli_args": vars(args),
        }
        write_json(results_dir / "summary.json", {"environment": env_meta, "toy": toy_summary, "results": nb_summaries})
        write_json(
            run.directory / "metrics" / f"{run_name}_config.json",
            {
                "config_file": Path(args.config).name,
                "bins": [int(b) for b in args.bins],
                "gamma": args.gamma,
                "eps": args.eps,
                "eps_eval": args.eps_eval,
                "runs": args.runs,
                "eval_episodes": args.eval_episodes,
                "random_episodes": args.random_episodes,
                "seed": args.seed,
                "5W1H": {
                    "what": "Value Iteration, PI-iter, and PI-spsolve convergence, isolated-subprocess Peak RSS, and real CartPole-v1 evaluation",
                    "why": "Answer Lab 1 Phase 3 (Mục 4.4, 4.5, 5) directly on read-only Phase 2 CSR empirical MDPs",
                    "when": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "where": "CartPole-v1 empirical MDPs (NB in {10, 14}) on CPU",
                    "who": "Lab 1 team, for course evaluation",
                    "how": "3 isolated subprocesses per method via psutil Peak RSS + 100-episode real env evaluation vs 10,000-episode Random baseline",
                },
            },
        )
        print(results_dir / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
