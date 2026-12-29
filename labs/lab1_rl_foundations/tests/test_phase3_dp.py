"""Unit and artifact-integrity tests for Lab 1 Phase 3 CSR Dynamic Programming, HUD demos, and reports."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import re

import numpy as np
import pytest

from labs.lab1_rl_foundations.legacy.config import CSR_CONFIG_PATH, load_csr_config
from labs.lab1_rl_foundations.legacy.model_audit import (
    CARTPOLE_AUDIT_BOUNDS,
    StateDiscretizer,
    build_empirical_model_audit,
    generate_raw_cartpole_dataset,
    save_nb_audit_artifacts,
)
from labs.lab1_rl_foundations.legacy.phase3_dp_core import (
    build_toy_mdp,
    load_phase2_dp_model,
    policy_iteration_dp,
    validate_dp_model,
    value_iteration_dp,
)

LAB_ROOT = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_step0_toy_mdp_vi_and_pi_match_analytical_solution() -> None:
    model = build_toy_mdp()
    validate_dp_model(model)

    expected_v1 = 58.0 / 13.9
    expected_v2 = 1.0 + 0.45 * expected_v1
    expected_v = np.array([expected_v1, expected_v2, 0.0], dtype=np.float64)
    expected_pi = np.array([0, 1, 0], dtype=np.int64)

    vi = value_iteration_dp(model, gamma=0.9, eps=1e-9)
    pi_iter = policy_iteration_dp(model, gamma=0.9, eps=1e-9, eval_method="iterative")
    pi_direct = policy_iteration_dp(model, gamma=0.9, eps=1e-9, eval_method="spsolve")

    assert vi.converged
    assert pi_iter.converged
    assert pi_direct.converged

    for v_vec, pi_vec in ((vi.V, vi.pi), (pi_iter.V, pi_iter.pi), (pi_direct.V, pi_direct.pi)):
        assert v_vec.shape == (3,)
        assert float(v_vec[0]) == pytest.approx(4.17266187, abs=1e-4)
        assert float(v_vec[1]) == pytest.approx(2.87769784, abs=1e-4)
        assert float(v_vec[2]) == 0.0
        np.testing.assert_allclose(v_vec, expected_v, atol=1e-6)
        np.testing.assert_array_equal(pi_vec[:2], expected_pi[:2])

    assert float(np.max(np.abs(pi_iter.V - pi_direct.V))) < 1e-6
    assert float(np.max(np.abs(vi.V - pi_direct.V))) < 1e-6


def test_synthetic_phase2_to_phase3_model_invariants_and_unvisited(tmp_path: Path) -> None:
    """Self-contained CI test verifying row sums = 1, TERM self-loop, conservative unvisited, and DP parity."""
    ds = generate_raw_cartpole_dataset(n_samples=600, sampling="uniform", seed=42)
    disc = StateDiscretizer(bins=4, bounds=CARTPOLE_AUDIT_BOUNDS)
    audit = build_empirical_model_audit(disc, ds)
    nb_dir = tmp_path / "nb_4"
    save_nb_audit_artifacts(audit, {"discretization": {"nb": 4}}, nb_dir)

    model = load_phase2_dp_model(nb_dir)
    validate_dp_model(model)

    expected_s = 4**4
    assert model.n_states == expected_s
    assert model.terminal_state == expected_s
    assert model.total_states == expected_s + 1

    for a in range(2):
        p_mat = model.P[a]
        row_sums = np.asarray(p_mat.sum(axis=1)).ravel()
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-12)
        term_row = p_mat.getrow(expected_s)
        assert term_row.nnz == 1
        assert int(term_row.indices[0]) == expected_s
        assert float(term_row.data[0]) == pytest.approx(1.0, abs=1e-12)
        assert float(model.R[expected_s, a]) == 0.0

        unvisited = np.flatnonzero(model.n_sa[:, a] == 0)
        for s_u in unvisited[:20]:
            row = p_mat.getrow(int(s_u))
            assert row.nnz == 1
            assert int(row.indices[0]) == expected_s
            assert float(model.R[int(s_u), a]) == 0.0

    vi = value_iteration_dp(model, gamma=0.95, eps=1e-7)
    pi_iter = policy_iteration_dp(model, gamma=0.95, eps=1e-7, eval_method="iterative", eps_eval=1e-8)
    pi_direct = policy_iteration_dp(model, gamma=0.95, eps=1e-7, eval_method="spsolve")
    assert vi.converged and pi_iter.converged and pi_direct.converged
    assert float(np.max(np.abs(pi_iter.V - pi_direct.V))) < 1e-5
    assert float(vi.V[expected_s]) == 0.0


def test_phase2_local_models_invariants_when_present() -> None:
    """When local Phase 2 .npz counts exist, verify NB=10 and NB=14 DP invariants and 4D reshape parity."""
    p2_res = LAB_ROOT / "experiments" / "phase2_model_audit" / "results"
    if not (p2_res / "nb_10" / "counts_a0.npz").is_file():
        pytest.skip("Local gitignored Phase 2 .npz files not generated in this environment.")

    for nb in (10, 14):
        model = load_phase2_dp_model(p2_res / f"nb_{nb}")
        validate_dp_model(model)
        expected_s = nb**4
        assert model.n_states == expected_s
        assert model.terminal_state == expected_s

        if nb == 10:
            assert model.unvisited_sa_count == 0
        else:
            assert model.unvisited_sa_count == 110

        assert model.discretizer is not None
        mid = nb // 2
        grid = np.arange(expected_s, dtype=np.int64).reshape(nb, nb, nb, nb)
        for i_th in (0, mid, nb - 1):
            for i_om in (0, mid, nb - 1):
                flat_expected = int(np.ravel_multi_index((mid, mid, i_th, i_om), (nb, nb, nb, nb)))
                assert int(grid[mid, mid, i_th, i_om]) == flat_expected
                assert model.discretizer.decode(flat_expected) == (mid, mid, i_th, i_om)


def test_phase3_published_artifacts_and_completion_criteria() -> None:
    p3_root = LAB_ROOT / "experiments" / "phase3_dp"
    p3_res = p3_root / "results"
    p3_plots = p3_root / "plots"

    assert (p3_res / "toy_mdp_summary.json").is_file()
    assert (p3_res / "summary.json").is_file()
    assert (p3_res / "README.md").is_file()

    required_plots = [
        "convergence.png",
        "resources.png",
        "eval_vs_random.png",
        "heatmap_V_pi.png",
        "visited_nsa_hist.png",
    ]
    for nb in (10, 14):
        nb_res = p3_res / f"nb_{nb}"
        nb_plots = p3_plots / f"nb_{nb}"
        for fname in ("convergence.csv", "metrics.json", "eval_vs_random.csv"):
            assert (nb_res / fname).is_file(), f"Missing tracked artifact: {nb_res / fname}"
        for pname in required_plots:
            p_path = nb_plots / pname
            assert p_path.is_file(), f"Missing plot: {p_path}"
            assert p_path.read_bytes().startswith(PNG_MAGIC), f"Invalid PNG header: {p_path}"

        metrics = json.loads((nb_res / "metrics.json").read_text(encoding="utf-8"))
        for check_name, passed in metrics["completion_checks"].items():
            assert passed, f"NB={nb} completion check failed: {check_name}"

        if nb == 10:
            ex = metrics["state_5595_example"]
            assert ex["state_id"] == 5595
            assert ex["greedy_action"] == 1
            assert ex["actions"]["1"]["Q_sa"] > ex["actions"]["0"]["Q_sa"]

        sol_npz = nb_res / "dp_solution.npz"
        if sol_npz.is_file():
            expected_total = nb**4 + 1
            with np.load(sol_npz) as sol:
                v_vi = sol["V_vi"]
                v_pi_iter = sol["V_pi_iter"]
                v_pi_direct = sol["V_pi_spsolve"]
            assert v_vi.shape == (expected_total,)
            assert float(v_vi[-1]) == 0.0
            assert float(np.max(v_vi)) <= 100.0 + 1e-9
            assert float(np.max(np.abs(v_pi_iter - v_pi_direct))) < 1e-5


def test_hud_demos_import_cleanly_headless() -> None:
    for mod_name in (
        "labs.lab1_rl_foundations.legacy.demo_cartpole_hud",
        "labs.lab1_rl_foundations.legacy.demo_mountaincar_hud",
        "labs.lab1_rl_foundations.legacy.demo.demo_cartpole_hud_config_terminate",
        "labs.lab1_rl_foundations.legacy.demo.demo_mountain_car_hud_config_terminate",
        "labs.lab1_rl_foundations.legacy.demo.demo_cartpole_dp_inference",
    ):
        mod = importlib.import_module(mod_name)
        assert callable(getattr(mod, "main", None))


def test_demo_media_html_and_notebook_integrity() -> None:
    rb_root = LAB_ROOT / "experiments" / "random_baseline"
    for png_name in ("cartpole_hud_demo.png", "mountaincar_hud_demo.png"):
        p = rb_root / "plots" / png_name
        assert p.is_file()
        assert p.read_bytes().startswith(PNG_MAGIC)

    infographic_png = LAB_ROOT / "docs" / "infographic" / "DP_FLOW" / "mdp_dp_pipeline.png"
    assert infographic_png.is_file()
    assert infographic_png.read_bytes().startswith(PNG_MAGIC)

    mdp_result_png = LAB_ROOT / "docs" / "infographic" / "MDP_result" / "img.png"
    assert mdp_result_png.is_file()
    assert mdp_result_png.read_bytes().startswith(PNG_MAGIC)

    dp_output_png = LAB_ROOT / "docs" / "infographic" / "DP_OUTPUT" / "img.png"
    assert dp_output_png.is_file()
    assert dp_output_png.read_bytes().startswith(PNG_MAGIC)

    sample_output_png = LAB_ROOT / "docs" / "infographic" / "SAMPLE_OUTPUT" / "img.png"
    assert sample_output_png.is_file()
    assert sample_output_png.read_bytes().startswith(PNG_MAGIC)

    expected_videos = (
        "cart_poly_no_truncate.mp4",
        "cart_poly_truncate.mp4",
        "cartpole_config_terminate.mp4",
        "mountain_car_truncate.mp4",
        "mountain_car_config_terminate.mp4",
    )
    for mp4_name in expected_videos:
        v = rb_root / "media" / mp4_name
        assert v.is_file()
        assert v.stat().st_size > 100_000

    p3_videos = (
        "inference_3_algorithms.mp4",
        "win_at_500step.mp4",
        "over_500step_no_truncate.mp4",
    )
    for mp4_name in p3_videos:
        p3_video = LAB_ROOT / "experiments" / "phase3_dp" / "media" / mp4_name
        assert p3_video.is_file()
        assert p3_video.stat().st_size > 100_000

    for html_rel in ("presentation/FINAL_REPORT_SLIDE.html",):
        html_path = LAB_ROOT / "docs" / html_rel
        assert html_path.is_file()
        html_text = html_path.read_text(encoding="utf-8")
        assert "$" not in html_text
        for mp4_name in expected_videos:
            assert mp4_name in html_text
        for mp4_name in p3_videos:
            assert f"experiments/phase3_dp/media/{mp4_name}" in html_text
        assert "10,001" in html_text and "CSR" in html_text

    final_md = (LAB_ROOT / "docs" / "reports" / "FINAL_REPORT.md").read_text(encoding="utf-8")
    for mp4_name in expected_videos:
        assert mp4_name in final_md
    assert "../infographic/DP_FLOW/mdp_dp_pipeline.png" in final_md
    assert "../infographic/MDP_result/img.png" in final_md
    assert "../infographic/DP_OUTPUT/img.png" in final_md
    for mp4_name in p3_videos:
        assert f"../../experiments/phase3_dp/media/{mp4_name}" in final_md

    nb_path = LAB_ROOT / "notebooks" / "01_lab1_foundations_walkthrough.ipynb"
    assert nb_path.is_file()
    nb_raw = nb_path.read_text(encoding="utf-8")
    for mp4_name in expected_videos:
        assert mp4_name in nb_raw
    assert "../docs/infographic/DP_FLOW/mdp_dp_pipeline.png" in nb_raw
    assert "../docs/infographic/MDP_result/img.png" in nb_raw
    assert "../docs/infographic/DP_OUTPUT/img.png" in nb_raw
    for mp4_name in p3_videos:
        assert f"../experiments/phase3_dp/media/{mp4_name}" in nb_raw
    nb = json.loads(nb_raw)
    assert len(nb["cells"]) >= 8
    first_cell_text = "".join(nb["cells"][0]["source"])
    assert "## References & Consumed Artifacts" in first_cell_text
    for cell in nb["cells"]:
        for out in cell.get("outputs", []):
            assert out.get("output_type") != "error", f"Notebook execution error: {out}"

    nb2_path = LAB_ROOT / "notebooks" / "02_lab1_basic_concepts.ipynb"
    assert nb2_path.is_file()
    nb2 = json.loads(nb2_path.read_text(encoding="utf-8"))
    assert len(nb2["cells"]) >= 12
    assert "## References & Consumed Artifacts" in "".join(nb2["cells"][0]["source"])
    for cell in nb2["cells"]:
        for out in cell.get("outputs", []):
            assert out.get("output_type") != "error", f"Basic notebook execution error: {out}"


def test_lab1_reports_links_and_phase3_metric_parity() -> None:
    md_files = [
        LAB_ROOT / "README.md",
        LAB_ROOT / "src" / "README.md",
        LAB_ROOT / "docs" / "phases" / "PHASE1_REPORT.md",
        LAB_ROOT / "docs" / "phases" / "PHASE2_REPORT.md",
        LAB_ROOT / "docs" / "phases" / "PHASE3_REPORT.md",
        LAB_ROOT / "docs" / "QUESTIONS.md",
        LAB_ROOT / "docs" / "reports" / "FINAL_REPORT.md",
        LAB_ROOT / "docs" / "reports" / "ANALYSIS_ANSWERS.md",
        LAB_ROOT / "docs" / "presentation" / "SLIDE_CONTENT.md",
        LAB_ROOT / "docs" / "INPUT_OUTPUT.md",
        LAB_ROOT / "docs" / "LAB1_KNOWLEDGE.md",
        LAB_ROOT / "docs" / "RL_QA_NOTES.md",
        LAB_ROOT / "docs" / "SCRIPT_DATA_FLOW.md",
        LAB_ROOT / "docs" / "questions" / "README.md",
        LAB_ROOT / "docs" / "questions" / "PHASE1_QUESTIONS.md",
        LAB_ROOT / "docs" / "questions" / "PHASE2_QUESTIONS.md",
        LAB_ROOT / "docs" / "questions" / "PHASE3_QUESTIONS.md",
        LAB_ROOT / "docs" / "infographic" / "DP_FLOW" / "CONTENT.md",
        LAB_ROOT / "docs" / "infographic" / "MDP_result" / "CONTENT.md",
        LAB_ROOT / "docs" / "infographic" / "DP_OUTPUT" / "CONTENT.md",
        LAB_ROOT / "docs" / "infographic" / "SAMPLE_OUTPUT" / "CONTENT.md",
        LAB_ROOT / "docs" / "progress" / "LAB1_STATUS.md",
        LAB_ROOT / "experiments" / "random_baseline" / "results" / "README.md",
        LAB_ROOT / "experiments" / "phase2_model_audit" / "results" / "README.md",
        LAB_ROOT / "experiments" / "phase3_dp" / "results" / "README.md",
    ]
    link_pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    broken: list[str] = []

    for md_path in md_files:
        assert md_path.is_file(), f"Missing markdown file: {md_path}"
        text = md_path.read_text(encoding="utf-8")
        for target in link_pattern.findall(text):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            clean_target = target.split("#", 1)[0]
            resolved = (md_path.parent / clean_target).resolve()
            if not resolved.exists():
                broken.append(f"{md_path.name}: {target} -> {resolved}")

    assert not broken, "Broken relative Markdown links:\n" + "\n".join(broken)

    # Verify key measured numbers in PHASE3_REPORT.md match metrics.json
    p3_text = (LAB_ROOT / "docs" / "phases" / "PHASE3_REPORT.md").read_text(encoding="utf-8")
    m10 = json.loads((LAB_ROOT / "experiments/phase3_dp/results/nb_10/metrics.json").read_text(encoding="utf-8"))
    m14 = json.loads((LAB_ROOT / "experiments/phase3_dp/results/nb_14/metrics.json").read_text(encoding="utf-8"))

    expected_snippets = [
        f"{m10['real_eval']['dp_vi']['mean_return']:.2f}",
        f"{m14['real_eval']['dp_vi']['mean_return']:.2f}",
        f"{m10['benchmarks']['vi']['time_mean_sec']:.3f}",
        f"{m10['benchmarks']['pi_iter']['time_mean_sec']:.3f}",
        f"{m10['benchmarks']['pi_spsolve']['time_mean_sec']:.3f}",
        f"{m14['benchmarks']['vi']['time_mean_sec']:.3f}",
        f"{m14['benchmarks']['pi_iter']['time_mean_sec']:.3f}",
        f"{m14['benchmarks']['pi_spsolve']['time_mean_sec']:.2f}",
        f"{m10['benchmarks']['pi_spsolve']['peak_rss_mb']:.1f} MB",
        f"{m14['benchmarks']['pi_spsolve']['peak_rss_mb']:.1f} MB",
        f"{m10['state_5595_example']['actions']['0']['Q_sa']:.4f}",
        f"{m10['state_5595_example']['actions']['1']['Q_sa']:.4f}",
        "4.1727",
        "2.8777",
    ]
    for snippet in expected_snippets:
        assert snippet in p3_text, f"Expected measured value {snippet!r} missing from PHASE3_REPORT.md"


def test_csr_yaml_config_matches_final_report_artifacts_and_cli() -> None:
    """Verify configs/config_lab1_csr.yaml stays 100% synced with published Phase 1-3 CSR artifacts."""
    from labs.lab1_rl_foundations.legacy import (
        phase1_random_baseline,
        run_phase2_audit,
        run_phase3_dp,
    )

    cfg = load_csr_config(CSR_CONFIG_PATH)
    p1_summary = json.loads(
        (LAB_ROOT / "experiments/random_baseline/results/phase1_summary.json").read_text(encoding="utf-8")
    )
    p2_meta = json.loads(
        (LAB_ROOT / "experiments/phase2_model_audit/results/cartpole_500k.meta.json").read_text(encoding="utf-8")
    )
    p3_m10 = json.loads(
        (LAB_ROOT / "experiments/phase3_dp/results/nb_10/metrics.json").read_text(encoding="utf-8")
    )

    # Parity with published artifacts (FINAL_REPORT_SLIDE.html)
    assert cfg["seed"] == p1_summary["seed"] == p2_meta["seed"] == p3_m10["params"]["seed"] == 42
    assert cfg["phase1"]["episodes"] == p1_summary["episodes"] == 200
    assert cfg["phase1"]["moving_average_window"] == p1_summary["window"] == 20
    assert cfg["phase2"]["sampling"] == p2_meta["sampling"] == "uniform"
    assert cfg["phase2"]["n_samples"] == p2_meta["n_samples"] == 500_000
    assert cfg["phase2"]["bins"] == (4, 6, 8, 10, 14, 18)
    for (lo, hi), (exp_lo, exp_hi) in zip(cfg["phase2"]["bounds"], CARTPOLE_AUDIT_BOUNDS, strict=True):
        assert lo == pytest.approx(exp_lo, abs=1e-12)
        assert hi == pytest.approx(exp_hi, abs=1e-12)
    assert cfg["phase3"]["bins"] == (10, 14)
    assert cfg["phase3"]["gamma"] == pytest.approx(p3_m10["params"]["gamma"])
    assert cfg["phase3"]["eps"] == pytest.approx(p3_m10["params"]["eps"])
    assert cfg["phase3"]["eps_eval"] == pytest.approx(p3_m10["params"]["eps_eval"])
    assert cfg["phase3"]["eval_episodes"] == p3_m10["params"]["eval_episodes"] == 100

    # Parity with CLI default loading and explicit CLI override
    a1 = phase1_random_baseline.parse_args([])
    assert (a1.episodes, a1.seed, a1.window) == (200, 42, 20)
    a2 = run_phase2_audit.parse_args([])
    assert a2.sampling == "uniform" and a2.n_samples == 500_000 and a2.bins == [4, 6, 8, 10, 14, 18]
    a2_override = run_phase2_audit.parse_args(["--sampling", "rollout", "--bins", "10"])
    assert a2_override.sampling == "rollout" and a2_override.bins == [10]
    a3 = run_phase3_dp.parse_args([])
    assert a3.bins == [10, 14] and a3.gamma == pytest.approx(0.99) and a3.eps == pytest.approx(1e-6)
