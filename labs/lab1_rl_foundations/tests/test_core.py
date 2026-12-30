"""Test cho src/: mỗi công thức được kiểm bằng ví dụ tính tay, rồi đối chiếu với legacy/."""

import json

import numpy as np
import pytest
from scipy import sparse

from labs.lab1_rl_foundations.legacy import model_audit
from labs.lab1_rl_foundations.src import main as lab_main
from labs.lab1_rl_foundations.src.discretizer import StateDiscretizer
from labs.lab1_rl_foundations.src.dynamic_programming import PolicyIteration, ValueIteration
from labs.lab1_rl_foundations.src.empirical_model import EmpiricalModel, Transitions, TransitionSampler
from labs.lab1_rl_foundations.src.mdp import MDP

BOUNDS = model_audit.CARTPOLE_AUDIT_BOUNDS


def toy_mdp() -> MDP:
    """Hai trạng thái + TERM, nghiệm giải tay: V* = (4.1727, 2.8777, 0), π* = (0, 1)."""
    P0 = sparse.csr_matrix([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    P1 = sparse.csr_matrix([[0.0, 1.0, 0.0], [0.5, 0.0, 0.5], [0.0, 0.0, 1.0]])
    return MDP((P0, P1), np.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]), gamma=0.9)


def solvers(mdp, eps):
    return [
        ValueIteration(mdp, eps),
        PolicyIteration(mdp, eps, "iterative"),
        PolicyIteration(mdp, eps, "exact"),
    ]


def test_mdp_rejects_rows_not_summing_to_one():
    bad = sparse.csr_matrix([[0.5, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        MDP((bad,), np.zeros((2, 1)), gamma=0.9)


@pytest.mark.parametrize("index", range(3))
def test_solvers_match_hand_solution(index):
    solution = solvers(toy_mdp(), 1e-9)[index].solve()
    v1 = 58 / 13.9
    assert solution.converged
    np.testing.assert_allclose(solution.V, [v1, 1 + 0.45 * v1, 0.0], atol=1e-6)
    np.testing.assert_array_equal(solution.policy[:2], [0, 1])


def test_solvers_report_when_iteration_limit_is_hit():
    assert not ValueIteration(toy_mdp(), 1e-9, max_iterations=2).solve().converged
    assert not PolicyIteration(toy_mdp(), 1e-9, max_sweeps=1, max_iterations=5).solve().converged


def test_encode_decode_and_clipping():
    grid = StateDiscretizer(10, BOUNDS)
    assert grid.n_states == 10_001
    assert grid.decode(5595) == (5, 5, 9, 5)
    assert grid.encode(np.full(4, 100.0)) == 9_999
    assert grid.encode(np.full(4, -100.0)) == 0
    obs = np.random.default_rng(0).uniform(-4, 4, size=(200, 4))
    np.testing.assert_array_equal(grid.encode(obs), model_audit.StateDiscretizer(10).encode_batch(obs))


def test_empirical_model_counts_by_hand():
    """Ô 0, hành động 0: 4 mẫu gồm 2 lần ở lại ô 0, 1 lần sang ô 1, 1 lần kết thúc."""
    grid = StateDiscretizer(2, [(0.0, 1.0)])
    data = Transitions(
        obs=np.array([[0.1]] * 4),
        action=np.zeros(4, dtype=int),
        reward=np.array([1.0, 1.0, 1.0, 3.0]),
        next_obs=np.array([[0.1], [0.1], [0.9], [0.9]]),
        terminated=np.array([False, False, False, True]),
    )
    model = EmpiricalModel(grid)
    mdp = model.fit(data, gamma=0.9)
    np.testing.assert_allclose(mdp.P[0].toarray()[0], [0.5, 0.25, 0.25])
    assert mdp.R[0, 0] == pytest.approx(1.5)
    np.testing.assert_allclose(mdp.P[1].toarray()[0], [0.0, 0.0, 1.0])  # chưa có mẫu -> TERM
    assert mdp.R[0, 1] == 0.0
    assert model.coverage == 0.25


def test_sampler_and_model_match_legacy():
    new = TransitionSampler(np.array(BOUNDS)).sample(3_000, seed=42)
    old = model_audit.generate_raw_cartpole_dataset(3_000, seed=42)
    np.testing.assert_array_equal(new.obs, old.s)
    np.testing.assert_allclose(new.next_obs, old.s2, rtol=1e-6)
    np.testing.assert_array_equal(new.terminated, old.terminated)

    model = EmpiricalModel(StateDiscretizer(4, BOUNDS))
    mdp = model.fit(new, gamma=0.95)
    audit = model_audit.build_empirical_model_audit(model_audit.StateDiscretizer(4), old)
    np.testing.assert_array_equal(model.N_sa, audit.n_sa)
    for a in range(2):
        seen = audit.n_sa[:, a] > 0
        np.testing.assert_allclose(mdp.P[a].toarray()[:-1][seen], audit.P[a].toarray()[:-1][seen])

    values = [solver.solve().V for solver in solvers(mdp, 1e-8)]
    np.testing.assert_allclose(values[0], values[2], atol=1e-5)
    np.testing.assert_allclose(values[1], values[2], atol=1e-5)


def test_pipeline_runs_end_to_end(tmp_path):
    lab_main.main(["--bins", "4", "--samples", "2000", "--output", str(tmp_path)])
    summary = json.loads((tmp_path / "results" / "summary.json").read_text(encoding="utf-8"))
    assert set(summary["evaluation"]) == {"Random", "VI", "PI (lặp)", "PI (giải hệ)"}
    assert len(list((tmp_path / "plots").glob("*.png"))) == 4
