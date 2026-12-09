"""Revision R1 analytics with own-persistence self-loops on the diagonal of A (T6), and the Shapley
games of uncertainty.py (T7, T8)."""
import numpy as np

from vein import analytics as an
from vein import fastscm as fs
from vein import risk, uncertainty as un


def _A_with_loops(rng, n, rho_max=0.8):
    A = rng.normal(size=(n, n)) * 0.4
    np.fill_diagonal(A, rng.uniform(0.2, 0.7, size=n))
    A *= rho_max / an.spectral_radius(A)
    return A


def _sim(A, c, U, init, i, s):
    """S_t = A S_{t-1} + c_t + U_t with S_i = s forced in every period."""
    T, n = c.shape
    S = np.zeros((T, n))
    prev = np.asarray(init, dtype=float).copy()
    for t in range(T):
        cur = A @ prev + c[t] + U[t]
        cur[i] = s
        S[t] = cur
        prev = cur
    return S


# ---------------------------------------------------------------- T6
def test_t6_walk_equals_subsets_equals_permutations_with_self_loops():
    rng = np.random.default_rng(21)
    n, T, j = 6, 6, 0
    A = _A_with_loops(rng, n)
    assert np.all(np.diag(A) > 0)
    players = [1, 2, 3, 4]
    d = rng.normal(size=(T, n))
    walk = an.walk_shapley_linear(A, j, players, d, T)
    comp = an.walk_shapley_components(A, j, players, d, T)
    subs = an.exact_shapley_subsets(lambda K: an.linear_value(A, j, K, d, T), players)
    perms = an.exact_shapley_permutations(lambda K: an.linear_value(A, j, K, d, T), players)
    for k in players:
        assert abs(walk[k] - subs[k]) < 1e-12
        assert abs(subs[k] - perms[k]) < 1e-12
        assert abs(comp["source"][k] + comp["intermediary"][k] - walk[k]) < 1e-12
    assert abs(sum(walk.values()) - an.linear_value(A, j, frozenset(players), d, T)) < 1e-12


def test_t6_prop2a_intervention_shifts_paths_by_s_tau_with_self_loops():
    rng = np.random.default_rng(22)
    n, T, i, s = 5, 6, 0, 1.7
    A = _A_with_loops(rng, n)
    c = rng.normal(size=(T, n))
    U = rng.normal(size=(T, n))
    init = rng.normal(size=n)
    diff = _sim(A, c, U, init, i, s) - _sim(A, c, U, init, i, 0.0)
    np.testing.assert_allclose(diff, s * an.clamped_impulse(A, i, T), atol=1e-12)


def test_t6_prop2b_path_and_quantile_bounds_hold_for_var_and_es():
    rng = np.random.default_rng(23)
    n, T, i, j, M, s, q = 5, 6, 0, 3, 400, 1.3, 0.95
    A = _A_with_loops(rng, n)
    c = rng.normal(size=(T, n)) * 0.5
    init = rng.normal(size=n)
    U = rng.normal(size=(M, T, n)) * 0.5
    L0 = np.empty(M)
    Ls = np.empty(M)
    for m in range(M):
        L0[m] = np.clip(_sim(A, c, U[m], init, i, 0.0)[:, j], 0, None).sum()
        Ls[m] = np.clip(_sim(A, c, U[m], init, i, s)[:, j], 0, None).sum()
    b = an.oc_bounds(A, i, T, s)
    lo, hi = b["lower"][j], b["upper"][j]
    D = Ls - L0
    assert np.all(D >= lo - 1e-12) and np.all(D <= hi + 1e-12)
    for measure in ("var", "es"):
        change = risk.tail_measure(Ls, q, measure) - risk.tail_measure(L0, q, measure)
        assert lo - 1e-9 <= change <= hi + 1e-9


def test_t6_prop2c1_positive_paths_give_the_multiplier_exactly():
    rng = np.random.default_rng(24)
    n, T, i, s, M = 4, 5, 0, 1.0, 300
    A = _A_with_loops(rng, n)
    base = 10.0 + rng.normal(size=(M, T, n))
    out = an.prop2_exactness(A, i, T, s, base, q=0.95)
    for j, r in out.items():
        assert r["c1_paths_share"] == 1.0
        assert r["delta_equals_c"]
        assert r["max_gap"] < 1e-10
        assert abs(r["delta_oc_covar"] - r["c"]) < 1e-10


def test_t6_prop2c2_estimator_condition_gives_the_multiplier_with_nonnegative_tau():
    rng = np.random.default_rng(25)
    n, T, i, s, M, q = 3, 4, 0, 1.0, 200, 0.95
    A = np.abs(rng.normal(size=(n, n)))
    np.fill_diagonal(A, rng.uniform(0.1, 0.4, size=n))
    A *= 0.6 / an.spectral_radius(A)                    # nonnegative A: tau >= 0
    levels = np.linspace(-3.0, 3.0, M)                  # paths below 0 are the low-loss ones
    base = levels[:, None, None] + 0.01 * rng.normal(size=(M, T, n))
    out = an.prop2_exactness(A, i, T, s, base, q=q)
    for j, r in out.items():
        assert r["c2_condition"]
        assert r["bounds_hold"]
        assert r["delta_equals_c"], (j, r["delta_oc_covar"], r["c"])


def test_t6_counterexample_positive_part_makes_the_change_baseline_dependent():
    # node 0 -> node 1 with coefficient 0.5; node 1 starts from a_m > 0 and carries a second-period
    # level u. The multiplier is c = 0.5. With u = -0.25 the second-period stress is below zero and
    # the hinge is active: the change of the OC-CoVaR of node 1 is 0.25, strictly inside [0, 0.5].
    # With u = +0.3 the hinge is inactive and the change equals c. Same A, i, j, s; different baselines.
    A = np.array([[0.0, 0.0], [0.5, 0.0]])
    T, M, i, j, s = 2, 200, 0, 1, 1.0
    a = np.linspace(0.1, 2.0, M)

    def base_for(u):
        b = np.zeros((M, T, 2))
        b[:, 0, 1] = a
        b[:, 1, 1] = u
        return b

    active = an.prop2_exactness(A, i, T, s, base_for(-0.25))[j]
    inactive = an.prop2_exactness(A, i, T, s, base_for(0.3))[j]
    assert abs(active["c"] - 0.5) < 1e-12
    assert abs(active["delta_oc_covar"] - 0.25) < 1e-12
    assert not active["delta_equals_c"] and not active["c2_condition"]
    assert active["bounds_hold"] and active["lower"] <= 0.25 <= active["upper"]
    assert abs(inactive["delta_oc_covar"] - 0.5) < 1e-12
    assert inactive["delta_equals_c"] and inactive["c1_paths_share"] == 1.0


def test_t6_clamped_impulse_and_radius_accept_self_loops():
    rng = np.random.default_rng(26)
    A = _A_with_loops(rng, 4)
    tau = an.clamped_impulse(A, 1, 5)
    assert np.allclose(tau[:, 1], 1.0)                       # the intervened entity is reset
    cert = an.certified_radius(A, 5, top_k=3)
    assert all(0.0 <= p["eps_star"] <= 1.0 for p in cert["pairs"])


# ---------------------------------------------------------------- T7 and T8
NODES = ["T", "P1", "P2", "P3", "X"]


def _game_system(rng, T_len=6):
    n = len(NODES)
    A = _A_with_loops(rng, n, rho_max=0.6)
    A[0, 4] = 0.0                                              # X is not a parent of the target
    A[0, 1:4] = rng.uniform(0.1, 0.4, size=3)                  # P1..P3 are parents of T
    A[2, 1] = 0.3                                              # P1 -> P2 (intermediary channel)
    sys = fs.LinearSystem(list(NODES), A, np.zeros((n, n)), rng.normal(scale=0.1, size=n),
                          np.zeros((10, n)))
    S_obs = rng.normal(size=(T_len, n))
    S_obs[:, 0] = 5.0 + 0.3 * rng.normal(size=T_len)            # target well above zero: hinge off
    S_prev0 = rng.normal(size=n)
    pre = rng.normal(scale=0.2, size=n)
    C = np.tile(sys.b, (T_len, 1))
    return sys, C, S_obs, S_prev0, pre


def test_t7_propagate_equals_walk_linear_when_hinge_inactive_and_is_additive():
    rng = np.random.default_rng(31)
    sys, C, S_obs, S_prev0, pre = _game_system(rng)
    cands = ["P1", "P2", "P3"]
    out = un.shapley_propagate(sys, C, S_obs, S_prev0, pre, "T", cands)
    assert out["hinge_active_hours"] == 0
    d = S_obs - pre[None, :]
    walk = an.walk_shapley_linear(sys.A, 0, [NODES.index(c) for c in cands], d, len(S_obs))
    for c in cands:
        assert abs(out["phi"][c] - walk[NODES.index(c)]) < 1e-9
        assert abs(out["phi_linear"][c] - walk[NODES.index(c)]) < 1e-9
        assert abs(out["phi_hinge_correction"][c]) < 1e-9
    # efficiency: the Shapley values sum to the grand-coalition value
    assert abs(sum(out["phi"].values()) - out["total"]) < 1e-9
    assert abs(out["additive_residual"]) < 1e-9


def test_t8_clamp_linear_values_are_the_additive_shapley_values():
    rng = np.random.default_rng(32)
    sys, C, S_obs, S_prev0, pre = _game_system(rng)
    cands = ["P1", "P2", "P3", "X"]                             # X is not a parent: beta = 0
    beta = un.clamp_linear_values(sys, S_obs, pre, "T", cands)
    assert beta["X"] == 0.0
    tk = NODES.index("T")
    others = [k for k in range(len(NODES)) if k != tk]
    T_len = len(S_obs)
    U0 = np.zeros((1, T_len, len(NODES)))

    def v(K):
        vals = np.column_stack([S_obs[:, k] if NODES[k] in K else np.full(T_len, pre[k])
                                for k in others])
        sim = fs.simulate_batch(sys, C, S_prev0, U0, others, vals)
        return float(sim[0, :, tk].sum())

    phi = an.exact_shapley_subsets(lambda K: v(set(K)), cands)
    for c in cands:
        assert abs(phi[c] - beta[c]) < 1e-9, (c, phi[c], beta[c])
    # additivity over every coalition
    import itertools
    base = v(set())
    for r in range(len(cands) + 1):
        for K in itertools.combinations(cands, r):
            assert abs((v(set(K)) - base) - sum(beta[c] for c in K)) < 1e-9
