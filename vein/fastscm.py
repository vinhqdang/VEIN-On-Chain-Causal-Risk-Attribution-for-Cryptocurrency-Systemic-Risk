"""Vectorized engine for the fitted SCM: the same numbers as vein/scm.py and vein/risk.py,
computed for a whole batch of Monte Carlo draws at once.

The fitted equations are linear, S_t = b + A S_{t-1} + Wf L_t + G Z_t + U_t, with L_t the log1p
parent->child flows of day t and Z_t the optional exogenous block. A carries the own-lag
coefficients rho on its diagonal (self-loops), G is None unless the model has exogenous terms.
LinearSystem holds (A, Wf, b, G) and the fit-window residuals; drift() turns the flows and Z_t
into the per-day intercept C_t. simulate_batch() then runs M shock paths together, and
exported_risk() / attribution_matrix() reproduce risk.systemic_ranking() and
risk.counterfactual_attribution() (full abduction).

Random draws follow risk.py: shock_rows() consumes the generator in the same order as
risk.oc_covar(), so the Monte Carlo estimates agree draw by draw.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import analytics as an
from . import risk
from .scm import StructuralCausalModel

FIT_STD_MIN = 1e-9


@dataclass
class LinearSystem:
    nodes: list          # entity order (scm.stress_cols)
    A: np.ndarray        # (N, N): A[e, p] = lagged-stress coefficient of p in the equation of e
    Wf: np.ndarray       # (N, N): Wf[e, p] = coefficient of log1p(flow p -> e)
    b: np.ndarray        # (N,)  intercepts
    resid: np.ndarray    # (n_resid, N) fit-window residuals (rows aligned by position)
    resid_all: np.ndarray | None = None   # bootstrap refits only: residuals of every original row
    G: np.ndarray | None = None          # (N, K): exogenous coefficients; None without exog terms

    @property
    def n(self) -> int:
        return len(self.nodes)


def from_scm(scm: StructuralCausalModel) -> LinearSystem:
    """Coefficient matrices of a fitted SCM. The own-lag coefficient rho_i goes on A[i, i]."""
    nodes = list(scm.stress_cols)
    pos = {e: i for i, e in enumerate(nodes)}
    N = len(nodes)
    K = len(scm.exog_names_)
    A, Wf, b = np.zeros((N, N)), np.zeros((N, N)), np.zeros(N)
    G = np.zeros((N, K)) if K else None
    for e in nodes:
        c = scm.coef_[e]
        i = pos[e]
        b[i] = float(c["b"])
        A[i, i] = float(c.get("rho", 0.0))
        for k, p in enumerate(c["parents"]):
            A[i, pos[p]] = float(c["w_stress"][k])
            Wf[i, pos[p]] = float(c["w_flow"][k])
        if K:
            G[i, :] = np.asarray(c["w_exog"], dtype=float)
    resid = np.column_stack([scm.resid_[e].to_numpy(dtype=float) for e in nodes])
    return LinearSystem(nodes, A, Wf, b, resid, None, G)


def _vec(nodes, x) -> np.ndarray:
    """Dict (entity -> value) or sequence in node order -> float vector in node order."""
    if isinstance(x, dict):
        return np.array([float(x.get(e, 0.0)) for e in nodes])
    return np.asarray(x, dtype=float)


def log_flows(scm: StructuralCausalModel, days) -> np.ndarray:
    """LF[t, e, p] = log1p(flow p -> e on day t) for parents p of e, else 0 (scm._f feature)."""
    nodes = list(scm.stress_cols)
    pos = {e: i for i, e in enumerate(nodes)}
    days = pd.DatetimeIndex(days)
    LF = np.zeros((len(days), len(nodes), len(nodes)))
    for e in nodes:
        for p in scm.coef_[e]["parents"]:
            for t, day in enumerate(days):
                LF[t, pos[e], pos[p]] = np.log1p(scm.flow_on(p, e, day))
    return LF


def exog_matrix(scm: StructuralCausalModel, days) -> np.ndarray:
    """Z[t, k] = exogenous column k on day t (a (T, 0) array when the model has no exog terms)."""
    days = pd.DatetimeIndex(days)
    K = len(scm.exog_names_)
    Z = np.zeros((len(days), K))
    if K:
        for t, day in enumerate(days):
            Z[t] = scm.exog_on(day)
    return Z


def drift(sys: LinearSystem, LF: np.ndarray, Z: np.ndarray | None = None) -> np.ndarray:
    """C[t, e] = b_e + sum_p Wf[e, p] LF[t, e, p] + (G Z_t)_e.

    Z (T, K) is required when the system has exogenous terms (sys.G is not None)."""
    C = sys.b[None, :] + (sys.Wf[None, :, :] * LF).sum(axis=2)
    if sys.G is not None:
        if Z is None:
            raise ValueError("the system has exogenous terms: pass Z (see exog_matrix)")
        C = C + np.asarray(Z, dtype=float) @ sys.G.T
    elif Z is not None and np.size(Z):
        raise ValueError("Z given for a system without exogenous terms")
    return C


def simulate_batch(sys: LinearSystem, C, init, U, do_idx=None, do_vals=None) -> np.ndarray:
    """Forward simulation of M shock paths. U has shape (M, T, N); returns (M, T, N).

    S_t = S_{t-1} A' + C_t + U_t. Entities in do_idx are forced to do_vals: a scalar, a
    length-T vector (one entity) or a (T, len(do_idx)) array. Their own equation and shock
    are then ignored, as in scm.simulate(do=...)."""
    U = np.asarray(U, dtype=float)
    M, T, N = U.shape
    C = np.asarray(C, dtype=float)
    prev = np.broadcast_to(_vec(sys.nodes, init), (M, N)).copy()
    out = np.empty((M, T, N))
    if do_idx is not None:
        do_idx = np.atleast_1d(np.asarray(do_idx, dtype=int))
        K = len(do_idx)
        v = np.asarray(do_vals, dtype=float)
        if v.ndim == 0:
            v = np.full((T, K), float(v))
        elif v.ndim == 1:
            if K != 1 or len(v) != T:
                raise ValueError("a 1-d do_vals needs one entity and T values")
            v = v.reshape(T, 1)
        elif v.shape != (T, K):
            raise ValueError(f"do_vals must have shape ({T}, {K}), got {v.shape}")
    for t in range(T):
        S = prev @ sys.A.T + C[t][None, :] + U[:, t, :]
        if do_idx is not None:
            S[:, do_idx] = v[t][None, :]
        out[:, t, :] = S
        prev = S
    return out


def shock_rows(n_resid: int, T: int, n_sims: int, block_len: int, seed) -> np.ndarray:
    """(n_sims, T) residual row indices, one moving-block draw per simulation.

    Equal to the row draws of risk.oc_covar(..., n_sims, seed, joint=True, block_len).
    seed may be an int or a numpy Generator."""
    rng = np.random.default_rng(seed)
    return np.stack([risk.moving_block_indices(n_resid, T, block_len, rng)
                     for _ in range(n_sims)])


def exported_risk(sys: LinearSystem, C, init, s_star, rows, q: float = 0.95,
                  measure: str = "var", return_bounds: bool = False):
    """Exported risk E_i = sum_{j != i} max(D_ij, 0), with D_ij the Delta-OC-CoVaR of j under
    do(S_i = s*_i) against do(S_i = 0), on the shock paths rows (M, T).

    measure="var" (default) takes the q-quantile of the cumulative positive stress L_j;
    measure="es" takes its expected shortfall (risk.tail_measure).

    Returns (E (N,), D (N, N)); D[i, i] = 0. With return_bounds=True returns
    (E, D, extras) where, for every ordered pair (i, j), extras holds
      c[i, j]                 = s*_i sum_t tau_{ji}(t), the linear multiplier of Prop 2,
      lower[i, j], upper[i, j] flow-free bounds on the change of L_j (analytics.oc_bounds),
      tail_inactive_share[i, j] share of baseline-tail paths (L_j^0 >= VaR_q) on which the
                              hinge is inactive at every period, both S_j^0 >= 0 and S_j^s >= 0,
                              i.e. where D_ij equals c[i, j] path by path.
    The diagonal of every extras matrix is 0."""
    rows = np.asarray(rows)
    U = sys.resid[rows]                      # (M, T, N)
    s = _vec(sys.nodes, s_star)
    T = U.shape[1]
    N = sys.n
    D = np.zeros((N, N))
    inactive_share = np.zeros((N, N))
    for i in range(N):
        hi = simulate_batch(sys, C, init, U, [i], np.full(T, s[i]))
        lo = simulate_batch(sys, C, init, U, [i], np.zeros(T))
        Lhi = np.clip(hi, 0, None).sum(axis=1)     # (M, N)
        Llo = np.clip(lo, 0, None).sum(axis=1)
        D[i] = risk.tail_measure(Lhi, q, measure) - risk.tail_measure(Llo, q, measure)
        if return_bounds:
            inactive = np.all((hi >= 0) & (lo >= 0), axis=1)          # (M, N)
            tail = Llo >= np.quantile(Llo, q, axis=0)[None, :]         # (M, N)
            n_tail = tail.sum(axis=0)
            inactive_share[i] = np.where(n_tail > 0,
                                         (inactive & tail).sum(axis=0) / np.maximum(n_tail, 1), 0.0)
    np.fill_diagonal(D, 0.0)
    E = np.clip(D, 0, None).sum(axis=1)
    if not return_bounds:
        return E, D
    c, lower, upper = np.zeros((N, N)), np.zeros((N, N)), np.zeros((N, N))
    for i in range(N):
        P = s[i] * an.clamped_impulse(sys.A, i, T)              # (T, N): s tau_{.i}(t)
        c[i] = P.sum(axis=0)
        lower[i] = np.minimum(P, 0.0).sum(axis=0)
        upper[i] = np.maximum(P, 0.0).sum(axis=0)
    for M_ in (c, lower, upper, inactive_share):
        np.fill_diagonal(M_, 0.0)
    return E, D, {"c": c, "lower": lower, "upper": upper,
                  "tail_inactive_share": inactive_share}


def systemic_ranking_fast(scm: StructuralCausalModel, days, init, s_star, n_sims: int = 2000,
                          seed: int = 0, block_len: int = 24, q: float = 0.95,
                          measure: str = "var", Z=None) -> pd.DataFrame:
    """Same columns and order as risk.systemic_ranking (entity, exported_risk, ->j ...).

    Z (T, K) is the exogenous block on the days; by default it is read from the scm
    (exog_matrix)."""
    sys = from_scm(scm)
    days = pd.DatetimeIndex(days)
    Z = exog_matrix(scm, days) if Z is None else Z
    C = drift(sys, log_flows(scm, days), Z)
    rows = shock_rows(sys.resid.shape[0], len(days), n_sims, block_len, seed)
    E, D = exported_risk(sys, C, init, s_star, rows, q, measure)
    recs = []
    for i, e in enumerate(sys.nodes):
        rec = {"entity": e, "exported_risk": float(E[i])}
        rec.update({f"->{j}": float(D[i, k]) for k, j in enumerate(sys.nodes) if j != e})
        recs.append(rec)
    return pd.DataFrame(recs).sort_values("exported_risk", ascending=False).reset_index(drop=True)


def abduct(sys: LinearSystem, C, S_obs, S_prev0) -> np.ndarray:
    """Full abduction: U_t = S_obs_t - (A S_{t-1} + C_t) with S_{-1} = S_prev0."""
    S_obs = np.asarray(S_obs, dtype=float)
    S_prev = np.vstack([_vec(sys.nodes, S_prev0)[None, :], S_obs[:-1]])
    return S_obs - (S_prev @ sys.A.T + np.asarray(C, dtype=float))


def attribution_matrix(sys: LinearSystem, C, S_obs, S_prev0, precrisis,
                       abduction: str = "full"):
    """Counterfactual attribution for every ordered pair (i, j).

    abduction="full" (default) recovers the event-window shocks from the observed path
    (abduct); abduction="legacy_zero" uses zero shocks on the event window, as
    risk.counterfactual_attribution(abduction="legacy_zero") does because the fit-window
    residuals are undefined there. S_prev0 is the start state in both modes.

    Returns dict with L_obs, attr, share (each (N, N)). Row i is the intervention on i:
    L_obs[i, j] = loss of j along the replay with i held at its observed path, attr =
    L_obs - L_cf with i held at its pre-crisis level, share = attr / L_obs (0 where
    L_obs <= 1e-9). Diagonals of attr and share are 0."""
    S_obs = np.asarray(S_obs, dtype=float)
    T, N = S_obs.shape
    pre = _vec(sys.nodes, precrisis)
    if abduction == "full":
        U_hat = abduct(sys, C, S_obs, S_prev0)[None]
    elif abduction == "legacy_zero":
        U_hat = np.zeros((1, T, N))
    else:
        raise ValueError(f"unknown abduction mode: {abduction!r}")
    L_obs, L_cf = np.zeros((N, N)), np.zeros((N, N))
    for i in range(N):
        obs = simulate_batch(sys, C, S_prev0, U_hat, [i], S_obs[:, i])
        cf = simulate_batch(sys, C, S_prev0, U_hat, [i], np.full(T, pre[i]))
        L_obs[i] = np.clip(obs[0], 0, None).sum(axis=0)
        L_cf[i] = np.clip(cf[0], 0, None).sum(axis=0)
    attr = L_obs - L_cf
    np.fill_diagonal(attr, 0.0)
    share = np.where(L_obs > 1e-9, attr / np.where(L_obs > 1e-9, L_obs, 1.0), 0.0)
    np.fill_diagonal(share, 0.0)
    return {"L_obs": L_obs, "attr": attr, "share": share}
