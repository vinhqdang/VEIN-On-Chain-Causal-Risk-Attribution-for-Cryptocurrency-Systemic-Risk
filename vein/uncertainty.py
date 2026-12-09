"""Sampling uncertainty of the ranking, the attribution and the Shapley split.

Two sources are separated:
  * Monte Carlo error: the exported-risk estimate with n_sims shock paths varies with the
    seed (mc_error). The point estimate uses 2000 paths, so its error is the 500-path
    spread scaled by sqrt(500/2000).
  * Estimation error of the coefficients: a joint moving-block pairs bootstrap over the
    fit-window rows, with a ridge refit of every equation in each replicate
    (bootstrap_systems). Residuals of the refit form the shock pool of that replicate.

The fit-window s* (severe-distress level) is held fixed across replicates.
"""
from __future__ import annotations

import itertools
from typing import Iterator

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import Ridge

from . import analytics as an
from . import fastscm as fs
from . import risk
from .scm import StructuralCausalModel

BLOCK_LEN = 24          # hours
TRANSMITTERS = ("Ethena", "Binance")
ABSORBERS = ("Aave", "Lido")


# ---------------------------------------------------------------- design & refit
def design(scm: StructuralCausalModel, stress: pd.DataFrame, flows: pd.DataFrame,
           exog: pd.DataFrame | None = None) -> dict:
    """Per-entity regression rows {entity: (X, y, parents, layout)}, built as in
    StructuralCausalModel.fit: the same features in the same column order (the own lag when
    scm.own_lag, the parent stresses, the parent flows, then the exogenous columns) and the same
    row order.

    layout = {"own": 0 or 1, "n_par": len(parents), "n_exog": K} locates the blocks of X, so that
    refit() can map the coefficients into the diagonal of A (rho), Wf and G. exog is a DataFrame
    aligned to stress.index; it is required when the scm has exogenous terms."""
    K = len(scm.exog_names_)
    if exog is None:
        if K:
            raise ValueError("the scm has exogenous terms: pass exog (the fit-window table)")
        ex = np.zeros((len(stress), 0))
    else:
        ex_df = pd.DataFrame(exog).reindex(stress.index)
        if [str(c) for c in ex_df.columns] != scm.exog_names_:
            raise ValueError("exog columns differ from those the scm was fitted with")
        ex = ex_df.to_numpy(dtype=float)
    own = 1 if scm.own_lag else 0
    fp = {}
    for (i, j), g in flows.groupby(["from_entity", "to_entity"]):
        fp[(i, j)] = g.set_index("day").usd_volume
    idx = stress.index
    out = {}
    for ent in scm.stress_cols:
        par = list(scm.coef_[ent]["parents"])
        y = stress[ent].values[1:]
        feats = [stress[ent].values[:-1]] if own else []
        feats += [stress[p].values[:-1] for p in par]
        feats += [scm._flow_feature(fp, p, ent, idx)[1:] for p in par]
        feats += [ex[1:, k] for k in range(K)]
        X = np.column_stack(feats) if feats else np.zeros((len(y), 0))
        out[ent] = (X, y, par, {"own": own, "n_par": len(par), "n_exog": K})
    return out


def refit(base: fs.LinearSystem, designs: dict, rows, alpha: float = 1.0) -> fs.LinearSystem:
    """Ridge refit of every equation on the design rows `rows` (with repetition allowed).

    sys.resid is the residual pool of the replicate: y - yhat on the drawn rows, in draw order
    (the fit-window residuals of the bootstrap world, built the same way as the point
    estimate's pool: residuals of rows the equations were fitted on). Using the residuals of
    all original rows instead would mix in rows the refit did not see (about 37% of them per
    draw), which are larger, and inflate the replicate's shock variance and exported risk.
    sys.resid_all keeps y - yhat on all original rows in their original order.
    Coefficients go to A (own lag on the diagonal), Wf and, with exogenous terms, G."""
    rows = np.asarray(rows)
    pos = {e: i for i, e in enumerate(base.nodes)}
    N = base.n
    K = 0 if base.G is None else base.G.shape[1]
    A, Wf, b = np.zeros((N, N)), np.zeros((N, N)), np.zeros(N)
    G = np.zeros((N, K)) if K else None
    n_rows = len(next(iter(designs.values()))[1])
    resid_all = np.zeros((n_rows, N))
    for e in base.nodes:
        X, y, par, layout = designs[e]
        i = pos[e]
        if X.shape[1] == 0:
            b[i] = float(np.mean(y[rows]))
            resid_all[:, i] = y - b[i]
            continue
        if layout["n_exog"] != K:
            raise ValueError(f"design of {e} has {layout['n_exog']} exog columns, base has {K}")
        m = Ridge(alpha=alpha, fit_intercept=True).fit(X[rows], y[rows])
        o, npar, nex = layout["own"], layout["n_par"], layout["n_exog"]
        if o:
            A[i, i] = m.coef_[0]
        for q, p in enumerate(par):
            A[i, pos[p]] = m.coef_[o + q]
            Wf[i, pos[p]] = m.coef_[o + npar + q]
        if nex:
            G[i, :] = m.coef_[o + 2 * npar:o + 2 * npar + nex]
        b[i] = float(m.intercept_)
        resid_all[:, i] = y - m.predict(X)
    return fs.LinearSystem(list(base.nodes), A, Wf, b, resid_all[rows], resid_all, G)


def bootstrap_systems(scm: StructuralCausalModel, stress_fit: pd.DataFrame,
                      flows_fit: pd.DataFrame, ev_days, n_boot: int, seed: int,
                      block_len: int = BLOCK_LEN, alpha: float = 1.0,
                      exog: pd.DataFrame | None = None, Z_ev=None) -> Iterator:
    """Yield (r, rows, sys_r, C_r) for n_boot replicates.

    rows are the joint moving-block draw of the n-1 design rows; C_r is the drift on the
    event days under the refitted coefficients. exog is the fit-window exogenous table (needed
    with exogenous terms); Z_ev the event-window values (default: the scm's exogenous lookup)."""
    ev_days = pd.DatetimeIndex(ev_days)
    designs = design(scm, stress_fit, flows_fit, exog)
    base = fs.from_scm(scm)
    LF = fs.log_flows(scm, ev_days)
    Z = fs.exog_matrix(scm, ev_days) if Z_ev is None else np.asarray(Z_ev, dtype=float)
    n_rows = len(stress_fit) - 1
    rng = np.random.default_rng(seed)
    for r in range(n_boot):
        rows = risk.moving_block_indices(n_rows, n_rows, block_len, rng)
        sys_r = refit(base, designs, rows, alpha)
        yield r, rows, sys_r, fs.drift(sys_r, LF, Z)


# ---------------------------------------------------------------- Monte Carlo error
def mc_error(sys: fs.LinearSystem, C, init, s_star, n_rep: int = 20, n_sims: int = 500,
             block_len: int = BLOCK_LEN, seed0: int = 1000) -> dict:
    """Spread of the exported risk across n_rep seeds with n_sims paths each.

    se_point = sd * sqrt(n_sims / 2000): the Monte Carlo error of a 2000-path point estimate."""
    T = np.asarray(C).shape[0]
    E = np.array([fs.exported_risk(sys, C, init, s_star,
                                   fs.shock_rows(sys.resid.shape[0], T, n_sims, block_len, seed0 + r))[0]
                  for r in range(n_rep)])
    sd = E.std(axis=0, ddof=1)
    se = sd * np.sqrt(n_sims / 2000)
    return {"n_rep": n_rep, "n_sims": n_sims, "sd": sd, "se_point": se, "nodes": list(sys.nodes)}


# ---------------------------------------------------------------- ranking uncertainty
def ranking_draws(scm, stress_fit, flows_fit, ev_days, s_star, init, n_boot=300, n_sims=500,
                  block_len=BLOCK_LEN, q=0.95, seed=20251010, alpha=1.0,
                  s_star_mode="fixed", s_star_q=0.95, exog=None, Z_ev=None,
                  measure: str = "var") -> np.ndarray:
    """Exported risk (n_boot, N) over joint coefficient bootstrap replicates. Each replicate
    uses n_sims shock paths drawn from default_rng([seed, r]).

    s_star_mode="fixed" holds s_star (the point estimate) in every replicate. "resample" sets
    s*_i in each replicate to the s_star_q quantile of the stress rows that replicate drew
    (the rows its equations were fitted on), so the severe-distress level carries its own
    sampling error."""
    if s_star_mode not in ("fixed", "resample"):
        raise ValueError(f"unknown s_star_mode: {s_star_mode!r}")
    ev_days = pd.DatetimeIndex(ev_days)
    T = len(ev_days)
    y_fit = stress_fit[list(scm.stress_cols)].values[1:]
    E_all = []
    for r, rows, sys_r, C_r in bootstrap_systems(scm, stress_fit, flows_fit, ev_days,
                                                 n_boot, seed, block_len, alpha, exog, Z_ev):
        shocks = fs.shock_rows(sys_r.resid.shape[0], T, n_sims, block_len,
                               np.random.default_rng([seed, r]))
        s_r = np.quantile(y_fit[rows], s_star_q, axis=0) if s_star_mode == "resample" else s_star
        E_all.append(fs.exported_risk(sys_r, C_r, init, s_r, shocks, q, measure)[0])
    return np.array(E_all)


def summarize_ranking(E: np.ndarray, nodes, point_E, transmitters=TRANSMITTERS,
                      absorbers=ABSORBERS, n_top: int = 6) -> dict:
    """Ranking summary: per-entity intervals, top-k probabilities, pairwise order
    probabilities among the n_top point-ranked entities, Spearman agreement with the point
    ranking and external-validity concordance."""
    E = np.asarray(E, dtype=float)
    nodes = list(nodes)
    point_E = np.asarray(point_E, dtype=float)
    n_boot, N = E.shape
    RK = np.array([rankdata(-e, method="min") for e in E])
    rk_point = rankdata(-point_E, method="min")
    by = {}
    for i, e in enumerate(nodes):
        rk = RK[:, i]
        by[e] = {"exported_risk_median": float(np.median(E[:, i])),
                 "exported_risk_ci95": [float(np.quantile(E[:, i], 0.025)), float(np.quantile(E[:, i], 0.975))],
                 "rank_point": int(rk_point[i]),
                 "rank_median": float(np.median(rk)),
                 "rank_ci95": [float(np.quantile(rk, 0.025, method="lower")),
                               float(np.quantile(rk, 0.975, method="higher"))],
                 "p_top1": float(np.mean(rk <= 1)), "p_top3": float(np.mean(rk <= 3)),
                 "p_top5": float(np.mean(rk <= 5))}
    top = [nodes[i] for i in np.argsort(rk_point, kind="stable")[:n_top]]
    P = [[None if a == b else float(np.mean(E[:, nodes.index(a)] > E[:, nodes.index(b)]))
          for b in top] for a in top]
    rho = []
    for r in range(n_boot):
        v = spearmanr(RK[r], rk_point).statistic
        rho.append(float(v) if np.isfinite(v) else np.nan)
    rho = np.array(rho)
    T_ = [nodes.index(e) for e in transmitters if e in nodes]
    A_ = [nodes.index(e) for e in absorbers if e in nodes]
    if T_ and A_:
        p_sep = float(np.mean(E[:, T_].min(axis=1) > E[:, A_].max(axis=1)))
        pairs = E[:, T_][:, :, None] > E[:, A_][:, None, :]          # (n_boot, |T|, |A|)
        conc = float(np.mean(pairs.mean(axis=(1, 2))))
    else:
        p_sep, conc = None, None
    return {"by_entity": by,
            "pairwise_top6": {"entities": top, "p_row_above_col": P},
            "spearman_vs_point": {"mean": float(np.nanmean(rho)),
                                  "q025": float(np.nanquantile(rho, 0.025)),
                                  "q975": float(np.nanquantile(rho, 0.975))},
            "external_validity": {"p_all_transmitters_above_absorbers": p_sep,
                                  "mean_concordance": conc,
                                  "transmitters": [nodes[i] for i in T_], "absorbers": [nodes[i] for i in A_]}}


# ---------------------------------------------------------------- attribution
def attribution_draws(scm, stress_fit, flows_fit, ev_days, S_obs, S_prev0, precrisis,
                      n_boot=300, block_len=BLOCK_LEN, seed=20251011, alpha=1.0,
                      exog=None, Z_ev=None) -> dict:
    """Attribution matrices (n_boot, N, N) over the same kind of coefficient bootstrap.
    Abduction is redone with each replicate's coefficients."""
    ev_days = pd.DatetimeIndex(ev_days)
    out = {"L_obs": [], "attr": [], "share": [], "r2": [], "r2_own": []}
    for r, rows, sys_r, C_r in bootstrap_systems(scm, stress_fit, flows_fit, ev_days,
                                                 n_boot, seed, block_len, alpha, exog, Z_ev):
        m = fs.attribution_matrix(sys_r, C_r, S_obs, S_prev0, precrisis)
        for k in ("L_obs", "attr", "share"):
            out[k].append(m[k])
        rep = r2_replicates(sys_r, stress_fit, rows)
        out["r2"].append(rep["orig"])
        out["r2_own"].append(rep["own"])
    return {k: np.array(v) for k, v in out.items()}


def r2_in_sample(sys: fs.LinearSystem, stress_fit: pd.DataFrame) -> dict:
    """In-sample R^2 of each equation over its design rows (the point estimate).

    For a bootstrap refit this uses sys.resid_all, i.e. the refit coefficients evaluated on the
    ORIGINAL rows (see r2_replicates); for the full-sample fit sys.resid_all is None."""
    y = stress_fit[sys.nodes].values[1:]
    res = sys.resid if sys.resid_all is None else sys.resid_all
    ss_tot = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    ss_res = (res ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = 1 - ss_res / ss_tot
    return {e: _r2_clean(r2[i]) for i, e in enumerate(sys.nodes)}


def _r2_clean(v) -> float:
    """float(v), NaN for non-finite, and exactly 0 for float noise (an equation without parents
    is an intercept: R^2 = 0 up to rounding)."""
    v = float(v)
    if not np.isfinite(v):
        return float("nan")
    return 0.0 if abs(v) < 1e-12 else v


def r2_replicates(sys: fs.LinearSystem, stress_fit: pd.DataFrame, rows) -> dict:
    """R^2 statistics of one bootstrap replicate.

    own:  refit evaluated on its own resample (rows drawn, with repetition): the same statistic
          as the in-sample point R^2 applied to the bootstrap world. Its percentile interval is
          the bootstrap interval of the in-sample R^2.
    orig: the refit evaluated on the original rows. It is below `own` on average (the optimism
          of in-sample R^2) and is NOT an interval for the point estimate.
    The mean of own - orig over replicates is the Efron-Tibshirani optimism of the in-sample R^2."""
    rows = np.asarray(rows)
    y = stress_fit[sys.nodes].values[1:]
    yb = y[rows]
    ss_tot_b = ((yb - yb.mean(axis=0)) ** 2).sum(axis=0)
    ss_tot_o = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        own = 1 - (sys.resid ** 2).sum(axis=0) / ss_tot_b
        orig = 1 - (sys.resid_all ** 2).sum(axis=0) / ss_tot_o
    return {"own": {e: _r2_clean(own[i]) for i, e in enumerate(sys.nodes)},
            "orig": {e: _r2_clean(orig[i]) for i, e in enumerate(sys.nodes)}}


def top_attribution_channels(nodes, mat: dict, k: int = 10) -> list:
    """Top-k ordered channels i -> j over ALL source entities (any i, any j != i with positive
    realised target loss), ranked by attribution share of the target's realised loss."""
    n = len(nodes)
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j and mat["L_obs"][i, j] > 1e-9]
    pairs.sort(key=lambda p: -mat["share"][p])
    return [{"i": nodes[i], "j": nodes[j], "L_observed": float(mat["L_obs"][i, j]),
             "L_counterfactual": float(mat["L_obs"][i, j] - mat["attr"][i, j]),
             "attribution": float(mat["attr"][i, j]), "attribution_share": float(mat["share"][i, j])}
            for i, j in pairs[:k]], len(pairs)


# ---------------------------------------------------------------- Shapley
def shapley_clamp(sys: fs.LinearSystem, C, S_obs, S_prev0, precrisis, target: str, cands) -> dict:
    """Shapley split of the target's event loss over candidate entities (run_revision.Lj on
    the fast engine), for the clamp game: every entity other than the target is intervened on,
    candidates in a coalition at their observed path and everyone else at the pre-crisis level.
    v(K) = L_j(K), so the total is L_j(all candidates) - L_j(none). Not Prop 4's game: see
    shapley_propagate for that one."""
    nodes = list(sys.nodes)
    tk = nodes.index(target)
    S_obs = np.asarray(S_obs, dtype=float)
    T = S_obs.shape[0]
    pre = fs._vec(nodes, precrisis)
    U_hat = fs.abduct(sys, C, S_obs, S_prev0)[None]
    do_idx = [k for k in range(len(nodes)) if k != tk]

    def Lj(coalition):
        vals = np.column_stack([S_obs[:, k] if nodes[k] in coalition else np.full(T, pre[k])
                                for k in do_idx])
        sim = fs.simulate_batch(sys, C, S_prev0, U_hat, do_idx, vals)
        return risk.loss_functional(sim[0, :, tk])

    cands = list(cands)
    full, none = Lj(set(cands)), Lj(set())
    shap = {s: 0.0 for s in cands}
    perms = list(itertools.permutations(cands))
    for perm in perms:
        cur, prev = set(), Lj(set())
        for s in perm:
            cur = cur | {s}
            nv = Lj(cur)
            shap[s] += nv - prev
            prev = nv
    shap = {s: shap[s] / len(perms) for s in cands}
    total = full - none
    return {"values": shap, "total": float(total),
            "additive_residual": float(total - sum(shap.values()))}


shapley_split = shapley_clamp     # legacy name


def clamp_linear_values(sys: fs.LinearSystem, S_obs, precrisis, target: str, cands) -> dict:
    """Shapley values of the LINEAR clamp game (the clamp game with the positive part removed).

    With all non-target entities clamped (candidates at S_obs, others at the pre-crisis level),
    the target's deviation from the all-pre-crisis baseline is D_t(K) = rho_j D_{t-1}(K) +
    sum_{k in K} a_jk g_{k,t-1}, with g = S_obs - S_pre and rho_j = A[j, j]. Summing over the
    window gives an additive game v(K) = sum_{k in K} beta_k with

        beta_k = a_jk * sum_{t<T} sum_{s<t} rho_j^{t-1-s} g_{k,s},

    the direct channel from k to j carried by j's own persistence. Non-parents get 0, and the
    values are negative when a_jk < 0, when g_k < 0 (stress below the pre-crisis median), or both.
    The hinge of the actual clamp game adds non-additive terms (shapley_clamp)."""
    nodes = list(sys.nodes)
    tk = nodes.index(target)
    S_obs = np.asarray(S_obs, dtype=float)
    T = S_obs.shape[0]
    pre = fs._vec(nodes, precrisis)
    rho = float(sys.A[tk, tk])
    out = {}
    for c in cands:
        k = nodes.index(c)
        a = float(sys.A[tk, k])
        g = S_obs[:, k] - pre[k]
        D, tot = 0.0, 0.0
        for t in range(T):
            tot += D                 # D_t = sum_{s<t} rho^{t-1-s} a g_s
            D = rho * D + a * g[t]
        out[c] = float(tot)
    return out


def shapley_propagate(sys: fs.LinearSystem, C, S_obs, S_prev0, precrisis, target: str, cands) -> dict:
    """Shapley values of the propagate game of Proposition 4.

    v(K) = L_j^factual - L_j(do(S_K = S^pre)): the candidates in K are forced to their
    pre-crisis level, every other entity propagates with the abducted shocks (full abduction),
    and L_j is the cumulative positive stress of the target. The value is evaluated by one
    simulate_batch per coalition and its Shapley values by analytics.exact_shapley_subsets.

    Also returned: the linear part, which is the Shapley value of v_lin(K) = sum_t
    [S_obs_j - S^K_j] with the hinge removed (the walk representation, analytics.
    walk_shapley_components, with d = S_obs - S^pre), its source and intermediary credits, and the
    hinge correction phi - phi_linear. hinge_active_hours counts the hours on which the target's
    observed stress is negative, where the positive part makes the game non-linear. Each
    coalition's value is the exact game of Prop 4, so the Shapley values sum to v(all)."""
    nodes = list(sys.nodes)
    tk = nodes.index(target)
    S_obs = np.asarray(S_obs, dtype=float)
    T = S_obs.shape[0]
    pre = fs._vec(nodes, precrisis)
    U_hat = fs.abduct(sys, C, S_obs, S_prev0)[None]
    cands = list(cands)
    cidx = {c: nodes.index(c) for c in cands}
    L_obs = risk.loss_functional(fs.simulate_batch(sys, C, S_prev0, U_hat)[0, :, tk])

    def value(K):
        K = sorted(K)
        if not K:
            return 0.0
        idx = [cidx[c] for c in K]
        vals = np.tile(pre[idx], (T, 1))
        sim = fs.simulate_batch(sys, C, S_prev0, U_hat, idx, vals)
        return float(L_obs - risk.loss_functional(sim[0, :, tk]))

    phi = an.exact_shapley_subsets(value, cands)
    walk = an.walk_shapley_components(sys.A, tk, [cidx[c] for c in cands],
                                      S_obs - pre[None, :], T)
    inv = {v: k for k, v in cidx.items()}
    src = {inv[k]: float(v) for k, v in walk["source"].items()}
    intr = {inv[k]: float(v) for k, v in walk["intermediary"].items()}
    lin = {c: src.get(c, 0.0) + intr.get(c, 0.0) for c in cands}
    total = value(set(cands))
    return {"players": cands, "phi": {c: float(phi[c]) for c in cands},
            "phi_linear": lin, "phi_hinge_correction": {c: float(phi[c] - lin[c]) for c in cands},
            "walk": {"source": src, "intermediary": intr},
            "total": float(total), "linear_total": float(sum(lin.values())),
            "additive_residual": float(total - sum(phi.values())),
            "hinge_active_hours": int(np.sum(S_obs[:, tk] < 0)), "L_obs": float(L_obs)}
