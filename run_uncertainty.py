#!/usr/bin/env python3
"""Sampling uncertainty for the hourly evaluation -> results/uncertainty.json (+ uncertainty_draws.npz).

Reads the same cached hourly context as run_best.py (vein/pipeline.py), fits the SCM on the
pre-event hours and reports, with intervals:
  * the OC-CoVaR ranking (VaR, q = 0.95): point estimate (2000 paths), Monte Carlo error (20 seeds
    of 500 paths) and coefficient-bootstrap intervals of the exported risk and rank;
  * the expected-shortfall ranking (measure="es"): point Spearman against the VaR ranking, top six,
    and the coefficient-bootstrap intervals (the same replicates as the VaR draws);
  * the event-window intervals: moving-block bootstrap of the shock paths at fixed coefficients,
    with 12 h blocks (main) and 6 h and 24 h blocks (alternatives);
  * the per-entity coefficient table from the coefficient bootstrap: rho_i, the sum of the parent
    coefficients, and the number of a_ip whose interval excludes zero, with the spectral radius;
  * the counterfactual attribution of the top channels and the named channels;
  * the Shapley split of the Bybit loss under both games: the clamp game (hinge value phi, linear
    value beta_k) and the propagate game of Prop 4 (phi, linear part, source and intermediary
    credit), with 3 candidates (Binance, Coinbase, Bitfinex) and over all Bybit parents
    (exact subsets, at most 10 players);
  * in-sample R^2 of each equation.
Coefficient draws: 300 joint circular-block pairs bootstrap replicates of the fit-window rows
(24 h blocks) with a ridge refit (alpha=1). s* is the fit-window 95th percentile, fixed.
The specification flags (own lag, ex-ante graph and top-k) are in the flag block below.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

from vein import analytics as an, config, fastscm as fs, hourly_stress as hs, pipeline as pl, risk
from vein import spec as sp, uncertainty as un
from vein.scm import StructuralCausalModel

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)

# ---- specification flags (revision R1 main specification; see vein/spec.py) ----
_F = sp.flags()
OWN_LAG = _F["own_lag"]
GRAPH_WINDOW = _F["graph_window"]
TOPK_WINDOW = _F["topk_window"]
SPEC = {"own_lag": OWN_LAG, "graph_window": GRAPH_WINDOW, "topk_window": TOPK_WINDOW,
        "retail_mode": "aggregate"}

N_BOOT = 300
N_SIMS = 500
N_SIMS_POINT = 2000
N_REP_MC = 20
BLOCK_LEN = 24                  # coefficient bootstrap block length (hours)
EVENT_BLOCK_MAIN = 12           # event-window block length of the main intervals (hours)
EVENT_BLOCKS_ALT = (6, 24)      # alternatives
N_EVENT_BOOT = 300
Q = 0.95
SEED_BOOT = 20251010
SEED_ATTR = 20251011
SEED_POINT = 7
SEED_EVENT = 20251012
S_STAR_Q = 0.95
TOP_CHANNELS = 10
NAMED_CHANNELS = [("Binance", "Bybit"), ("Ethena", "Aave"), ("Ethena", "Binance"), ("Lido", "Aave")]
SHAPLEY_TARGET = "Bybit"
SHAPLEY_CANDS = ["Binance", "Coinbase", "Bitfinex"]
SHAPLEY_ALL_MAX = 10            # exact subset game over all parents when at most this many


def ci(x, lo=0.025, hi=0.975):
    x = np.asarray(x, dtype=float)
    return [float(np.quantile(x, lo)), float(np.quantile(x, hi))]


def excludes_zero(c) -> bool:
    return bool(c[0] > 0 or c[1] < 0)


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    v = spearmanr(a, b).statistic
    return float(v) if np.isfinite(v) else float("nan")


def event_window_draws(sys_point, C, init, s_vec, block_len: int) -> np.ndarray:
    """Exported risk (VaR) over N_EVENT_BOOT moving-block shock draws at the point coefficients."""
    T = np.asarray(C).shape[0]
    out = []
    for r in range(N_EVENT_BOOT):
        rows = fs.shock_rows(sys_point.resid.shape[0], T, N_SIMS, block_len,
                             np.random.default_rng([SEED_EVENT, block_len, r]))
        out.append(fs.exported_risk(sys_point, C, init, s_vec, rows, Q)[0])
    return np.array(out)


def main():
    ctx = pl.build_hourly_context(k=12, graph_window=GRAPH_WINDOW, topk_window=TOPK_WINDOW,
                                  retail_mode="aggregate", own_lag=OWN_LAG)
    stress, flows, graph = ctx.stress, ctx.flows, ctx.graph
    EV0, EV1 = pl.EVENT_START, pl.EVENT_END
    fit_mask = stress.index < EV0
    est = stress.index[fit_mask]
    hs.assert_nonzero_stress(stress, est)
    stress_fit = stress.loc[est]
    flows_fit = flows[flows.day < EV0]
    scm = StructuralCausalModel(graph, alpha=1.0, own_lag=OWN_LAG).fit(stress_fit, flows_fit).set_flows(flows)
    nodes = list(scm.stress_cols)
    sys = fs.from_scm(scm)
    ev = list(stress.index[(stress.index >= EV0) & (stress.index <= EV1)])
    pos0 = stress.index.get_loc(ev[0])
    S_prev0 = stress.iloc[pos0 - 1][nodes].values.astype(float)
    init = {e: float(S_prev0[i]) for i, e in enumerate(nodes)}
    s_star = risk.fit_window_s_star(stress, est, S_STAR_Q)
    s_vec = np.array([s_star[e] for e in nodes])
    precrisis = stress_fit.median()[nodes].values.astype(float)
    S_obs = stress.loc[ev, nodes].values.astype(float)
    C = fs.drift(sys, fs.log_flows(scm, ev))
    print(f"[1] {len(nodes)} entities, {len(est)} fit hours, {len(ev)} event hours, own_lag={OWN_LAG}")

    # ------------------------------------------------------------ ranking (VaR and ES)
    print("[2] point ranking (VaR, ES) and Monte Carlo error")
    point = fs.systemic_ranking_fast(scm, ev, init, s_star, n_sims=N_SIMS_POINT,
                                     seed=SEED_POINT, block_len=BLOCK_LEN, q=Q)
    point_E = point.set_index("entity").loc[nodes, "exported_risk"].values
    point_es = fs.systemic_ranking_fast(scm, ev, init, s_star, n_sims=N_SIMS_POINT,
                                        seed=SEED_POINT, block_len=BLOCK_LEN, q=Q, measure="es")
    point_ES = point_es.set_index("entity").loc[nodes, "exported_risk"].values
    mc = un.mc_error(sys, C, S_prev0, s_vec, n_rep=N_REP_MC, n_sims=N_SIMS,
                     block_len=BLOCK_LEN, seed0=1000)
    print("[3] coefficient bootstrap: ranking (VaR, ES), coefficients, Shapley games")
    E_all = un.ranking_draws(scm, stress_fit, flows_fit, ev, s_vec, init, n_boot=N_BOOT,
                             n_sims=N_SIMS, block_len=BLOCK_LEN, q=Q, seed=SEED_BOOT)
    E_es = un.ranking_draws(scm, stress_fit, flows_fit, ev, s_vec, init, n_boot=N_BOOT,
                            n_sims=N_SIMS, block_len=BLOCK_LEN, q=Q, seed=SEED_BOOT, measure="es")
    summ = un.summarize_ranking(E_all, nodes, point_E)
    summ_es = un.summarize_ranking(E_es, nodes, point_ES)
    rank_point = {e: int(summ["by_entity"][e]["rank_point"]) for e in nodes}
    rank_point_es = {e: int(summ_es["by_entity"][e]["rank_point"]) for e in nodes}
    rho_var_es = np.array([spearman(E_all[r], E_es[r]) for r in range(N_BOOT)])
    spearman_var_es_point = spearman(point_E, point_ES)

    # ------------------------------------------------------------ one loop over the bootstrap refits
    # same seed and row draws as ranking_draws / bootstrap_systems; coefficients, Shapley games
    target_i = nodes.index(SHAPLEY_TARGET) if SHAPLEY_TARGET in nodes else None
    bybit_parents = [p for p in scm.coef_[SHAPLEY_TARGET]["parents"] if p in nodes] if target_i is not None else []
    cands3 = [c for c in SHAPLEY_CANDS if c in nodes]
    A_draws, sr_draws = [], []
    clamp_v, clamp_tot, beta_v = [], [], []
    prop3, prop3_lin, prop3_src, prop3_int, prop3_tot, prop3_L = [], [], [], [], [], []
    propA, propA_lin, propA_src, propA_int, propA_tot, propA_L = [], [], [], [], [], []
    for r, rows, sys_r, C_r in un.bootstrap_systems(scm, stress_fit, flows_fit, ev, N_BOOT,
                                                    SEED_BOOT, BLOCK_LEN):
        A_draws.append(sys_r.A)
        sr_draws.append(an.spectral_radius(sys_r.A))
        if target_i is None:
            continue
        sh = un.shapley_clamp(sys_r, C_r, S_obs, S_prev0, precrisis, SHAPLEY_TARGET, cands3)
        clamp_v.append([sh["values"][c] for c in cands3])
        clamp_tot.append(sh["additive_residual"])
        bl = un.clamp_linear_values(sys_r, S_obs, precrisis, SHAPLEY_TARGET, cands3)
        beta_v.append([bl[c] for c in cands3])
        pr = un.shapley_propagate(sys_r, C_r, S_obs, S_prev0, precrisis, SHAPLEY_TARGET, cands3)
        prop3.append([pr["phi"][c] for c in cands3])
        prop3_lin.append([pr["phi_linear"][c] for c in cands3])
        prop3_src.append([pr["walk"]["source"][c] for c in cands3])
        prop3_int.append([pr["walk"]["intermediary"][c] for c in cands3])
        prop3_tot.append(pr["total"])
        prop3_L.append(pr["L_obs"])
        if bybit_parents:
            pa = un.shapley_propagate(sys_r, C_r, S_obs, S_prev0, precrisis, SHAPLEY_TARGET, bybit_parents)
            propA.append([pa["phi"][c] for c in bybit_parents])
            propA_lin.append([pa["phi_linear"][c] for c in bybit_parents])
            propA_src.append([pa["walk"]["source"][c] for c in bybit_parents])
            propA_int.append([pa["walk"]["intermediary"][c] for c in bybit_parents])
            propA_tot.append(pa["total"])
            propA_L.append(pa["L_obs"])
    A_draws = np.array(A_draws)
    sr_draws = np.array(sr_draws)

    # ------------------------------------------------------------ coefficient table
    print("[4] coefficient table (rho_i, sum of a_ip, sign-stable edges)")
    pos = {e: i for i, e in enumerate(nodes)}
    edges = []
    per_entity = {}
    for i, e in enumerate(nodes):
        pars = [p for p in scm.coef_[e]["parents"] if p in pos]
        rho_c = ci(A_draws[:, i, i])
        sum_draw = A_draws[:, i, [pos[p] for p in pars]].sum(axis=1) if pars else np.zeros(len(A_draws))
        sum_point = float(sys.A[i, [pos[p] for p in pars]].sum()) if pars else 0.0
        n_excl = 0
        for p in pars:
            c = ci(A_draws[:, i, pos[p]])
            ex = excludes_zero(c)
            n_excl += int(ex)
            edges.append({"parent": p, "child": e, "a_point": float(sys.A[i, pos[p]]),
                          "a_ci95": c, "ci_excludes_zero": ex})
        per_entity[e] = {"rho_point": float(sys.A[i, i]), "rho_ci95": rho_c,
                         "n_parents": len(pars), "sum_parent_a_point": sum_point,
                         "sum_parent_a_ci95": ci(sum_draw) if pars else [0.0, 0.0],
                         "n_a_ci_excludes_zero": n_excl}
    spectral_point = float(an.spectral_radius(sys.A))
    coefficients = {
        "own_lag": OWN_LAG,
        "per_entity": per_entity,
        "edges": edges,
        "n_edges": len(edges),
        "n_edges_ci_excludes_zero": int(sum(e["ci_excludes_zero"] for e in edges)),
        "spectral_radius_A": {"point": spectral_point, "ci95": ci(sr_draws),
                              "n_draws_ge_1": int(np.sum(sr_draws >= 1.0))},
        "rho_range_point": [float(min(sys.A[i, i] for i in range(len(nodes)))),
                            float(max(sys.A[i, i] for i in range(len(nodes))))],
        "note": "coefficient bootstrap, 24 h blocks, B = %d, ridge alpha = 1; sum over the graph "
                "parents of each entity" % N_BOOT,
    }

    # ------------------------------------------------------------ event-window intervals
    print("[5] event-window shock-path intervals (12 h main, 6 h and 24 h alternatives)")
    event = {"main_block_len_h": EVENT_BLOCK_MAIN, "n_boot": N_EVENT_BOOT, "n_sims": N_SIMS,
             "coefficients": "fixed at the point estimate; shocks are moving-block draws of the "
                             "fit residuals",
             "by_block_len": {}}
    event_E = {}
    for bl in (EVENT_BLOCK_MAIN,) + EVENT_BLOCKS_ALT:
        E_ev = event_window_draws(sys, C, init, s_star, bl)
        event_E[bl] = E_ev
        s = un.summarize_ranking(E_ev, nodes, point_E, n_top=6)
        event["by_block_len"][str(bl)] = {
            "n_blocks_in_event_window": int(np.ceil(len(ev) / bl)),
            "exported_risk_ci95": {e: s["by_entity"][e]["exported_risk_ci95"] for e in nodes},
            "rank_ci95": {e: s["by_entity"][e]["rank_ci95"] for e in nodes},
            "p_top3": {e: s["by_entity"][e]["p_top3"] for e in nodes},
            "spearman_vs_point": s["spearman_vs_point"]}

    # ------------------------------------------------------------ attribution
    print("[6] attribution and its bootstrap")
    mat = fs.attribution_matrix(sys, C, S_obs, S_prev0, precrisis)
    draws = un.attribution_draws(scm, stress_fit, flows_fit, ev, S_obs, S_prev0, precrisis,
                                 n_boot=N_BOOT, block_len=BLOCK_LEN, seed=SEED_ATTR)
    pairs = [(i, j) for i in range(len(nodes)) for j in range(len(nodes))
             if i != j and mat["L_obs"][i, j] > 0]
    ranked = sorted(pairs, key=lambda p: -mat["share"][p[0], p[1]])[:TOP_CHANNELS]
    chosen = [(p, "top10") for p in ranked]
    for a, b in NAMED_CHANNELS:
        if a in nodes and b in nodes:
            p = (nodes.index(a), nodes.index(b))
            if p not in ranked:
                chosen.append((p, "named"))
    channels = []
    for (i, j), how in chosen:
        ad, sd = draws["attr"][:, i, j], draws["share"][:, i, j]
        channels.append({"i": nodes[i], "j": nodes[j], "attribution": float(mat["attr"][i, j]),
                         "share": float(mat["share"][i, j]),
                         "L_observed": float(mat["L_obs"][i, j]),
                         "attribution_ci95": ci(ad), "share_ci95": ci(sd),
                         "p_positive": float(np.mean(ad > 0)), "selected_by": how,
                         "share_boot_median": float(np.median(sd)),
                         "share_ci_contains_point": bool(ci(sd)[0] <= mat["share"][i, j] <= ci(sd)[1])})
    max_point = float(max([mat["share"][p] for p in pairs] or [0.0]))
    max_rep = np.array([max([draws["share"][r][p] for p in pairs] or [0.0])
                        for r in range(N_BOOT)])
    r2_point = un.r2_in_sample(sys, stress_fit)
    r2_orig = {e: [draws["r2"][r][e] for r in range(N_BOOT)] for e in nodes}
    r2_own = {e: [draws["r2_own"][r][e] for r in range(N_BOOT)] for e in nodes}
    r2_report = {}
    for e in nodes:
        own, orig = np.array(r2_own[e]), np.array(r2_orig[e])
        optimism = float(np.nanmean(own - orig))
        r2_report[e] = {
            "point": r2_point[e],
            # percentile interval of the in-sample R^2 statistic recomputed on each resample
            "ci95": ci(own[np.isfinite(own)]),
            "boot_mean_own": float(np.nanmean(own)),
            "optimism": optimism,
            "point_optimism_corrected": float(r2_point[e] - optimism),
            # percentile interval of point - (own - orig) over replicates (Efron-Tibshirani optimism)
            "optimism_corrected_ci95": ci(r2_point[e] - (own - orig)[np.isfinite(own - orig)]),
            "point_in_ci95": bool(ci(own[np.isfinite(own)])[0] - 1e-9 <= r2_point[e]
                                  <= ci(own[np.isfinite(own)])[1] + 1e-9),
            # diagnostic only: refit coefficients scored on the original rows
            "refit_on_original_rows_ci95": ci(orig[np.isfinite(orig)]),
        }

    # ------------------------------------------------------------ Shapley games for Bybit
    print("[7] Shapley games for Bybit")
    shap = None
    if target_i is not None:
        Lp = None
        point_clamp = un.shapley_clamp(sys, C, S_obs, S_prev0, precrisis, SHAPLEY_TARGET, cands3)
        point_beta = un.clamp_linear_values(sys, S_obs, precrisis, SHAPLEY_TARGET, cands3)
        pr_point = un.shapley_propagate(sys, C, S_obs, S_prev0, precrisis, SHAPLEY_TARGET, cands3)
        pa_point = un.shapley_propagate(sys, C, S_obs, S_prev0, precrisis, SHAPLEY_TARGET, bybit_parents)
        Lp = pr_point["L_obs"]
        cv, bv = np.array(clamp_v), np.array(beta_v)
        p3, p3l = np.array(prop3), np.array(prop3_lin)
        p3s, p3i = np.array(prop3_src), np.array(prop3_int)
        pa_arr, pal = np.array(propA), np.array(propA_lin)
        pas, pai = np.array(propA_src), np.array(propA_int)
        Lb = np.array(prop3_L)

        def block(points, draws_, names, Lobs_point, extra=None):
            d = {"players": names,
                 "point": {c: float(points[c]) for c in names},
                 "ci95": {c: ci(draws_[:, k]) for k, c in enumerate(names)},
                 "share_of_L_obs_point": {c: float(points[c] / Lobs_point) for c in names}}
            if extra:
                d.update(extra)
            return d

        clamp_block = block({c: point_clamp["values"][c] for c in cands3}, cv, cands3, Lp)
        clamp_block["additive_residual_max"] = float(max([abs(point_clamp["additive_residual"])] +
                                                        [abs(x) for x in clamp_tot]))
        beta_block = block(point_beta, bv, cands3, Lp)
        prop_block = block(pr_point["phi"], p3, cands3, Lp, {
            "linear_point": {c: float(pr_point["phi_linear"][c]) for c in cands3},
            "linear_ci95": {c: ci(p3l[:, k]) for k, c in enumerate(cands3)},
            "hinge_correction_point": {c: float(pr_point["phi_hinge_correction"][c]) for c in cands3},
            "source_credit_point": {c: float(pr_point["walk"]["source"][c]) for c in cands3},
            "source_credit_ci95": {c: ci(p3s[:, k]) for k, c in enumerate(cands3)},
            "intermediary_credit_point": {c: float(pr_point["walk"]["intermediary"][c]) for c in cands3},
            "intermediary_credit_ci95": {c: ci(p3i[:, k]) for k, c in enumerate(cands3)},
            "total_point": float(pr_point["total"]),
            "total_ci95": ci(np.array(prop3_tot)),
            "additive_residual_point": float(pr_point["additive_residual"]),
            "hinge_active_hours": int(pr_point["hinge_active_hours"])})
        all_block = None
        if bybit_parents:
            all_block = block(pa_point["phi"], pa_arr, bybit_parents, Lp, {
                "n_players": len(bybit_parents),
                "n_subsets": 2 ** len(bybit_parents),
                "exact_subsets": bool(len(bybit_parents) <= SHAPLEY_ALL_MAX),
                "linear_point": {c: float(pa_point["phi_linear"][c]) for c in bybit_parents},
                "linear_ci95": {c: ci(pal[:, k]) for k, c in enumerate(bybit_parents)},
                "source_credit_point": {c: float(pa_point["walk"]["source"][c]) for c in bybit_parents},
                "source_credit_ci95": {c: ci(pas[:, k]) for k, c in enumerate(bybit_parents)},
                "intermediary_credit_point": {c: float(pa_point["walk"]["intermediary"][c]) for c in bybit_parents},
                "intermediary_credit_ci95": {c: ci(pai[:, k]) for k, c in enumerate(bybit_parents)},
                "total_point": float(pa_point["total"]),
                "total_ci95": ci(np.array(propA_tot)),
                "L_observed_point": float(pa_point["L_obs"]),
                "L_observed_ci95": ci(np.array(propA_L))})
        shap = {"target": SHAPLEY_TARGET, "candidates": cands3, "L_observed_point": float(Lp),
                "L_observed_ci95": ci(Lb),
                "clamp_hinge": clamp_block,
                "clamp_linear_beta": beta_block,
                "propagate": prop_block,
                "propagate_all_parents": all_block,
                # legacy keys (clamp hinge, 3 candidates)
                "point": {c: float(point_clamp["values"][c]) for c in cands3},
                "ci95": {c: ci(cv[:, k]) for k, c in enumerate(cands3)},
                "additive_residual_max": clamp_block["additive_residual_max"]}

    # ------------------------------------------------------------ output
    ranking = {
        "point": [{"entity": e, "exported_risk": float(point_E[i]), "rank": rank_point[e],
                   "mc_se": float(mc["se_point"][i])} for i, e in
                  sorted(enumerate(nodes), key=lambda t: rank_point[t[1]])],
        "mc_error": {"n_rep": N_REP_MC, "n_sims": N_SIMS,
                     "sd_by_entity": {e: float(mc["sd"][i]) for i, e in enumerate(nodes)},
                     "se_point_by_entity": {e: float(mc["se_point"][i]) for i, e in enumerate(nodes)}},
        "by_entity": summ["by_entity"],
        "pairwise_top6": summ["pairwise_top6"],
        "spearman_vs_point": summ["spearman_vs_point"],
        "external_validity": {"p_all_transmitters_above_absorbers":
                              summ["external_validity"]["p_all_transmitters_above_absorbers"],
                              "mean_concordance": summ["external_validity"]["mean_concordance"],
                              "transmitters": summ["external_validity"]["transmitters"],
                              "absorbers": summ["external_validity"]["absorbers"]},
        "expected_shortfall": {
            "measure": "es", "q": Q,
            "point": [{"entity": e, "exported_risk_es": float(point_ES[i]),
                       "rank_es": rank_point_es[e], "rank_var": rank_point[e]} for i, e in
                      sorted(enumerate(nodes), key=lambda t: rank_point_es[t[1]])],
            "top6_point": [e for e in sorted(nodes, key=lambda x: rank_point_es[x])[:6]],
            "spearman_es_vs_var_point": float(spearman_var_es_point),
            "spearman_es_vs_var_bootstrap": {"mean": float(np.nanmean(rho_var_es)),
                                             "ci95": ci(rho_var_es[np.isfinite(rho_var_es)])},
            "by_entity_bootstrap": summ_es["by_entity"],
            "top6_pairwise_bootstrap": summ_es["pairwise_top6"]},
    }

    settings = {"n_boot": N_BOOT, "n_sims": N_SIMS, "n_sims_point": N_SIMS_POINT,
                "block_len": BLOCK_LEN, "block_unit": "hours", "q": Q,
                "seed_boot": SEED_BOOT, "seed_attr": SEED_ATTR, "seed_point": SEED_POINT,
                "seed_event": SEED_EVENT,
                "coefficients": "joint circular-block pairs bootstrap of fit-window rows, ridge refit alpha=1; replicate shock pool = residuals of the drawn rows",
                "s_star": f"fixed: fit-window {S_STAR_Q} quantile",
                "event_window": [str(ev[0]), str(ev[-1])],
                "fit_window": [str(est[0]), str(est[-1])], "n_fit_rows": int(len(est)),
                "shapley_candidates_clamp_propagate": cands3,
                "shapley_all_parents": bybit_parents,
                "shapley_bootstrap": {"B": N_BOOT, "seed": SEED_BOOT,
                                      "note": "same replicates as the ranking bootstrap"}}
    out = {
        "generated": dt.date.today().isoformat(),
        "data_backend": config.DATA_BACKEND,
        "spec": sp.record(SPEC),
        "own_lag": OWN_LAG,
        "graph_window": GRAPH_WINDOW,
        "topk_window": TOPK_WINDOW,
        "settings": settings,
        "ranking": ranking,
        "coefficients": coefficients,
        "event_window": event,
        "attribution": {
            "channels": channels,
            "note": "top10 selected on point estimate; CIs not selection-adjusted; attribution uses the observed event path (full abduction), so its intervals come from the 24 h coefficient bootstrap",
            "max_share": {"point": max_point, "ci95": ci(max_rep)},
            "r2_in_sample": r2_report,
            "r2_note": ("ci95 = percentile interval of the in-sample R^2 recomputed on each bootstrap "
                        "resample (refit on the resample, scored on the resample). It covers the "
                        "point but sits above it: a refit scored on its own resample is optimistic by "
                        "`optimism` (mean of own minus original-rows R^2), so the honest level is "
                        "point_optimism_corrected with optimism_corrected_ci95; see oos_r2.json for "
                        "out-of-sample R^2. The earlier interval (refit scored on the original rows) "
                        "sat below the point by the same optimism and is kept as "
                        "refit_on_original_rows_ci95 (diagnostic only)."),
            "shapley_bybit": shap,
        },
    }
    (RESULTS / "uncertainty.json").write_text(json.dumps(out, indent=2, default=float))
    np.savez_compressed(RESULTS / "uncertainty_draws.npz",
                        ranking_var_draws=E_all, ranking_es_draws=E_es,
                        coef_A_draws=A_draws, spectral_radius_draws=sr_draws,
                        attr_L_obs_draws=draws["L_obs"], attr_draws=draws["attr"],
                        attr_share_draws=draws["share"],
                        event_var_12h_draws=event_E[EVENT_BLOCK_MAIN],
                        event_var_6h_draws=event_E[6], event_var_24h_draws=event_E[24],
                        shapley_clamp_phi_draws=cv if target_i is not None else np.zeros((0, 0)),
                        shapley_beta_draws=bv if target_i is not None else np.zeros((0, 0)),
                        shapley_propagate_phi_draws=p3 if target_i is not None else np.zeros((0, 0)),
                        shapley_propagate_all_phi_draws=pa_arr if (target_i is not None and bybit_parents) else np.zeros((0, 0)),
                        nodes=np.array(nodes), cands3=np.array(cands3),
                        bybit_parents=np.array(bybit_parents))
    print(f"WROTE {RESULTS / 'uncertainty.json'} and {RESULTS / 'uncertainty_draws.npz'}")


if __name__ == "__main__":
    main()
