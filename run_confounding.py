#!/usr/bin/env python3
"""Confounding and factor sensitivity of the Oct-2025 main specification -> results/confounding.json (R7).

(1) Cinelli-Hazlett robustness values on the full design (intercept, own lag, parent stresses,
    parent flows, and optionally the market factor block Z_t), for the four combinations of
    own lag and factor. Each combination gives the median and IQR of the RV of all parent-stress
    coefficients and the 15 largest |t|. With the factor, every listed edge carries the benchmark
    bias of the factor block (vein/validation.ch_benchmark_bias).
(2) Factor sensitivity of the main specification: the ranking (VaR exported risk, point and
    coefficient-bootstrap intervals), the attribution shares (point and intervals) and the
    out-of-sample gains, with and without the market factor (AR+net vs AR+net+factor, and
    AR vs AR+factor).
F2 (leave-one-out lagged mean stress) is not run: the SCM and the OOS models take one exogenous
table shared by all entities, and F2 needs an entity-specific column.

Specification flags: vein/spec.py (main by default). Writes results/confounding.json.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

from vein import config, episode_fit as ef, fastscm as fs, oos, uncertainty as un, validation as val
from vein import spec as sp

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
BLOCK_LEN = 24
Q = 0.95
SEED_POINT = 7
SEED_BOOT = 20251010
SEED_ATTR = 20251011
TOP_CHANNELS = 10
TOP_RV = 15
OOS_BLOCKS = (6, 12, 24, 48)


def cinelli_block(ep, own: bool, with_factor: bool) -> dict:
    """RV summary of the full design for one combination of own lag and factor."""
    exog = ep.Z_fit if with_factor else None
    cs = val.confounding_sensitivity(ep.scm, ep.stress_fit, ep.flows_fit, exog=exog, own_lag=own)
    edges = []
    for r in cs["edges"]:
        row = {"edge": r["edge"], "coef": r["coef"], "t_stat": r["t_stat"],
               "robustness_value": r["robustness_value"]}
        if "ch_benchmark" in r:
            b = r["ch_benchmark"]
            row["ch_benchmark"] = {"bias": b["bias"], "bias_over_abs_coef":
                                   (b["bias"] / abs(b["coef"])) if b["coef"] else None,
                                   "r2_yz_given_dx": b["r2_yz_given_dx"],
                                   "r2_dz_given_x": b["r2_dz_given_x"], "df": b["df"],
                                   "se": b["se"]}
        edges.append(row)
    return {"own_lag": bool(own), "factor": bool(with_factor), "design": cs["design"],
            "exog_columns": cs["exog_columns"], "n_coefficients": cs["n_coefficients"],
            "rv_median": cs["rv_median"], "rv_iqr": cs["rv_iqr"], "top_by_abs_t": edges[:TOP_RV]}


def ranking_block(ep, with_factor: bool) -> dict:
    """Point and bootstrap ranking (VaR exported risk) of one specification."""
    point = fs.systemic_ranking_fast(ep.scm, ep.ev, ep.init, ep.s_star, n_sims=N_SIMS_POINT,
                                     seed=SEED_POINT, block_len=BLOCK_LEN, q=Q)
    point_E = point.set_index("entity").loc[ep.nodes, "exported_risk"].values
    E = un.ranking_draws(ep.scm, ep.stress_fit, ep.flows_fit, ep.ev, ep.s_vec, ep.init,
                         n_boot=N_BOOT, n_sims=N_SIMS, block_len=BLOCK_LEN, q=Q, seed=SEED_BOOT,
                         exog=ep.Z_fit, Z_ev=ep.Z_ev)
    summ = un.summarize_ranking(E, ep.nodes, point_E, n_top=6)
    order = sorted(ep.nodes, key=lambda e: summ["by_entity"][e]["rank_point"])
    return {"factor": with_factor, "entities": {e: {
        "exported_risk": float(point_E[ep.nodes.index(e)]),
        "rank_point": summ["by_entity"][e]["rank_point"],
        "exported_risk_ci95": summ["by_entity"][e]["exported_risk_ci95"],
        "rank_ci95": summ["by_entity"][e]["rank_ci95"],
        "p_top3": summ["by_entity"][e]["p_top3"]} for e in ep.nodes},
        "top6_order": order[:6], "spearman_vs_point": summ["spearman_vs_point"],
        "B": N_BOOT, "n_sims": N_SIMS, "seed_boot": SEED_BOOT, "block_len": BLOCK_LEN,
        "point_n_sims": N_SIMS_POINT, "point_seed": SEED_POINT}, E, point_E


def attribution_block(ep, with_factor: bool) -> dict:
    """Attribution shares of the event (point and coefficient-bootstrap intervals)."""
    mat = fs.attribution_matrix(ep.sys, ep.C, ep.S_obs, ep.S_prev0, ep.precrisis)
    nodes = ep.nodes
    draws = un.attribution_draws(ep.scm, ep.stress_fit, ep.flows_fit, ep.ev, ep.S_obs, ep.S_prev0,
                                 ep.precrisis, n_boot=N_BOOT, block_len=BLOCK_LEN, seed=SEED_ATTR,
                                 exog=ep.Z_fit, Z_ev=ep.Z_ev)
    pairs = [(i, j) for i in range(len(nodes)) for j in range(len(nodes))
             if i != j and mat["L_obs"][i, j] > 0]
    ranked = sorted(pairs, key=lambda p: -mat["share"][p[0], p[1]])[:TOP_CHANNELS]
    channels = []
    for i, j in ranked:
        sd = draws["share"][:, i, j]
        channels.append({"i": nodes[i], "j": nodes[j], "share": float(mat["share"][i, j]),
                         "attribution": float(mat["attr"][i, j]),
                         "share_ci95": ef.ci(sd),
                         "p_positive": float(np.mean(draws["attr"][:, i, j] > 0))})
    max_point = float(max([mat["share"][p] for p in pairs] or [0.0]))
    max_rep = np.array([max([draws["share"][r][p] for p in pairs] or [0.0]) for r in range(N_BOOT)])
    return {"factor": with_factor, "top_channels": channels,
            "max_share_point": max_point, "max_share_ci95": ef.ci(max_rep),
            "B": N_BOOT, "seed_attr": SEED_ATTR, "block_len": BLOCK_LEN,
            "pairs": [[nodes[i], nodes[j]] for i, j in ranked]}


def oos_block(ep, own_lag: bool, with_factor: bool) -> dict:
    """Out-of-sample gains of the models with and without the factor on the event hours."""
    specs = oos.main_specs(ep.graph["parents"], own_lag=own_lag, with_factor=with_factor)
    res = oos.rolling_one_step(ep.stress, ep.flows, ep.ev, specs,
                               exog=ep.Z if with_factor else None)
    pairs = [("ar_network", "ar"), ("ar_network", "mean"), ("ar", "mean")]
    if with_factor:
        pairs += [("ar_factor", "ar"), ("ar_network_factor", "ar_factor"),
                  ("ar_network_factor", "ar"), ("ar_factor", "mean"), ("ar_network_factor", "mean")]
    s = oos.summarize(res, pairs=pairs, blocks=OOS_BLOCKS, store_draws=False)
    gains = {}
    for key, v in s["pairs"].items():
        gains[key] = {"gain": v["gain"], "n_blocks": v["n_blocks"],
                      "ci95": {str(b): (None if v["ci95"][str(b)] is None else list(v["ci95"][str(b)]))
                               for b in OOS_BLOCKS}}
    return {"models": list(res["pred"].keys()), "pooled_r2_os": {m: s["pooled"][m]["r2_os"]
                                                                    for m in res["pred"] if m != "mean"},
            "gains": gains, "n_cells": s["n_cells"], "n_event_hours": s["n_event_hours"]}


def main():
    base = ef.load_episode("oct2025", own_lag=OWN_LAG, graph_window=GRAPH_WINDOW,
                           topk_window=TOPK_WINDOW, factor=True)
    nofac = ef.load_episode("oct2025", own_lag=OWN_LAG, graph_window=GRAPH_WINDOW,
                            topk_window=TOPK_WINDOW, factor=False, ctx=base.ctx)
    print(f"[1] {len(base.nodes)} entities, {len(base.est)} fit hours, {len(base.ev)} event hours")
    out = {"generated": dt.date.today().isoformat(), "data_backend": config.DATA_BACKEND,
           "spec": sp.record(SPEC), "own_lag": OWN_LAG, "graph_window": GRAPH_WINDOW,
           "topk_window": TOPK_WINDOW, "episode": "oct2025",
           "n_entities": len(base.nodes), "zero_stress_dropped": base.zero_stress_dropped,
           "n_fit_hours": int(len(base.est)), "n_event_hours": int(len(base.ev)),
           "factor_info": {"assets": list(base.factor.assets),
                           "loadings": {a: float(w) for a, w in base.factor.loadings.items()},
                           "sign": int(base.factor.sign), "explained_pc1": base.factor.explained,
                           "columns": list(base.Z.columns)}}

    print("[2] Cinelli-Hazlett RV: own lag x factor")
    out["cinelli_hazlett"] = {}
    for own in (True, False):
        for fac in (False, True):
            key = f"own_lag_{int(own)}__factor_{int(fac)}"
            out["cinelli_hazlett"][key] = cinelli_block(base, own, fac)

    print("[3] factor sensitivity: ranking and attribution with and without the factor")
    rk_nf, E_nf, pE_nf = ranking_block(nofac, False)
    rk_f, E_f, pE_f = ranking_block(base, True)
    at_nf = attribution_block(nofac, False)
    at_f = attribution_block(base, True)
    nodes = base.nodes
    rho_draws = np.array([ef.spearman(E_nf[r], E_f[r]) for r in range(N_BOOT)])
    top_nf = {c["i"] + "->" + c["j"] for c in at_nf["top_channels"]}
    top_f = {c["i"] + "->" + c["j"] for c in at_f["top_channels"]}
    out["factor_sensitivity"] = {
        "ranking_no_factor": rk_nf, "ranking_factor": rk_f,
        "spearman_point_no_factor_vs_factor": ef.spearman(pE_nf, pE_f),
        "spearman_draws_ci95": ef.ci(rho_draws),
        "attribution_no_factor": at_nf, "attribution_factor": at_f,
        "channels_only_no_factor": sorted(top_nf - top_f),
        "channels_only_factor": sorted(top_f - top_nf),
        "max_share_shift_point": at_f["max_share_point"] - at_nf["max_share_point"],
        "nodes": nodes}

    print("[4] out-of-sample gains with and without the factor")
    out["oos"] = {"no_factor": oos_block(nofac, OWN_LAG, False),
                  "factor": oos_block(base, OWN_LAG, True)}

    out["F2"] = {"status": "not run",
                 "reason": "the SCM and the OOS models take one exogenous table shared by all "
                           "entities; F2 (leave-one-out lagged mean stress) needs an entity-specific "
                           "column (vein/factors.leave_one_out_mean_lag)"}
    (RESULTS / "confounding.json").write_text(json.dumps(out, indent=2, default=float))
    print("WROTE results/confounding.json")


if __name__ == "__main__":
    main()
