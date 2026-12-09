#!/usr/bin/env python3
"""Uncertainty decomposition (plan 3.9) and block-length grid for the Oct-2025 main specification.

Writes results/uncertainty_decomposition.json and results/blocklen.json (R11).

Decomposition, per statistic (top-6 exported risk E_i, top-6 ranks, max attribution share,
the Bybit Shapley values in both games, and the out-of-sample gain of the network over AR):
  shock        Monte Carlo SD over 20 seeds at fixed coefficients (500 paths); exactly zero for the
               attribution shares and the Shapley values, which are deterministic under full abduction
  parameter    variance of the coefficient bootstrap (B = 300, 24 h blocks) minus the shock variance
               (for E_i); for the shares and Shapley values, the bootstrap variance
  s*           variance with s* resampled in each replicate minus the variance with s* fixed
  graph        point estimates under the graph and top-k variants side by side (top-k 10 and 15,
               min_usd 1e4 and 1e6, no-Tier-0 labels), summarised by the range across variants
  event        SD across the moving-block shock draws at block lengths 6, 12 and 24 h (point
               coefficients)
ΔR2_OS has no parameter component (the expanding-window refits use the data directly); its
interval uncertainty is the event-hour block bootstrap at 6, 12, 24 and 48 h.

blocklen.json: the coefficient bootstrap (B = 200) of the rank CIs of the top 3, the max-share
interval and the Shapley intervals at block lengths 6, 12, 24 and 48 h, and the out-of-sample gain
intervals at the same lengths. The Bybit all-parents propagate game is not repeated in the grid.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

from vein import config, episode_fit as ef, fastscm as fs, oos, uncertainty as un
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
N_BOOT_GRID = 200
N_SIMS = 500
N_SIMS_POINT = 2000
N_REP_MC = 20
N_EVENT_BOOT = 300
Q = 0.95
SEED_POINT = 7
SEED_BOOT = 20251010
SEED_ATTR = 20251011
SEED_EVENT = 20251012
TARGET = "Bybit"
CANDS = ["Binance", "Coinbase", "Bitfinex"]
TOP_N = 6
EVENT_BLOCKS = (6, 12, 24)
BOOT_BLOCKS = (6, 12, 24, 48)
GRAPH_VARIANTS = {"topk10": {"k": 10}, "topk15": {"k": 15}, "min_usd_1e4": {"min_usd": 1e4},
                  "min_usd_1e6": {"min_usd": 1e6}, "no_tier0": {"label_variant": "no_tier0"}}


def point_state(ep):
    """Point ranking (VaR), attribution and Shapley values of an episode fit."""
    point = fs.systemic_ranking_fast(ep.scm, ep.ev, ep.init, ep.s_star, n_sims=N_SIMS_POINT,
                                     seed=SEED_POINT, block_len=24, q=Q)
    E = point.set_index("entity").loc[ep.nodes, "exported_risk"].to_numpy(dtype=float)
    mat = fs.attribution_matrix(ep.sys, ep.C, ep.S_obs, ep.S_prev0, ep.precrisis)
    pairs = [(i, j) for i in range(len(ep.nodes)) for j in range(len(ep.nodes))
             if i != j and mat["L_obs"][i, j] > 0]
    max_share = float(max([mat["share"][p] for p in pairs] or [0.0]))
    out = {"E": E, "max_share": max_share, "nodes": ep.nodes, "pairs": pairs}
    if TARGET in ep.nodes:
        cands = [c for c in CANDS if c in ep.nodes]
        sh = un.shapley_clamp(ep.sys, ep.C, ep.S_obs, ep.S_prev0, ep.precrisis, TARGET, cands)
        bl = un.clamp_linear_values(ep.sys, ep.S_obs, ep.precrisis, TARGET, cands)
        pr = un.shapley_propagate(ep.sys, ep.C, ep.S_obs, ep.S_prev0, ep.precrisis, TARGET, cands)
        out["shapley"] = {"cands": cands, "clamp_hinge": [sh["values"][c] for c in cands],
                          "clamp_linear_beta": [bl[c] for c in cands],
                          "propagate_phi": [pr["phi"][c] for c in cands]}
    return out


def shapley_draws(ep, block_len: int, n_boot: int, seed: int):
    """Bootstrap draws of the three Bybit quantities (clamp hinge, clamp linear, propagate)."""
    cands = [c for c in CANDS if c in ep.nodes]
    cl, bl_, pr = [], [], []
    for r, rows, sys_r, C_r in un.bootstrap_systems(ep.scm, ep.stress_fit, ep.flows_fit, ep.ev,
                                                    n_boot, seed, block_len):
        sh = un.shapley_clamp(sys_r, C_r, ep.S_obs, ep.S_prev0, ep.precrisis, TARGET, cands)
        cl.append([sh["values"][c] for c in cands])
        b = un.clamp_linear_values(sys_r, ep.S_obs, ep.precrisis, TARGET, cands)
        bl_.append([b[c] for c in cands])
        p = un.shapley_propagate(sys_r, C_r, ep.S_obs, ep.S_prev0, ep.precrisis, TARGET, cands)
        pr.append([p["phi"][c] for c in cands])
    return cands, np.array(cl), np.array(bl_), np.array(pr)


def event_draws(sys, C, init, s_vec, block_len: int, n: int) -> np.ndarray:
    T = np.asarray(C).shape[0]
    return np.array([fs.exported_risk(sys, C, init, s_vec,
                                      fs.shock_rows(sys.resid.shape[0], T, N_SIMS, block_len,
                                                    np.random.default_rng([SEED_EVENT, block_len, r])),
                                      Q)[0] for r in range(n)])


def max_share_draws(share, pairs) -> np.ndarray:
    """Largest attribution share over the point pairs, per bootstrap replicate."""
    return np.array([max([share[r][i, j] for i, j in pairs] or [0.0]) for r in range(share.shape[0])])


def main():
    ep = ef.load_episode("oct2025", own_lag=OWN_LAG, graph_window=GRAPH_WINDOW,
                         topk_window=TOPK_WINDOW, factor=False)
    nodes = ep.nodes
    print(f"[1] {len(nodes)} entities; point state", flush=True)
    base = point_state(ep)
    E0 = base["E"]
    rank0 = {n: int(r) for r, n in enumerate([nodes[k] for k in np.argsort(-E0, kind="stable")], 1)}
    top_names = [n for n, _ in sorted(rank0.items(), key=lambda kv: kv[1])][:TOP_N]

    print("[2] MC shock SD at 500 paths (20 seeds, fixed coefficients)", flush=True)
    mc = un.mc_error(ep.sys, ep.C, ep.S_prev0, ep.s_vec, n_rep=N_REP_MC, n_sims=N_SIMS,
                     block_len=24, seed0=1000)
    shock_var = {n: float(mc["sd"][k] ** 2) for k, n in enumerate(nodes)}

    print("[3] coefficient bootstrap (B=300, 24 h) for E: VaR, and s* fixed/resampled", flush=True)
    E_fix = un.ranking_draws(ep.scm, ep.stress_fit, ep.flows_fit, ep.ev, ep.s_vec, ep.init,
                             n_boot=N_BOOT, n_sims=N_SIMS, block_len=24, q=Q, seed=SEED_BOOT,
                             s_star_mode="fixed")
    E_res = un.ranking_draws(ep.scm, ep.stress_fit, ep.flows_fit, ep.ev, ep.s_vec, ep.init,
                             n_boot=N_BOOT, n_sims=N_SIMS, block_len=24, q=Q, seed=SEED_BOOT,
                             s_star_mode="resample", s_star_q=0.95)
    var_fix = E_fix.var(axis=0, ddof=1)
    var_res = E_res.var(axis=0, ddof=1)

    print("[4] attribution and Shapley bootstrap (B=300, 24 h)", flush=True)
    draws = un.attribution_draws(ep.scm, ep.stress_fit, ep.flows_fit, ep.ev, ep.S_obs, ep.S_prev0,
                                 ep.precrisis, n_boot=N_BOOT, block_len=24, seed=SEED_ATTR)
    max_rep = max_share_draws(draws["share"], base["pairs"])
    cands, cl_d, bl_d, pr_d = shapley_draws(ep, 24, N_BOOT, SEED_BOOT)

    print("[5] graph construction variants (point estimates)", flush=True)
    graph_point = {}
    for name, kw in GRAPH_VARIANTS.items():
        try:
            epv = ef.load_episode("oct2025", own_lag=OWN_LAG, graph_window=GRAPH_WINDOW,
                                  topk_window=TOPK_WINDOW, factor=False, **kw)
            bv = point_state(epv)
            graph_point[name] = {"n_entities": len(epv.nodes), "n_edges": len(epv.graph["edges"]),
                                 "E": {n: float(bv["E"][k]) for k, n in enumerate(epv.nodes)},
                                 "max_share": bv["max_share"], "shapley": bv.get("shapley")}
        except Exception as ex:  # noqa: BLE001
            graph_point[name] = {"status": "not computed", "reason": str(ex)}
        print("   ", name, graph_point[name].get("n_entities"), flush=True)

    print("[6] event-window block shock draws (6, 12, 24 h)", flush=True)
    event_sd = {}
    for bl in EVENT_BLOCKS:
        Eb = event_draws(ep.sys, ep.C, ep.init, ep.s_vec, bl, N_EVENT_BOOT)
        event_sd[str(bl)] = {n: float(Eb[:, k].std(ddof=1)) for k, n in enumerate(nodes)}

    print("[7] out-of-sample gain (network over AR) and its event-hour block draws", flush=True)
    specs = oos.main_specs(ep.graph["parents"], own_lag=OWN_LAG, with_factor=False)
    res = oos.rolling_one_step(ep.stress, ep.flows, ep.ev, specs)
    s_oos = oos.summarize(res, B=2000, pairs=[("ar_network", "ar")], blocks=BOOT_BLOCKS, store_draws=True)
    prs = s_oos["pairs"]["ar_network|ar"]
    gain_sd = {str(b): (float(np.std(np.asarray(prs["draws"][str(b)]), ddof=1))
                        if str(b) in prs.get("draws", {}) else None) for b in BOOT_BLOCKS}

    # --------------------------------------------------------------- assemble
    def comp_for(names, shock=True):
        rows = {}
        for k, n in enumerate(nodes):
            if n not in names:
                continue
            tot = float(E_fix[:, k].var(ddof=1))
            rows[n] = {
                "point": float(E0[k]),
                "shock_var": shock_var[n] if shock else 0.0,
                "parameter_var": max(float(tot - (shock_var[n] if shock else 0.0)), 0.0),
                "s_star_var": float(var_res[k] - var_fix[k]),
                "graph_range": None,
                "event_sd_by_block": {b: event_sd[b][n] for b in event_sd}}
        return rows

    graph_rng = {}
    for n in nodes:
        vals = [graph_point[g]["E"].get(n) for g in graph_point if isinstance(graph_point[g], dict)
                and graph_point[g].get("E") and graph_point[g]["E"].get(n) is not None]
        if vals:
            graph_rng[n] = {"min": float(min(vals)), "max": float(max(vals)), "range": float(max(vals) - min(vals))}

    rank_rows = {}
    for n in top_names:
        k = nodes.index(n)
        rank_rows[n] = {"rank_point": rank0[n],
                        "rank_boot_sd": float(np.std(np.argsort(np.argsort(-E_fix, axis=1), axis=1)[:, k] + 1, ddof=1))}

    out = {"generated": dt.date.today().isoformat(), "data_backend": config.DATA_BACKEND,
           "spec": sp.record(SPEC), "own_lag": OWN_LAG, "graph_window": GRAPH_WINDOW,
           "topk_window": TOPK_WINDOW, "episode": "oct2025",
           "settings": {"B_boot": N_BOOT, "n_sims_boot": N_SIMS, "n_sims_point": N_SIMS_POINT,
                        "n_rep_mc": N_REP_MC, "n_event_boot": N_EVENT_BOOT, "seed_point": SEED_POINT,
                        "seed_boot": SEED_BOOT, "seed_attr": SEED_ATTR, "seed_event": SEED_EVENT,
                        "event_blocks": list(EVENT_BLOCKS), "boot_block_len": 24},
           "exported_risk_top6": {"entities": top_names, "components": comp_for(top_names),
                                  "rank": rank_rows},
           "exported_risk_graph_range": graph_rng,
           "graph_variants": graph_point,
           "max_share": {"point": base["max_share"], "boot_sd": float(max_rep.std(ddof=1)),
                         "boot_ci95": ef.ci(max_rep), "shock_component": 0.0,
                         "parameter_var": float(max_rep.var(ddof=1))},
           "shapley_bybit": {"target": TARGET, "cands": cands, "point": base.get("shapley"),
                             "clamp_hinge_ci95": [ef.ci(cl_d[:, k]) for k in range(len(cands))],
                             "clamp_linear_beta_ci95": [ef.ci(bl_d[:, k]) for k in range(len(cands))],
                             "propagate_phi_ci95": [ef.ci(pr_d[:, k]) for k in range(len(cands))],
                             "shock_component": 0.0,
                             "parameter_var": {"clamp_hinge": [float(cl_d[:, k].var(ddof=1)) for k in range(len(cands))],
                                               "propagate_phi": [float(pr_d[:, k].var(ddof=1)) for k in range(len(cands))]}},
           "oos_gain_network_over_ar": {"point": float(prs["gain"]), "shock_component": None,
                                        "parameter_component": "not applicable: expanding-window refits "
                                                               "use the data directly",
                                        "event_block_sd": gain_sd,
                                        "ci95": {str(b): prs["ci95"][str(b)] for b in BOOT_BLOCKS}}}
    (RESULTS / "uncertainty_decomposition.json").write_text(json.dumps(out, indent=2, default=float))
    print("WROTE results/uncertainty_decomposition.json", flush=True)

    # ------------------------------------------------------------ block-length grid
    print("[8] block-length grid", flush=True)
    grid = {"B": N_BOOT_GRID, "n_sims": N_SIMS, "coefficient_bootstrap": {}, "oos_gain": {}}
    for L in BOOT_BLOCKS:
        Eb = un.ranking_draws(ep.scm, ep.stress_fit, ep.flows_fit, ep.ev, ep.s_vec, ep.init,
                              n_boot=N_BOOT_GRID, n_sims=N_SIMS, block_len=L, q=Q, seed=SEED_BOOT)
        summ = un.summarize_ranking(Eb, nodes, E0, n_top=6)
        top3 = [n for n in top_names[:3]]
        ab = un.attribution_draws(ep.scm, ep.stress_fit, ep.flows_fit, ep.ev, ep.S_obs, ep.S_prev0,
                                  ep.precrisis, n_boot=N_BOOT_GRID, block_len=L, seed=SEED_ATTR)
        mx = max_share_draws(ab["share"], base["pairs"])
        cn, cld, bld, prd = shapley_draws(ep, L, N_BOOT_GRID, SEED_BOOT)
        grid["coefficient_bootstrap"][str(L)] = {
            "rank_ci95_top3": {n: summ["by_entity"][n]["rank_ci95"] for n in top3},
            "p_top3_top3": {n: summ["by_entity"][n]["p_top3"] for n in top3},
            "exported_risk_ci95_top3": {n: summ["by_entity"][n]["exported_risk_ci95"] for n in top3},
            "max_share_ci95": ef.ci(mx),
            "shapley_clamp_hinge_ci95": [ef.ci(cld[:, k]) for k in range(len(cn))],
            "shapley_clamp_linear_ci95": [ef.ci(bld[:, k]) for k in range(len(cn))],
            "shapley_propagate_ci95": [ef.ci(prd[:, k]) for k in range(len(cn))],
            "shapley_cands": cn}
        s_b = oos.summarize(res, B=2000, pairs=[("ar_network", "ar")], blocks=(L,))
        pb = s_b["pairs"]["ar_network|ar"]
        grid["oos_gain"][str(L)] = {"gain": float(pb["gain"]), "ci95": pb["ci95"][str(L)],
                                    "n_blocks": pb["n_blocks"][str(L)]}
        print("   block", L, flush=True)
    (RESULTS / "blocklen.json").write_text(json.dumps({"generated": dt.date.today().isoformat(),
                                                       "spec": sp.record(SPEC), "own_lag": OWN_LAG,
                                                       "graph_window": GRAPH_WINDOW,
                                                       "topk_window": TOPK_WINDOW, "episode": "oct2025",
                                                       **grid}, indent=2, default=float))
    print("WROTE results/blocklen.json", flush=True)


if __name__ == "__main__":
    main()
