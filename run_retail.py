#!/usr/bin/env python3
"""Retail treatment: aggregate (main), excluded and split -> results/retail.json (R9).

For each episode (Oct 2025, FTX Nov 2022, USDC/SVB Mar 2023) and each retail variant:
  aggregate          unlabelled counterparties form one 'retail' node (main specification)
  exclude            PRIMARY exclusion (plan 3.6). The context is built exactly as the aggregate
                     variant (same flows, top k, flows and stress panel of every named entity, graph).
                     The retail node is then removed from the SCM: its stress column, every edge with
                     retail as parent or child, and its flow regressors. Other entities' stress
                     panels are unchanged (measurement held fixed). Compared with aggregate, the
                     stress panels of the common named entities are identical (checked below).
  exclude_remeasured SECONDARY, the earlier construction (labelled as such in the output): every row
                     touching a retail node is dropped before the top k, the stress and the graph, so
                     each named entity's flow stress is rebuilt from named-to-named flows only. The
                     stress variable changes together with the graph.
  split              unlabelled counterparties are classed by fit-window transfer size and activity
                     (retail_small, retail_large, retail_new, retail_mintburn; classes with fit-window
                     gross flow below 1e7 USD merge into retail_other); named entities outside the top
                     k become retail_named (vein/pipeline.py, vein/bq_flows.py)
Per variant: point exported-risk ranking (2000 paths, seed 7), coefficient bootstrap ranking
(B = 200, 500 paths), point attribution shares and their coefficient bootstrap (B = 200).
Comparisons against the aggregate main variant use the named entities present in both:
Spearman of the point ranking [bootstrap CI], top-3 among those entities with P(top-3), the
maximum attribution share [CI], and the top-10 channels that change.
The split conservation check compares the summed retail classes with the aggregate retail volume
on the raw (pre-threshold, pre-top-k) rows of the snapshot, per (day, token, from, to).
The bootstrap Spearman pairs replicates by index (same seed); the two designs need not share
rows, so the interval is indicative.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from vein import bq_flows, config, episode_fit as ef, entity_resolution as er, fastscm as fs
from vein import pipeline as pl, snapshot as snap, spec as sp, uncertainty as un

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)

# ---- specification flags (revision R1 main specification; see vein/spec.py) ----
_F = sp.flags()
OWN_LAG = _F["own_lag"]
GRAPH_WINDOW = _F["graph_window"]
TOPK_WINDOW = _F["topk_window"]
SPEC = {"own_lag": OWN_LAG, "graph_window": GRAPH_WINDOW, "topk_window": TOPK_WINDOW,
        "retail_mode": "aggregate"}

EPISODES = ["oct2025", "ftx", "svb"]
VARIANTS = ["aggregate", "exclude", "exclude_remeasured", "split"]
PRIMARY_EXCLUDE = "exclude"
SECONDARY_EXCLUDE = "exclude_remeasured"
VARIANT_LABELS = {"aggregate": "aggregate (main)",
                  "exclude": "exclude (primary: retail node dropped from SCM, panel unchanged)",
                  "exclude_remeasured": "exclude_remeasured (secondary: rows dropped before measurement)",
                  "split": "split"}
N_BOOT = 200
N_SIMS = 500
N_SIMS_POINT = 2000
BLOCK_LEN = 24
Q = 0.95
SEED_POINT = 7
SEED_BOOT = 20251010
SEED_ATTR = 20251011
TOP_CHANNELS = 10


def run_variant(episode: str, variant: str) -> dict:
    ep = ef.load_episode(episode, own_lag=OWN_LAG, graph_window=GRAPH_WINDOW, topk_window=TOPK_WINDOW,
                         retail_mode=variant, factor=False)
    nodes = ep.nodes
    point = fs.systemic_ranking_fast(ep.scm, ep.ev, ep.init, ep.s_star, n_sims=N_SIMS_POINT,
                                     seed=SEED_POINT, block_len=BLOCK_LEN, q=Q)
    pointE = point.set_index("entity").loc[nodes, "exported_risk"].to_numpy(dtype=float)
    E = un.ranking_draws(ep.scm, ep.stress_fit, ep.flows_fit, ep.ev, ep.s_vec, ep.init,
                         n_boot=N_BOOT, n_sims=N_SIMS, block_len=BLOCK_LEN, q=Q, seed=SEED_BOOT)
    mat = fs.attribution_matrix(ep.sys, ep.C, ep.S_obs, ep.S_prev0, ep.precrisis)
    draws = un.attribution_draws(ep.scm, ep.stress_fit, ep.flows_fit, ep.ev, ep.S_obs, ep.S_prev0,
                                 ep.precrisis, n_boot=N_BOOT, block_len=BLOCK_LEN, seed=SEED_ATTR)
    pairs = [(i, j) for i in range(len(nodes)) for j in range(len(nodes))
             if i != j and mat["L_obs"][i, j] > 0]
    ranked = sorted(pairs, key=lambda p: -mat["share"][p[0], p[1]])
    max_point = float(max([mat["share"][p] for p in pairs] or [0.0]))
    max_rep = np.array([max([draws["share"][r][p] for p in pairs] or [0.0]) for r in range(N_BOOT)])
    # Point exported-risk matrix with the same shock rows as the point ranking, so that the
    # exported risk can be restricted to non-retail targets (diagnostic, see restricted()).
    rows_pt = fs.shock_rows(ep.sys.resid.shape[0], len(ep.ev), N_SIMS_POINT, BLOCK_LEN, SEED_POINT)
    E_pt, D_pt = fs.exported_risk(ep.sys, ep.C, ep.init, ep.s_star, rows_pt, Q, "var")
    assert np.allclose(E_pt, pointE, rtol=0, atol=1e-9), "point matrix does not reproduce the ranking"
    # out-degree of every node in this variant's graph (number of children it feeds)
    parents_v = ep.graph["parents"]
    outdeg = {n: int(sum(n in parents_v.get(c, []) for c in nodes)) for n in nodes}
    retail_nodes = [n for n in nodes if er.is_retail_name(n)]
    flows_fit = ep.flows_fit
    gross = {n: float(flows_fit.loc[(flows_fit.from_entity == n) | (flows_fit.to_entity == n),
                                    "usd_volume"].sum()) for n in retail_nodes}
    return {"ep": ep, "nodes": nodes, "pointE": pointE, "E": E, "mat": mat, "draws": draws,
            "pairs": pairs, "ranked": ranked, "max_point": max_point, "max_rep": max_rep,
            "pointD": D_pt, "outdeg": outdeg,
            "summary": {
                "n_entities": len(nodes), "n_fit_hours": int(len(ep.est)),
                "out_degree": outdeg,
                "n_event_hours": int(len(ep.ev)), "n_edges": len(ep.graph["edges"]),
                "zero_stress_dropped": ep.zero_stress_dropped,
                "retail_nodes": retail_nodes, "retail_fit_gross_usd": gross,
                "exported_risk_point": {n: float(pointE[i]) for i, n in enumerate(nodes)},
                "rank_point": {n: int(r) for r, n in enumerate(
                    [nodes[k] for k in np.argsort(-pointE, kind="stable")], start=1)},
                "max_share_point": max_point, "max_share_ci95": ef.ci(max_rep),
                "top_channels": [{"i": nodes[i], "j": nodes[j], "share": float(mat["share"][i, j]),
                                  "share_ci95": ef.ci(draws["share"][:, i, j])}
                                 for i, j in ranked[:TOP_CHANNELS]],
            }}


def compare(agg: dict, var: dict) -> dict:
    """Comparison of a retail variant with the aggregate main variant on the named entities
    present in both."""
    names_v = set(var["nodes"])
    common = [n for n in agg["nodes"] if n in names_v and not er.is_retail_name(n)]
    out = {"common_named": common, "n_common": len(common)}
    if len(common) < 3:
        return {**out, "reason": "fewer than three common named entities"}
    ia = [agg["nodes"].index(n) for n in common]
    iv = [var["nodes"].index(n) for n in common]
    # measurement check: stress panels of the common named entities on the common hours
    sa, sv = agg["ep"].stress, var["ep"].stress
    idx = sa.index.intersection(sv.index)
    fit_idx = idx[idx < pd.Timestamp(agg["ep"].ev0)]
    diff = (sa.loc[idx, common] - sv.loc[idx, common]).abs().to_numpy(dtype=float)
    corrs = [float(np.corrcoef(sa.loc[fit_idx, n].to_numpy(dtype=float),
                               sv.loc[fit_idx, n].to_numpy(dtype=float))[0, 1]) for n in common]
    out["stress_panel"] = {"hours_compared": int(len(idx)),
                           "max_abs_diff": float(np.nanmax(diff)) if diff.size else None,
                           "identical": bool(diff.size and np.nanmax(diff) == 0.0),
                           "fit_window_corr_median": float(np.nanmedian(corrs)),
                           "fit_window_corr_min": float(np.nanmin(corrs))}
    out["n_edges"] = {"aggregate": agg["summary"]["n_edges"], "variant": var["summary"]["n_edges"]}
    out["spearman_point"] = ef.spearman(agg["pointE"][ia], var["pointE"][iv])
    rho = np.array([ef.spearman(agg["E"][r][ia], var["E"][r][iv]) for r in range(N_BOOT)])
    out["spearman_boot_ci95"] = ef.ci(rho)
    # top-3 among the common named entities: point and P(top-3) in the bootstrap
    def top3_flags(E, idx):
        sub = E[:, idx]
        order = np.argsort(-sub, axis=1, kind="stable")
        ranks = np.empty_like(order)
        ranks[np.arange(order.shape[0])[:, None], order] = np.arange(1, sub.shape[1] + 1)[None, :]
        return ranks <= 3
    t3_a = top3_flags(agg["E"], ia)
    t3_v = top3_flags(var["E"], iv)
    p_a = {n: float(t3_a[:, k].mean()) for k, n in enumerate(common)}
    p_v = {n: float(t3_v[:, k].mean()) for k, n in enumerate(common)}
    pt_a = sorted(common, key=lambda n: -agg["pointE"][agg["nodes"].index(n)])[:3]
    pt_v = sorted(common, key=lambda n: -var["pointE"][var["nodes"].index(n)])[:3]
    out["top3_point"] = {"aggregate": pt_a, "variant": pt_v,
                         "overlap": len(set(pt_a) & set(pt_v))}
    out["p_top3_aggregate"] = p_a
    out["p_top3_variant"] = p_v
    out["max_share"] = {"aggregate": agg["summary"]["max_share_point"],
                        "aggregate_ci95": agg["summary"]["max_share_ci95"],
                        "variant": var["summary"]["max_share_point"],
                        "variant_ci95": var["summary"]["max_share_ci95"]}
    ca = {f"{c['i']}->{c['j']}" for c in agg["summary"]["top_channels"]}
    cv = {f"{c['i']}->{c['j']}" for c in var["summary"]["top_channels"]}
    out["changed_channels"] = {"only_aggregate_top10": sorted(ca - cv),
                               "only_variant_top10": sorted(cv - ca),
                               "shared_top10": sorted(ca & cv)}
    return out


def restricted(agg: dict, var: dict) -> dict:
    """Mechanical component of the exclusion difference (diagnostic only).

    The aggregate model's exported risk restricted to non-retail targets: E_i = sum over non-retail
    j != i of max(D_ij, 0), with D from the same shock paths as the point ranking. It keeps the
    retail node as a source and mediator, so it is not a replacement for the split variant. Compared
    with the variant's point ranking on the named entities present in both."""
    nodes = agg["nodes"]
    non_retail = np.array([not er.is_retail_name(n) for n in nodes])
    E_r = np.clip(agg["pointD"], 0.0, None)[:, non_retail].sum(axis=1)
    common = [n for n in nodes if n in set(var["nodes"]) and not er.is_retail_name(n)]
    ia = [nodes.index(n) for n in common]
    iv = [var["nodes"].index(n) for n in common]
    top3_r = sorted(common, key=lambda n: -E_r[nodes.index(n)])[:3]
    top3_v = sorted(common, key=lambda n: -var["pointE"][var["nodes"].index(n)])[:3]
    return {"common_named": common, "n_common": len(common),
            "exported_restricted": {n: float(E_r[nodes.index(n)]) for n in nodes},
            "spearman_point": ef.spearman(E_r[ia], var["pointE"][iv]),
            "top3_restricted": top3_r, "top3_variant": top3_v,
            "top3_overlap": len(set(top3_r) & set(top3_v))}


def outdegree_correlation(run: dict, common) -> dict:
    """Spearman of the point exported risk with out-degree, over all nodes of the variant and over
    the named entities common to the aggregate and the variant."""
    nodes = run["nodes"]
    od = np.array([run["outdeg"][n] for n in nodes], dtype=float)
    E = run["pointE"]
    out = {"all_nodes": ef.spearman(E, od) if len(nodes) > 2 else None}
    if common is not None and len(common) > 2:
        ic = [nodes.index(n) for n in common]
        out["common_named"] = ef.spearman(E[ic], od[ic])
    return out


def conservation(episode: str, win, tokens, fit_end) -> dict:
    """Retail classes against the aggregate retail volume on the snapshot's raw rows."""
    start, end = win
    try:
        agg_raw = snap.flow_rows(start, end, tokens, "hour")
        split_raw = snap.retail_rows(start, end, tokens, "hour", fit_end)
    except snap.SnapshotError as ex:
        return {"status": "not computed", "reason": str(ex)}
    m = bq_flows.retail_conservation(agg_raw, split_raw)
    return {"status": "computed", "rows": int(len(m)),
            "aggregate_retail_volume": float(m["volume_agg"].sum()),
            "split_retail_volume": float(m["volume_split"].sum()),
            "max_abs_diff_usd": float(m["diff"].abs().max()) if len(m) else 0.0,
            "max_rel_diff": float(m["rel_diff"].max()) if len(m) else 0.0,
            "n_tx_mismatch_rows": int((m["n_tx_agg"] != m["n_tx_split"]).sum()),
            "conserved": bool((m["diff"].abs() <= 1e-6 * m["volume_agg"].abs().clip(lower=1.0)).all()
                              and (m["n_tx_agg"] == m["n_tx_split"]).all())}


def main():
    out = {"generated": dt.date.today().isoformat(), "data_backend": config.DATA_BACKEND,
           "spec": sp.record(SPEC), "own_lag": OWN_LAG, "graph_window": GRAPH_WINDOW,
           "topk_window": TOPK_WINDOW, "B": N_BOOT, "n_sims_boot": N_SIMS,
           "n_sims_point": N_SIMS_POINT, "seed_point": SEED_POINT, "seed_boot": SEED_BOOT,
           "seed_attr": SEED_ATTR, "episodes": {}}
    for ep_name in EPISODES:
        print(f"[{ep_name}]", flush=True)
        cfg = pl.EPISODES[ep_name]
        win = (str(cfg["win"][0]), str(cfg["win"][1]))
        ev_fit = str(pl.EPISODES[ep_name]["event"][0].date())
        block = {"conservation": conservation(ep_name, win, cfg["tokens"], ev_fit), "variants": {},
                 "comparisons": {}}
        runs = {}
        for v in VARIANTS:
            print(f"   variant {v} ...", flush=True)
            runs[v] = run_variant(ep_name, v)
            block["variants"][v] = runs[v]["summary"]
        for v in VARIANTS[1:]:
            block["comparisons"][f"{v}_vs_aggregate"] = compare(runs["aggregate"], runs[v])
            block["comparisons"][f"aggregate_restricted_vs_{v}"] = restricted(runs["aggregate"], runs[v])
        # out-degree correlation of the exported risk, per variant, over all nodes and over the
        # named entities common to the aggregate and the variant
        block["out_degree_correlation"] = {}
        for v in VARIANTS:
            common = None if v == "aggregate" else block["comparisons"][f"{v}_vs_aggregate"].get("common_named")
            block["out_degree_correlation"][v] = outdegree_correlation(
                runs[v], common if common is not None else [n for n in runs[v]["nodes"] if not er.is_retail_name(n)])
        out["episodes"][ep_name] = block
    (RESULTS / "retail.json").write_text(json.dumps(out, indent=2, default=float))
    print("WROTE results/retail.json")


if __name__ == "__main__":
    main()
