#!/usr/bin/env python3
"""Benchmark of the candidate specifications S0-S13 on three episodes -> results/benchmark.json (R10).

Episodes: Oct 2025 (main), FTX Nov 2022, USDC/SVB Mar 2023 (vein/pipeline.EPISODES).
Specifications (plan section 3.8):
  S0  AR only (own lag, no graph, no flows)
  S1  network only, no own lag (the submitted specification)
  S2  AR + network, ex-ante graph and top-k (MAIN)
  S3  AR + network + market factor
  S4  AR + market factor (no graph)
  S5  AR + reversed graph          S6  AR + symmetric graph
  S7  AR + stress-Granger graph (pairwise F test on fit-window stress, lag 1, p < 0.10; the flow
      feature is the ledger flow on the pair, zero if none)
  S8  AR + network, retail excluded            S9  AR + network, retail split
  S10 AR + network, flow-only stress (no DeFi price components, no Lido)
  S11 AR + network, 168 h z-score window
  S12 AR + network, submitted full-window graph and top-k (look-ahead, benchmark row)
  S13 AR + network with lagged flows F_{t-1} in the one-step information set (out-of-sample only)

Per cell (episode, spec):
  r2_os            pooled out-of-sample R2 against the expanding mean (event hours)
  incremental      1 - SSE(spec)/SSE(base) with circular time-block intervals (B = 2000) for blocks
                   6, 12, 24 and 48 hours and n_blocks; base = the spec's own-lag AR on the same panel
                   (the AR with the factor for S3, so S3 vs S4 is the network increment)
  spearman_vs_S2   Spearman of the point exported-risk ranking against the S2 ranking on the named
                   entities common to both panels (2000 paths, seed 7)
  max_share        largest attribution share, its pair, and the B = 200 coefficient-bootstrap
                   interval (24 h blocks) of that pair's share
  top3             the three largest exported risks
Cells that cannot be computed carry a reason (for example no graph edges: the exported risk is
identically zero; S13 changes only the one-step information set).
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist

from vein import config, episode_fit as ef, entity_resolution as er, falsification as fz
from vein import fastscm as fs, oos
from vein import pipeline as pl, spec as sp, uncertainty as un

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
SPEC_IDS = [f"S{k}" for k in range(14)]
LABELS = {"S0": "AR only", "S1": "network only (submitted)", "S2": "AR + network (main)",
          "S3": "AR + network + factor", "S4": "AR + factor", "S5": "AR + reversed graph",
          "S6": "AR + symmetric graph", "S7": "AR + stress-Granger graph",
          "S8": "AR + network, retail node dropped (panel unchanged)", "S9": "AR + network, retail split",
          "S10": "AR + network, flow-only stress", "S11": "AR + network, 168 h window",
          "S12": "AR + network, full-window graph and top-k", "S13": "AR + network, lagged flows"}
BLOCKS = (6, 12, 24, 48)
B_INC = 2000
N_SIMS_POINT = 2000
SEED_POINT = 7
B_ATTR = 200
SEED_ATTR = 20251011
BLOCK_LEN = 24
Q = 0.95
GRANGER_P = 0.10


def granger_graph(stress_fit: pd.DataFrame, nodes, p_max: float = GRANGER_P, flows=None) -> dict:
    """Pairwise lag-1 Granger graph on the fit-window stress: p -> i when S_p,t-1 adds to the
    prediction of S_i,t beyond S_i,t-1 (F test, p < p_max). Edges carry the ledger flow usd volume
    on the pair when there is one (flows: fit-window rows), zero otherwise."""
    S = stress_fit[nodes].to_numpy(dtype=float)
    n = S.shape[0] - 1
    vol = {}
    if flows is not None and len(flows):
        g = flows.groupby(["from_entity", "to_entity"]).usd_volume.sum()
        vol = {k: float(v) for k, v in g.items()}
    edges, parents = [], {e: [] for e in nodes}
    for i, ei in enumerate(nodes):
        y = S[1:, i]
        x0 = np.column_stack([np.ones(n), S[:-1, i]])
        rss0 = float(np.sum((y - x0 @ np.linalg.lstsq(x0, y, rcond=None)[0]) ** 2))
        for k, ep_ in enumerate(nodes):
            if k == i:
                continue
            x1 = np.column_stack([x0, S[:-1, k]])
            rss1 = float(np.sum((y - x1 @ np.linalg.lstsq(x1, y, rcond=None)[0]) ** 2))
            df2 = n - x1.shape[1]
            if df2 <= 0 or rss1 <= 0:
                continue
            F = (rss0 - rss1) / (rss1 / df2)
            pval = float(f_dist.sf(F, 1, df2))
            if pval < p_max:
                parents[ei].append(ep_)
                edges.append({"from": ep_, "to": ei, "usd_volume": vol.get((ep_, ei), 0.0),
                              "n_tx": 0, "confidence": 1.0 - pval})
    for e in parents:
        parents[e] = sorted(parents[e])
    return {"nodes": list(nodes), "edges": edges, "parents": parents}


def cell_from(ep, spec_key: str, base_key: str, specs: dict, exog_ok: bool) -> dict:
    """OOS and ranking/attribution metrics of one specification on its fitted episode."""
    res = oos.rolling_one_step(ep.stress, ep.flows, ep.ev, specs, exog=ep.Z if exog_ok else None)
    pairs = [(spec_key, base_key)]
    s = oos.summarize(res, B=B_INC, pairs=pairs, blocks=BLOCKS)
    pr = s["pairs"][f"{spec_key}|{base_key}"]
    out = {"r2_os": float(s["pooled"][spec_key]["r2_os"]),
           "r2_os_base": float(s["pooled"][base_key]["r2_os"]) if base_key in s["pooled"] else None,
           "incremental": {"base": base_key, "gain": pr["gain"],
                           "ci95": {str(b): pr["ci95"][str(b)] for b in BLOCKS},
                           "n_blocks": {str(b): (int(np.ceil(s["n_event_hours"] / b)))
                                        for b in BLOCKS}}}
    out["n_cells"] = s["n_cells"]
    out["n_event_hours"] = s["n_event_hours"]
    return out


def main():
    main_ctx = {ep: pl.build_hourly_context(k=12, graph_window=GRAPH_WINDOW, topk_window=TOPK_WINDOW,
                                            retail_mode="aggregate", own_lag=OWN_LAG, episode=ep)
                for ep in EPISODES}
    out = {"generated": dt.date.today().isoformat(), "data_backend": config.DATA_BACKEND,
           "spec": sp.record(SPEC), "own_lag": OWN_LAG, "graph_window": GRAPH_WINDOW,
           "topk_window": TOPK_WINDOW, "B_incremental": B_INC, "blocks": list(BLOCKS),
           "B_attribution": B_ATTR, "seed_attribution": SEED_ATTR, "n_sims_ranking": N_SIMS_POINT,
           "seed_ranking": SEED_POINT, "labels": LABELS, "episodes": {}}
    for ep_name in EPISODES:
        print(f"[{ep_name}]", flush=True)
        cells = {}
        ctx = main_ctx[ep_name]
        main = ef.load_episode(ep_name, own_lag=OWN_LAG, graph_window=GRAPH_WINDOW,
                               topk_window=TOPK_WINDOW, factor=True, ctx=ctx)
        nodes = main.nodes
        empty = {"nodes": nodes, "edges": [], "parents": {n: [] for n in nodes}}
        s7_graph = granger_graph(main.stress_fit, nodes, flows=main.flows_fit)
        graphs = {"S2": main.graph, "S5": fz.reverse_graph(main.graph),
                  "S6": fz.symmetric_graph(main.graph), "S7": s7_graph}
        # build the fitted episodes; each is (episode object, spec for OOS, base, factor?, ranking?)
        fits = {}
        fits["S2"] = (ef.load_episode(ep_name, own_lag=True, graph_window=GRAPH_WINDOW,
                                      topk_window=TOPK_WINDOW, factor=False, ctx=ctx), False)
        fits["S0"] = (ef.load_episode(ep_name, own_lag=True, factor=False, graph=empty, ctx=ctx), False)
        fits["S1"] = (ef.load_episode(ep_name, own_lag=False, factor=False, ctx=ctx), False)
        fits["S3"] = (main, True)
        fits["S4"] = (ef.load_episode(ep_name, own_lag=True, factor=True, graph=empty, ctx=ctx), True)
        fits["S5"] = (ef.load_episode(ep_name, own_lag=True, factor=False, graph=graphs["S5"], ctx=ctx), False)
        fits["S6"] = (ef.load_episode(ep_name, own_lag=True, factor=False, graph=graphs["S6"], ctx=ctx), False)
        fits["S7"] = (ef.load_episode(ep_name, own_lag=True, factor=False, graph=graphs["S7"], ctx=ctx), False)
        fits["S13"] = (fits["S2"][0], False)
        for sid, rd in [("S8", "exclude"), ("S9", "split")]:
            try:
                fits[sid] = (ef.load_episode(ep_name, own_lag=True, factor=False, retail_mode=rd), False)
            except Exception as ex:  # noqa: BLE001
                fits[sid] = (None, str(ex))
        for sid, kw in [("S10", {"stress_spec": "flow_only"}), ("S11", {"stress_spec": "z168"}),
                        ("S12", {"graph_window": "full", "topk_window": "full"})]:
            try:
                fits[sid] = (ef.load_episode(ep_name, own_lag=True, factor=False, **kw), False)
            except Exception as ex:  # noqa: BLE001
                fits[sid] = (None, str(ex))
        ref = fits["S2"][0]
        for sid in SPEC_IDS:
            print(f"   {sid} {LABELS[sid]}", flush=True)
            entry = fits.get(sid)
            if entry is None or entry[0] is None:
                cells[sid] = {"status": "not computed", "label": LABELS[sid],
                              "reason": entry[1] if entry else "not run"}
                continue
            epo, fac = entry if isinstance(entry, tuple) else (entry, False)
            cell = {"label": LABELS[sid], "status": "ok", "panel": {
                "n_entities": len(epo.nodes), "nodes": epo.nodes,
                "zero_stress_dropped": epo.zero_stress_dropped, "n_edges": len(epo.graph["edges"]),
                "episode_spec": epo.spec}}
            own = epo.spec["own_lag"] if sid not in ("S0", "S4") else True
            has_edges = len(epo.graph["edges"]) > 0
            flows_mode = "t-1" if sid == "S13" else ("t" if has_edges else None)
            if sid == "S1":
                own = False
            spec_model = {"parents": epo.graph["parents"] if has_edges else {n: [] for n in epo.nodes},
                          "own": bool(own), "flows": flows_mode if has_edges else None,
                          "exog": bool(fac)}
            specs = {"mean": {"parents": {}, "own": False, "flows": None, "exog": False},
                     "ar": {"parents": {}, "own": True, "flows": None, "exog": False},
                     "model": spec_model}
            base_key = "ar"
            if sid == "S3":
                specs["ar_factor"] = {"parents": {}, "own": True, "flows": None, "exog": True}
                base_key = "ar_factor"
            if sid == "S4":
                pass    # AR + factor is the model itself: base is the AR (factor increment)
            if sid == "S0":
                cell.update(r2_os=None, reason="AR base; increment over itself not defined")
            # OOS on this spec's own panel
            try:
                c = cell_from(epo, "model", base_key, specs, exog_ok=(fac or sid == "S3"))
                if sid == "S0":
                    c["incremental"] = None
                cell.update(c)
            except Exception as ex:  # noqa: BLE001
                cell.update(status="partial", oos_error=str(ex))
            # ranking and attribution (point), with the S2 comparison
            if not has_edges or sid == "S13":
                cell["max_share"] = {"status": "n/a", "reason": "same as the ranking (no graph edges, "
                                     "or a lagged-flow information set only)" if sid != "S13" else
                                     "lagged flows change only the one-step information set"}
            if sid == "S13":
                cell["ranking"] = {"status": "n/a", "reason": "lagged flows change only the one-step "
                                   "information set; the SCM ranking uses contemporaneous flows"}
            elif not has_edges:
                cell["ranking"] = {"status": "n/a", "reason": "no graph edges: exported risk identically zero"}
            else:
                pt = fs.systemic_ranking_fast(epo.scm, epo.ev, epo.init, epo.s_star,
                                              n_sims=N_SIMS_POINT, seed=SEED_POINT,
                                              block_len=BLOCK_LEN, q=Q)
                pointE = pt.set_index("entity").loc[epo.nodes, "exported_risk"].to_numpy(dtype=float)
                common = [n for n in epo.nodes if n in ref.nodes and not er.is_retail_name(n)]
                cell["ranking"] = {"status": "ok", "exported_risk_point": {n: float(pointE[i])
                                                                          for i, n in enumerate(epo.nodes)},
                                   "top3": [epo.nodes[k] for k in np.argsort(-pointE, kind="stable")[:3]],
                                   "n_common_named_with_S2": len(common),
                                   "common_named": common}
                cell["_pointE"] = pointE
                # attribution: point and the B = 200 bootstrap of the point's largest pair
                mat = fs.attribution_matrix(epo.sys, epo.C, epo.S_obs, epo.S_prev0, epo.precrisis)
                nodes_e = epo.nodes
                pairs = [(i, j) for i in range(len(nodes_e)) for j in range(len(nodes_e))
                         if i != j and mat["L_obs"][i, j] > 0]
                if pairs:
                    i, j = max(pairs, key=lambda p: mat["share"][p[0], p[1]])
                    dr = un.attribution_draws(epo.scm, epo.stress_fit, epo.flows_fit, epo.ev,
                                              epo.S_obs, epo.S_prev0, epo.precrisis, n_boot=B_ATTR,
                                              block_len=BLOCK_LEN, seed=SEED_ATTR, exog=epo.Z_fit,
                                              Z_ev=epo.Z_ev)
                    cell["max_share"] = {"pair": [nodes_e[i], nodes_e[j]],
                                         "point": float(mat["share"][i, j]),
                                         "ci95_B200_24h": ef.ci(dr["share"][:, i, j]),
                                         "attribution_point": float(mat["attr"][i, j])}
                else:
                    cell["max_share"] = {"status": "n/a", "reason": "no pair with positive observed loss"}
            cells[sid] = cell
        # Spearman against S2 on the common named entities (point rankings)
        s2 = cells.get("S2", {})
        s2E = s2.get("_pointE")
        for sid, cell in cells.items():
            pE = cell.pop("_pointE", None)
            if pE is None or s2E is None:
                continue
            if sid == "S2":
                cell["spearman_vs_S2"] = 1.0
                continue
            e_names = cell["ranking"]["common_named"]
            if len(e_names) < 3:
                cell["spearman_vs_S2"] = None
                continue
            ia = [s2["panel"]["nodes"].index(n) for n in e_names]
            ib = [cell["panel"]["nodes"].index(n) for n in e_names]
            cell["spearman_vs_S2"] = ef.spearman(np.asarray(s2E)[ia], pE[ib])
        out["episodes"][ep_name] = {"cells": cells, "S7_granger_edges": len(s7_graph["edges"]),
                                    "S2_nodes": nodes}
    (RESULTS / "benchmark.json").write_text(json.dumps(out, indent=2, default=float))
    print("WROTE results/benchmark.json")


if __name__ == "__main__":
    main()
