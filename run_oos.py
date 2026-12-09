#!/usr/bin/env python3
"""Out-of-sample R^2 on the Oct-2025 event window -> results/oos_r2.json (+ oos_r2_draws.npz), OOS_R2.md.

Models (vein/oos.py, one-step ahead, expanding-window ridge refit before each event hour):
  mean              expanding historical mean (benchmark)
  ar                own lag only
  network           parent stress and parent flows, no own lag (submitted specification)
  ar_network        own lag + parent stress + parent flows (MAIN specification, own_lag=True)
  ar_factor         own lag + market factor Z_t (vein/factors.py; sensitivity, F2-type control)
  ar_network_factor own lag + parents + market factor Z_t

The market factor is the PC1 of the non-stable market assets, estimated on the fit window only.
Intervals: circular block bootstrap over event hours at 6, 12, 24 and 48 h (48 h = one block, so no
interval). Draws are stored in results/oos_r2_draws.npz. The flags are in the flag block below.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

from vein import config, hourly_stress as hs, oos, pipeline as pl
from vein import spec as sp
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

BLOCKS = (6, 12, 24, 48)


def main():
    ctx = pl.build_hourly_context(k=12, graph_window=GRAPH_WINDOW, topk_window=TOPK_WINDOW,
                                  retail_mode="aggregate", own_lag=OWN_LAG)
    stress, flows, graph = ctx.stress, ctx.flows, ctx.graph
    EV0, EV1 = pl.EVENT_START, pl.EVENT_END
    est = stress.index[stress.index < EV0]
    hs.assert_nonzero_stress(stress, est)
    scm = StructuralCausalModel(graph, alpha=1.0, own_lag=OWN_LAG).fit(stress.loc[est], flows[flows.day < EV0])
    scm.set_flows(flows)
    ev = stress.index[(stress.index >= EV0) & (stress.index <= EV1)]

    fac = pl.market_factor(ctx)
    Z = fac.Z().reindex(stress.index)
    if Z.isna().to_numpy().any():
        raise ValueError("market factor has no value on every stress hour")
    specs = oos.main_specs(graph["parents"], own_lag=OWN_LAG, with_factor=True)
    res = oos.rolling_one_step(stress, flows, ev, specs, exog=Z)
    pairs = oos.main_pairs(with_factor=True)
    s = oos.summarize(res, pairs=pairs, blocks=BLOCKS, store_draws=True)

    # draws to a compressed archive, not the JSON
    arrays = {}
    for key, entry in s["pairs"].items():
        for bl, d in entry.pop("draws", {}).items():
            arrays[f"{key.replace('|', '_vs_')}_bl{bl}_draws"] = np.asarray(d, dtype=float)
    np.savez_compressed(RESULTS / "oos_r2_draws.npz", **arrays)

    factor_info = {"assets": list(fac.assets), "loadings": {a: float(w) for a, w in fac.loadings.items()},
                   "sign": int(fac.sign), "explained_pc1": fac.explained, "n_fit_rows": fac.n_fit_rows,
                   "columns": list(Z.columns), "event_window_M": [float(v) for v in Z.loc[ev, "M"]]}
    s.update({"generated": dt.date.today().isoformat(), "data_backend": config.DATA_BACKEND,
              "spec": sp.record(SPEC), "own_lag": OWN_LAG, "graph_window": GRAPH_WINDOW,
              "topk_window": TOPK_WINDOW, "event_window": [str(ev[0]), str(ev[-1])],
              "n_fit_hours": int(len(est)), "models": list(res["pred"].keys()),
              "market_factor": factor_info,
              "draws_file": "results/oos_r2_draws.npz",
              "pair_key_note": "pairs[num|den] = 1 - SSE(num)/SSE(den) over event cells; blocks are "
                               "circular over event hours (block length in hours, n_blocks = ceil(48/L))"})
    (RESULTS / "oos_r2.json").write_text(json.dumps(s, indent=2, default=float))

    L = ["# Out-of-sample R-squared and gains on the Oct 2025 event window\n",
         f"_{s['design']}. {s['n_event_hours']} event hours, {s['n_cells']} entity-hour cells, "
         f"{len(res['nodes'])} entities. Specification: {sp.record(SPEC)['specification']} "
         f"(own_lag={OWN_LAG}, graph_window={GRAPH_WINDOW}, topk_window={TOPK_WINDOW}). "
         f"R2_OS = 1 - SSE(model)/SSE(expanding mean)._\n",
         "| model | pooled R2_OS | 95% CI (24 h blocks) | 95% CI (12 h) | 95% CI (6 h) | equal-weight mean over entities |",
         "|---|--:|--:|--:|--:|--:|"]
    f = lambda v: "n/a" if v is None else f"{v:+.4f}"  # noqa: E731
    for m in res["pred"]:
        if m == "mean":
            continue
        p = s["pooled"][m]
        pr = s["pairs"][f"{m}|mean"]
        L.append(f"| {m} | {p['r2_os']:+.4f} | [{f(pr['ci95']['24'][0])}, {f(pr['ci95']['24'][1])}] | "
                 f"[{f(pr['ci95']['12'][0])}, {f(pr['ci95']['12'][1])}] | "
                 f"[{f(pr['ci95']['6'][0])}, {f(pr['ci95']['6'][1])}] | {p['macro_mean_r2_os']:+.4f} |")
    L += ["", "Gains, 1 - SSE(num)/SSE(den), with circular block intervals:\n",
          "| num vs den | gain | 95% CI 6 h | 95% CI 12 h | 95% CI 24 h | 95% CI 48 h |",
          "|---|--:|--:|--:|--:|--:|"]
    for num, den in [q for q in pairs if q[1] != "mean"]:
        pr = s["pairs"][f"{num}|{den}"]
        c = lambda b: "n/a" if pr["ci95"][str(b)] is None else f"[{f(pr['ci95'][str(b)][0])}, {f(pr['ci95'][str(b)][1])}]"  # noqa: E731
        L.append(f"| {num} vs {den} | {pr['gain']:+.4f} | {c(6)} | {c(12)} | {c(24)} | {c(48)} |")
    L += ["", f"Market factor: assets {', '.join(factor_info['assets'])}; PC1 explains "
          f"{factor_info['explained_pc1']:.2f} of the fit-window variance; {factor_info['n_fit_rows']} complete fit rows.",
          "", "The event window has 48 hours: 6 h gives 8 blocks, 12 h gives 4, 24 h gives 2, and 48 h gives one "
          "block (no interval). The intervals are indicative."]
    (RESULTS / "OOS_R2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
