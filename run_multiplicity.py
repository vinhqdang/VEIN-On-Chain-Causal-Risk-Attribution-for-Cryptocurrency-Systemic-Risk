#!/usr/bin/env python3
"""Multiplicity and two-sided inference of the revision R1 main specification -> results/multiplicity.json (R13).

Families (Holm, step-down, within family):
  F1  network increment over AR (ar_network vs ar, out-of-sample gain on the event hours), three
      episodes (Oct 2025, FTX Nov 2022, USDC/SVB Mar 2023), main specification. Gains are
      1 - SSE(ar_network)/SSE(ar): positive means the network term reduces the error.
      Draws: circular block bootstrap over event hours, 24 h blocks, B = 2000, seed 7 (the Oct
      draws are checked against results/oos_r2_draws.npz).
  F2  falsification diagnostics (edge reversal and symmetrisation) for the three episodes. The
      statistic is the paired squared-error difference alt - true (positive: the true graph is
      better), circular block bootstrap of the time-block means (24 h, B = 2000, seed 7). The
      Oct draws are checked against the stored falsification_ci mean.
  F3  placebos: rolling temporal placebo for the three episodes (stored p-values) and the Oct
      time-shift placebo (stored p-value).
Two-sided percentile-bootstrap p for F1 and F2: p = min(1, 2 min(P*(theta <= 0), P*(theta >= 0))).

Channels (BH, q = 0.10): the attribution channels of the Oct main specification with positive
observed loss, p = 1 - P*(attribution > 0) from the stored coefficient-bootstrap draws
(results/uncertainty_draws.npz, B = 300). The two-sided p is reported beside it.

Writes results/multiplicity.json.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

from vein import config, episode_fit as ef, falsification as fz, fastscm as fs, oos, risk
from vein import spec as sp, validation as val

RESULTS = Path(__file__).resolve().parent / "results"

# ---- specification flags (revision R1 main specification; see vein/spec.py) ----
_F = sp.flags()
OWN_LAG = _F["own_lag"]
GRAPH_WINDOW = _F["graph_window"]
TOPK_WINDOW = _F["topk_window"]
SPEC = {"own_lag": OWN_LAG, "graph_window": GRAPH_WINDOW, "topk_window": TOPK_WINDOW,
        "retail_mode": "aggregate"}

EPISODES = ["oct2025", "ftx", "svb"]
B = 2000
SEED = 7
BLOCK = 24
Q_BH = 0.10


def two_sided_p(draws, theta: float | None = None) -> float:
    """p = min(1, 2 min(P*(x <= 0), P*(x >= 0))) for the bootstrap distribution of a statistic."""
    x = np.asarray(draws, dtype=float)
    x = x[np.isfinite(x)]
    return float(min(1.0, 2.0 * min(np.mean(x <= 0.0), np.mean(x >= 0.0))))


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values (monotone within the family)."""
    keys = sorted(pvals, key=lambda k: pvals[k])
    m = len(keys)
    out, running = {}, 0.0
    for r, k in enumerate(keys):
        adj = min(1.0, (m - r) * pvals[k])
        running = max(running, adj)
        out[k] = float(running)
    return out


def bh(pvals: dict, q: float) -> dict:
    """Benjamini-Hochberg rejections at level q: {key: {"p", "threshold", "reject"}}."""
    keys = sorted(pvals, key=lambda k: pvals[k])
    m = len(keys)
    kmax = 0
    for r, k in enumerate(keys, start=1):
        if pvals[k] <= q * r / m:
            kmax = r
    return {k: {"p": float(pvals[k]), "threshold": float(q * (r + 1) / m),
                "reject": bool(r + 1 <= kmax)} for r, k in enumerate(keys)}


def f1_gain(ep) -> dict:
    """Network increment over AR on the event hours, with its 24 h block draws."""
    specs = oos.main_specs(ep.graph["parents"], own_lag=True, with_factor=False)
    res = oos.rolling_one_step(ep.stress, ep.flows, ep.ev, specs)
    s = oos.summarize(res, B=B, seed=SEED, pairs=[("ar_network", "ar")], blocks=(BLOCK,),
                      store_draws=True)
    pr = s["pairs"]["ar_network|ar"]
    draws = np.asarray(pr["draws"][str(BLOCK)], dtype=float)
    return {"gain": float(pr["gain"]), "ci95_24h": pr["ci95"][str(BLOCK)],
            "n_event_hours": int(s["n_event_hours"]), "n_blocks_24h": int(pr["n_blocks"][str(BLOCK)]),
            "p_two_sided": two_sided_p(draws), "draws_mean": float(np.mean(draws)),
            "draws_file": None}


def falsification_stats(ep) -> dict:
    """Paired squared-error difference (reversed, symmetric) minus true graph, with draws."""
    fit_m, ev_m = val.event_masks(ep.stress, ep.ev0, ep.ev1)
    base = val.onestep_errors(ep.stress, ep.flows, ep.graph["parents"], fit_m, ev_m, own_lag=True)
    out = {}
    variants = {"reversed_minus_true": fz.reverse_graph(ep.graph),
                "symmetric_minus_true": fz.symmetric_graph(ep.graph)}
    for name, g in variants.items():
        alt = val.onestep_errors(ep.stress, ep.flows, g["parents"], fit_m, ev_m, own_lag=True)
        d = alt["err2"] - base["err2"]
        draws = risk.paired_time_block_means(d, base["tpos"], B, BLOCK, np.random.default_rng(SEED))
        out[name] = {"mean_diff": float(np.mean(d)), "ci95": [float(np.quantile(draws, 0.025)),
                                                             float(np.quantile(draws, 0.975))],
                     "p_two_sided": two_sided_p(draws), "n_cells": int(len(d))}
    return out


def main():
    stored_oct = np.load(RESULTS / "oos_r2_draws.npz")["ar_network_vs_ar_bl24_draws"]
    stored_fal = json.loads((RESULTS / "final_results.json").read_text())["falsification_ci"]
    rolling = {}
    mult_ev = json.loads((RESULTS / "multievent.json").read_text())
    fr = json.loads((RESULTS / "final_results.json").read_text())
    rolling["oct2025"] = {"p_value": float(fr["placebo"]["rolling_temporal"]["p_value"]),
                          "source": "results/final_results.json placebo.rolling_temporal"}
    for ev in mult_ev["events"]:
        if not ev.get("ok"):
            continue
        key = "ftx" if ev["event"].startswith("FTX") else "svb"
        rolling[key] = {"p_value": float(ev["placebo_rolling"]["p_value"]),
                        "source": "results/multievent.json placebo_rolling"}
    timeshift = {"p_value": float(fr["placebo"]["time_shift"]["p_value"]),
                 "B": int(fr["placebo"]["time_shift"]["B"]), "source": "results/final_results.json"}

    print("[F1] network increment over AR, three episodes", flush=True)
    gains = {}
    fal = {}
    for name in EPISODES:
        ep = ef.load_episode(name, own_lag=OWN_LAG, graph_window=GRAPH_WINDOW, topk_window=TOPK_WINDOW,
                             factor=False)
        gains[name] = f1_gain(ep)
        print(f"   {name}: gain {gains[name]['gain']:+.4f} p {gains[name]['p_two_sided']:.3f}", flush=True)
        print(f"[F2] falsification {name}", flush=True)
        fal[name] = falsification_stats(ep)
        if name == "oct2025":
            fal_check = {"recomputed_mean_reversed": fal[name]["reversed_minus_true"]["mean_diff"],
                         "stored_mean_reversed": stored_fal["reversed_minus_true"]["mean_diff"],
                         "recomputed_mean_symmetric": fal[name]["symmetric_minus_true"]["mean_diff"],
                         "stored_mean_symmetric": stored_fal["symmetric_minus_true"]["mean_diff"]}
            gain_oct_check = {"recomputed_gain": gains[name]["gain"],
                              "stored_draws_mean": float(np.mean(stored_oct)),
                              "recomputed_draws_mean": gains[name]["draws_mean"],
                              "stored_two_sided_p": two_sided_p(stored_oct)}
            ep_main = ep
    # --------------------------------------------------------------- families
    p1 = {k: gains[k]["p_two_sided"] for k in EPISODES}
    holm1 = holm(p1)
    p2 = {f"{e}:{c}": fal[e][c]["p_two_sided"] for e in EPISODES for c in ("reversed_minus_true", "symmetric_minus_true")}
    holm2 = holm(p2)
    p3 = {f"rolling:{k}": v["p_value"] for k, v in rolling.items()}
    p3["timeshift:oct2025"] = timeshift["p_value"]
    holm3 = holm(p3)

    print("[channels] BH over the Oct attribution channels", flush=True)
    ud = np.load(RESULTS / "uncertainty_draws.npz")
    nodes = [str(n) for n in ud["nodes"]]
    attr = ud["attr_draws"]
    mat = fs.attribution_matrix(ep_main.sys, ep_main.C, ep_main.S_obs, ep_main.S_prev0, ep_main.precrisis)
    channels = {}
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if i == j or mat["L_obs"][i, j] <= 0:
                continue
            x = attr[:, i, j]
            pos = float(np.mean(x > 0))
            channels[f"{nodes[i]}->{nodes[j]}"] = {
                "attribution_point": float(mat["attr"][i, j]), "share_point": float(mat["share"][i, j]),
                "attribution_ci95": [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))],
                "P_attr_positive": pos, "p_one_minus_P": float(1.0 - pos),
                "p_two_sided": two_sided_p(x)}
    bh_res = bh({k: v["p_one_minus_P"] for k, v in channels.items()}, Q_BH)
    for k, v in bh_res.items():
        channels[k]["bh_reject"] = v["reject"]
        channels[k]["bh_threshold"] = v["threshold"]
    n_reject = int(sum(v["bh_reject"] for v in channels.values()))

    out = {"generated": dt.date.today().isoformat(), "data_backend": config.DATA_BACKEND,
           "spec": sp.record(SPEC), "own_lag": OWN_LAG, "graph_window": GRAPH_WINDOW,
           "topk_window": TOPK_WINDOW, "B": B, "seed": SEED, "block_len": BLOCK,
           "convention": {"F1": "gain = 1 - SSE(ar_network)/SSE(ar); positive = network better",
                          "F2": "statistic = squared error of the alternative graph minus that of the "
                                "true graph; positive = true graph better",
                          "p_two_sided": "min(1, 2 min(P*(x <= 0), P*(x >= 0)))"},
           "F1_network_over_ar": {"episodes": gains, "holm_p": holm1,
                                  "family_size": len(p1), "oct_check": gain_oct_check},
           "F2_falsification": {"episodes": fal, "holm_p": holm2, "family_size": len(p2),
                                "oct_check": fal_check, "p_raw": p2},
           "F3_placebos": {"rolling": rolling, "time_shift": timeshift, "holm_p": holm3,
                           "family_size": len(p3), "p_raw": p3},
           "channels_BH": {"q": Q_BH, "B_stored_draws": int(attr.shape[0]), "m": len(channels),
                           "n_rejected": n_reject, "channels": channels,
                           "p_definition": "1 - P*(attribution > 0), stored coefficient-bootstrap draws (24 h)"}}
    (RESULTS / "multiplicity.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"WROTE results/multiplicity.json  (BH rejections {n_reject} of {len(channels)} channels)", flush=True)


if __name__ == "__main__":
    main()
