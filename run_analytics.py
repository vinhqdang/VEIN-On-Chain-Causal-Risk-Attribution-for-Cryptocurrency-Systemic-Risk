#!/usr/bin/env python3
"""VEIN analytic checks on the daily SCM archived in results/results.json.

Needs no Dune data or API key. It computes, from the archived coefficients:
  - flow-free bounds on the OC-CoVaR change (Prop A) and the minimum stress
    scale s* that would be needed to reproduce each stored exported risk;
  - the spectral radius and steady-state multipliers of the coefficient matrix;
  - exact Shapley attributions for the linear game, checked against brute force
    (closed-form walks vs subset enumeration vs permutation enumeration), and
    the timing of exact subset enumeration for a 13-player target;
  - the certified radius of the top of the exported-risk ranking.

The Shapley checks use a synthetic deviation path (seed 7) and are labelled as
such. Writes results/analytics.json and results/ANALYTICS.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import time
from pathlib import Path

import numpy as np

from vein import analytics as an
from vein import episode_fit as ef, fastscm as fs
from vein import spec as sp

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEED = 7
SHAPLEY_TARGETS = ["Bitfinex", "Aave", "Bybit", "Crypto.com", "OKX"]
TIMING_TARGET = "retail"
PERM_MAX_P = 7


def bounds_table(S):
    """Prop A bounds per entity at unit s*, next to the stored exported risk."""
    A, T = S["A"], S["T"]
    rows = []
    for e in S["entities"]:
        i = S["ix"][e]
        b = an.oc_bounds(A, i, T, 1.0)
        b_plus = b["exported_upper"]
        stored = S["stored_E"][e]
        if b_plus == 0.0 and stored == 0.0:
            status = "zero_predicted_zero_observed"
        elif b_plus == 0.0:
            status = "VIOLATION"
        else:
            status = "bounded"
        rows.append({
            "entity": e,
            "stored_E": stored,
            "B_plus_per_unit": b_plus,
            "implied_min_s_star": stored / b_plus if b_plus > 0 else None,
            "infinite_horizon_multiplier": an.infinite_horizon_multiplier(A, i),
            "status": status,
        })
    return rows


def shapley_checks(S, d, targets=SHAPLEY_TARGETS):
    """Closed-form vs subsets vs permutations on the deviation path d (T, n)."""
    A, T, ix = S["A"], S["T"], S["ix"]
    rng = np.random.default_rng(SEED + 1)
    out = {"targets": [], "skipped": [], "walk_vs_subsets_max": 0.0,
           "subsets_vs_permutations_max": 0.0, "efficiency_max": 0.0}
    for name in targets:
        if name not in ix:
            out["skipped"].append({"target": name, "reason": "not an entity"})
            continue
        players = [ix[p] for p in S["parents"][name]]
        if len(players) < 2:
            out["skipped"].append({"target": name, "reason": "fewer than 2 players"})
            continue
        j = ix[name]
        value = lambda K: an.linear_value(A, j, K, d, T)
        walk = an.walk_shapley_linear(A, j, players, d, T)
        subs = an.exact_shapley_subsets(value, players)
        eff = abs(sum(subs.values()) - value(frozenset(players)))
        walk_diff = max(abs(walk[k] - subs[k]) for k in players)
        row = {
            "target": name,
            "players": [S["entities"][k] for k in players],
            "p": len(players),
            "phi_closed_form": {S["entities"][k]: walk[k] for k in players},
            "phi_subsets": {S["entities"][k]: subs[k] for k in players},
            "max_abs_diff_closed_vs_subsets": walk_diff,
            "efficiency_residual": eff,
        }
        if len(players) <= PERM_MAX_P:
            perms = an.exact_shapley_permutations(value, players)
            perm_diff = max(abs(perms[k] - subs[k]) for k in players)
            row["max_abs_diff_subsets_vs_permutations"] = perm_diff
            out["subsets_vs_permutations_max"] = max(out["subsets_vs_permutations_max"], perm_diff)
        # Hinge illustration: positive-part loss on a synthetic factual path
        s_fact = rng.normal(size=T)
        hinge = an.exact_shapley_subsets(
            lambda K: an.hinge_value(A, j, K, d, T, s_fact), players)
        row["hinge_max_abs_diff_vs_linear"] = max(abs(hinge[k] - subs[k]) for k in players)
        out["walk_vs_subsets_max"] = max(out["walk_vs_subsets_max"], walk_diff)
        out["efficiency_max"] = max(out["efficiency_max"], eff)
        out["targets"].append(row)
    return out


def timing_check(S, d):
    """Exact subset Shapley for the largest target, timed on this machine."""
    A, T, ix = S["A"], S["T"], S["ix"]
    j = ix[TIMING_TARGET]
    players = [ix[p] for p in S["parents"][TIMING_TARGET]]
    value = lambda K: an.linear_value(A, j, K, d, T)
    t0 = time.perf_counter()
    subs = an.exact_shapley_subsets(value, players)
    seconds = time.perf_counter() - t0
    walk = an.walk_shapley_linear(A, j, players, d, T)
    return {
        "target": TIMING_TARGET,
        "p": len(players),
        "n_evaluations": 2 ** len(players),
        "seconds": seconds,
        "machine_dependent": True,
        "closed_vs_subsets_max": max(abs(walk[k] - subs[k]) for k in players),
    }


def evaluation_counts():
    return [{"p": p, "subsets": 2 ** p, "permutations": math.factorial(p) * p}
            for p in range(3, 14)]


HOURLY_T = 48
HOURLY_Q = 0.95
HOURLY_SEED = 7
HOURLY_N_SIMS = 2000
HOURLY_BLOCK = 24


def _read_analytics() -> dict:
    path = RESULTS / "analytics.json"
    return json.loads(path.read_text()) if path.exists() else {}


def hourly_section() -> dict:
    """Hourly main specification (diagonal rho): spectral radius, multipliers, certified radius,
    Prop 2(b) bounds against the exported risk, Prop 2(c) tightness and tail-inactive shares."""
    H = an.load_hourly_scm(RESULTS / "hourly_scm_export.json")
    names = H["entities"]
    A_export = H["A"]
    ep = ef.load_episode("oct2025", own_lag=True, graph_window="fit", topk_window="fit", factor=False)
    sys = fs.from_scm(ep.scm)
    # the export must be the same linear system the fit produces (compared in the export's order)
    if set(names) == set(sys.nodes):
        idx = [sys.nodes.index(n) for n in names]
        export_vs_fit = float(np.max(np.abs(A_export - sys.A[np.ix_(idx, idx)])))
    else:
        export_vs_fit = {"status": "entity sets differ", "only_fit": sorted(set(sys.nodes) - set(names)),
                         "only_export": sorted(set(names) - set(sys.nodes))}
    rho = an.spectral_radius(sys.A)
    rho_export = float(json.loads((RESULTS / "hourly_scm_export.json").read_text())["spectral_radius_A"])
    T = HOURLY_T
    # Prop 2(b),(c) on the exported risk: shock paths of run_best (2000 paths, seed 7, 24 h blocks)
    rows = fs.shock_rows(sys.resid.shape[0], len(ep.ev), HOURLY_N_SIMS, HOURLY_BLOCK, HOURLY_SEED)
    E, D, ex = fs.exported_risk(sys, ep.C, ep.init, ep.s_star, rows, HOURLY_Q, "var",
                                return_bounds=True)
    c, lo, hi, inactive = ex["c"], ex["lower"], ex["upper"], ex["tail_inactive_share"]
    N = len(sys.nodes)
    bound = np.clip(hi, 0, None).sum(axis=1)                 # sum_j upper_ij, per entity
    tol = 1e-9
    viol = [(sys.nodes[i], sys.nodes[j], float(D[i, j] - hi[i, j]), float(lo[i, j] - D[i, j]))
            for i in range(N) for j in range(N) if i != j and
            (D[i, j] > hi[i, j] + tol * max(1.0, abs(hi[i, j])) or D[i, j] < lo[i, j] - tol * max(1.0, abs(lo[i, j])))]
    stored = {r["entity"]: float(r["exported_risk"]) for r in
              json.loads((RESULTS / "final_results.json").read_text())["oc_covar_ranking"]}
    stored_viol = [e for i, e in enumerate(sys.nodes) if stored.get(e, 0.0) > bound[i] + 1e-9]
    # Prop 2(c) classification of each pair with a nonzero bound interval
    cls = {"at_multiplier": 0, "at_bound": 0, "interior": 0, "zero_interval": 0}
    pairs = []
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            width = hi[i, j] - lo[i, j]
            if width <= 1e-12:
                cls["zero_interval"] += 1
                continue
            scale = max(1.0, abs(c[i, j]), width)
            if abs(D[i, j] - c[i, j]) <= 1e-9 * scale:
                tag = "at_multiplier"
            elif abs(D[i, j] - hi[i, j]) <= 1e-9 * scale or abs(D[i, j] - lo[i, j]) <= 1e-9 * scale:
                tag = "at_bound"
            else:
                tag = "interior"
            cls[tag] += 1
            pairs.append({"i": sys.nodes[i], "j": sys.nodes[j], "D": float(D[i, j]),
                          "c": float(c[i, j]), "lower": float(lo[i, j]), "upper": float(hi[i, j]),
                          "status": tag, "tail_inactive_share": float(inactive[i, j])})
    act = np.array([p["tail_inactive_share"] for p in pairs]) if pairs else np.zeros(0)
    IA = np.linalg.inv(np.eye(N) - sys.A) if rho < 1 else None
    multipliers = {"finite_horizon_T": T,
                   "infinite_horizon_per_entity": {n: an.infinite_horizon_multiplier(sys.A, i)
                                                   for i, n in enumerate(sys.nodes)},
                   "inverse_diag": {n: float(IA[i, i]) for i, n in enumerate(sys.nodes)} if IA is not None else None,
                   "inverse_max_abs": float(np.max(np.abs(IA))) if IA is not None else None}
    cr = an.certified_radius(sys.A, T, top_k=5)
    cr_named = {"Lambda": {sys.nodes[i]: v for i, v in cr["Lambda"].items()},
                "ranking": [sys.nodes[i] for i in cr["ranking"]],
                "pairs": [{"pair": [sys.nodes[p["pair"][0]], sys.nodes[p["pair"][1]]], "gap": p["gap"],
                           "eps_star": p["eps_star"], "at_least_one": p["at_least_one"]}
                          for p in cr["pairs"]]}
    # Shapley identities on the hourly main matrix. The deviation path is the observed Oct event
    # stress minus the fit-window pre-crisis median (not synthetic), mapped to the export's order.
    pos = {n: k for k, n in enumerate(ep.nodes)}
    d_obs = np.zeros((T, len(names)))
    for k, n in enumerate(names):
        d_obs[:, k] = ep.S_obs[:, pos[n]] - ep.precrisis[pos[n]]
    shap_h = shapley_checks(H, d_obs, targets=SHAPLEY_TARGETS)
    shap_h["deviation_path"] = "observed Oct event stress minus fit-window pre-crisis median (main spec)"
    shap_h["synthetic"] = False
    timing_h = timing_check(H, d_obs)
    timing_h["deviation_path"] = shap_h["deviation_path"]
    return {"generated": dt.date.today().isoformat(), "spec": sp.record(sp.MAIN),
            "shapley_identities": shap_h, "exact_subset_timing": timing_h,
            "source": {"A": "results/hourly_scm_export.json (diagonal rho)",
                       "exported_risk_recomputed": "vein/episode_fit fit, 2000 shock paths, seed 7, 24 h blocks",
                       "exported_risk_stored": "results/final_results.json oc_covar_ranking"},
            "entities": sys.nodes, "T": T, "n_entities": N,
            "export_vs_fit_max_abs_diff": export_vs_fit,
            "rho_diag": {n: float(sys.A[i, i]) for i, n in enumerate(sys.nodes)},
            "spectral_radius": rho, "spectral_radius_export": rho_export,
            "multipliers": multipliers,
            "certified_radius": cr_named,
            "prop2_bounds": {"n_pairs": N * (N - 1), "violations_recomputed": len(viol),
                             "violations": viol[:20],
                             "E_recomputed": {n: float(E[i]) for i, n in enumerate(sys.nodes)},
                             "bound_per_entity": {n: float(bound[i]) for i, n in enumerate(sys.nodes)},
                             "E_stored": stored, "violations_stored": stored_viol},
            "prop2c_tightness": {"counts": cls, "pairs_nonzero_interval": pairs},
            "tail_inactive_share": {"pairs": int(len(act)),
                                    "mean": float(act.mean()) if len(act) else None,
                                    "min": float(act.min()) if len(act) else None,
                                    "max": float(act.max()) if len(act) else None,
                                    "share_pairs_fully_inactive": float(np.mean(act >= 1.0)) if len(act) else None}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hourly", action="store_true", help="write the hourly section (main specification)")
    args = ap.parse_args(argv)
    if args.hourly:
        data = _read_analytics()
        data["hourly"] = hourly_section()
        (RESULTS / "analytics.json").write_text(json.dumps(data, indent=2, default=float))
        h = data["hourly"]
        print(f"hourly: rho(A)={h['spectral_radius']:.4f}  Prop2 violations={h['prop2_bounds']['violations_recomputed']}"
              f"  stored violations={len(h['prop2_bounds']['violations_stored'])}  "
              f"at_multiplier={h['prop2c_tightness']['counts']['at_multiplier']}")
        print("Wrote results/analytics.json (hourly section)")
        return
    S = an.load_daily_scm(RESULTS / "results.json")
    A, T, names = S["A"], S["T"], S["entities"]
    rho = an.spectral_radius(A)
    rng = np.random.default_rng(SEED)
    d = rng.normal(size=(T, len(names)))

    bounds = bounds_table(S)
    n_zero = sum(1 for r in bounds if r["B_plus_per_unit"] == 0.0)
    n_viol = sum(1 for r in bounds if r["status"] == "VIOLATION")
    shap = shapley_checks(S, d)
    timing = timing_check(S, d)

    cr = an.certified_radius(A, T, top_k=5)
    cr_named = {
        "Lambda": {names[i]: v for i, v in cr["Lambda"].items()},
        "ranking": [names[i] for i in cr["ranking"]],
        "pairs": [],
    }
    for p in cr["pairs"]:
        a, b = p["pair"]
        cr_named["pairs"].append({"pair": [names[a], names[b]], "gap": p["gap"],
                                  "eps_star": p["eps_star"],
                                  "at_least_one": p["at_least_one"]})

    out = {
        "spec": "daily (results/results.json)",
        "source": "results/results.json",
        "T": T,
        "n_entities": len(names),
        "spectral_radius": rho,
        "bounds": bounds,
        "n_zero_predicted": n_zero,
        "n_violations": n_viol,
        "shapley_verification": {"seed": SEED, "synthetic": True, **shap},
        "evaluation_counts": evaluation_counts(),
        "retail_subset_timing_seconds": timing,
        "certified_radius": cr_named,
    }
    if "hourly" in _read_analytics():
        out["hourly"] = _read_analytics()["hourly"]
    (RESULTS / "analytics.json").write_text(json.dumps(out, indent=2, default=float))
    (RESULTS / "ANALYTICS.md").write_text(write_report(out))
    print(f"rho(A)={rho:.4f}  zero-predicted={n_zero}  violations={n_viol}  "
          f"walk-vs-subsets={shap['walk_vs_subsets_max']:.2e}  "
          f"retail subsets={timing['seconds']:.3f}s")
    print("Wrote results/analytics.json and results/ANALYTICS.md")


def _g(x, nd=3):
    """Three significant figures for the Markdown tables; '-' for missing."""
    return "-" if x is None else f"{x:.{nd}g}"


def write_report(out):
    L = []
    A = L.append
    A("# VEIN analytic checks (daily specification)\n")
    A(f"_Source: results/results.json (daily SCM, T = {out['T']} event days, "
      f"{out['n_entities']} entities). Hourly coefficients are not archived, so "
      "every number here refers to the daily specification. The Shapley checks "
      "use a synthetic deviation path (seed 7)._\n")
    A(f"- Spectral radius of the daily coefficient matrix: {out['spectral_radius']:.3f}")
    A(f"- Entities with zero flow-free bound: {out['n_zero_predicted']}")
    A(f"- Violations of the bound (stored exported risk > 0 with zero bound): {out['n_violations']}\n")

    A("## Flow-free bounds (Prop A) and stored exported risk\n")
    A("B+ is the exported bound per unit of s*. The implied minimum s* is the "
      "scale at which the bound would just reproduce the stored exported risk.\n")
    A("| entity | stored E (MC) | B+ per unit s* | implied min s* | infinite-horizon multiplier | status |")
    A("|---|--:|--:|--:|--:|---|")
    for r in sorted(out["bounds"], key=lambda r: (-r["stored_E"], -r["B_plus_per_unit"])):
        A(f"| {r['entity']} | {_g(r['stored_E'])} | {_g(r['B_plus_per_unit'])} | "
          f"{_g(r['implied_min_s_star'])} | {_g(r['infinite_horizon_multiplier'])} | {r['status']} |")
    A("")

    sv = out["shapley_verification"]
    A("## Shapley verification (synthetic deviation path)\n")
    A(f"- Closed-form walks vs exact subset enumeration, max absolute difference: {sv['walk_vs_subsets_max']:.2e}")
    A(f"- Subset enumeration vs permutation enumeration (p <= {PERM_MAX_P}), max absolute difference: {sv['subsets_vs_permutations_max']:.2e}")
    A(f"- Efficiency residual (sum of values minus grand-coalition value), max: {sv['efficiency_max']:.2e}\n")
    A("| target | players | p | closed vs subsets | efficiency | subsets vs permutations | hinge vs linear (synthetic S_fact) |")
    A("|---|---|--:|--:|--:|--:|--:|")
    for r in sv["targets"]:
        A(f"| {r['target']} | {', '.join(r['players'])} | {r['p']} | "
          f"{r['max_abs_diff_closed_vs_subsets']:.2e} | {r['efficiency_residual']:.2e} | "
          f"{_g(r.get('max_abs_diff_subsets_vs_permutations'), 2) if 'max_abs_diff_subsets_vs_permutations' in r else 'n/a'} | "
          f"{r['hinge_max_abs_diff_vs_linear']:.3g} |")
    for s in sv["skipped"]:
        A(f"\nSkipped {s['target']}: {s['reason']}.")
    A("")

    A("## Evaluation counts\n")
    A("| players p | subset enumeration 2^p | permutation enumeration p! x p |")
    A("|--:|--:|--:|")
    for r in out["evaluation_counts"]:
        A(f"| {r['p']} | {r['subsets']:,} | {r['permutations']:,} |")
    tm = out["retail_subset_timing_seconds"]
    A(f"\nExact subset Shapley for {tm['target']} (p = {tm['p']}, {tm['n_evaluations']:,} "
      f"evaluations): {tm['seconds']:.3f} s on this machine (machine-dependent). "
      f"Closed-form vs subsets max difference: {tm['closed_vs_subsets_max']:.2e}.\n")

    cr = out["certified_radius"]
    A("## Certified ranking radius\n")
    A(f"Top of the ranking by Lambda_i (daily exported mass): {', '.join(cr['ranking'])}.\n")
    A("| pair | gap in Lambda | certified eps* | certified at eps = 1 |")
    A("|---|--:|--:|---|")
    for p in cr["pairs"]:
        A(f"| {p['pair'][0]} > {p['pair'][1]} | {_g(p['gap'])} | {_g(p['eps_star'])} | "
          f"{'yes' if p['at_least_one'] else 'no'} |")
    A("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
