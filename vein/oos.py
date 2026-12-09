"""Out-of-sample R^2 of the hourly stress equations, with own-lag and graph-free baselines.

Design. For every event hour t (48 hours, Oct 10-11) and every entity i, each model is refit on
all design rows whose target hour is before t (an expanding window that starts at the first
fit-window row, ridge alpha = 1 with intercept, the same estimator as the SCM) and predicts
S_{i,t} from information dated t - 1 (stress) and t (flows and exogenous terms, contemporaneous
as in the SCM). Nothing from hour t or later enters a prediction.

A model is a spec {"parents": {entity: [parents]}, "own": bool, "flows": "t" | "t-1" | None,
"exog": bool}. Its regressors are, in this order: the own lag S_{i,t-1} (if own), the parent
stresses S_{p,t-1}, the parent flows log1p(F_{p->i,t}) (or F_{p->i,t-1}), and the exogenous
columns Z_t. default_specs() gives the four submitted models:

  mean         intercept only: expanding historical mean (the benchmark)
  ar           own lag S_{i,t-1} only (AR(1); no graph, no flows)
  network      the SCM equation of the observed graph: lagged parent stress + log1p parent flows
               (an entity without parents falls back to the mean)
  ar_network   own lag plus the network regressors (does the graph add to the own lag?)

Out-of-sample R^2 (Campbell-Thompson):  R2_OS(m) = 1 - SSE(m) / SSE(mean), over the event cells.
Stress series are z-scored, so SSE pools across entities on a common scale. Increment of a model
over a base model: 1 - SSE(m) / SSE(base), with a circular block bootstrap over event hours (all
entities of a drawn hour travel together). Block lengths are a grid; a block of T or more hours
has one block, so no interval is reported for it. The event window has 48 hours, so with 24-hour
blocks there are only two blocks: the intervals are indicative.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from . import risk
from .scm import StructuralCausalModel

MODELS = ("mean", "ar", "network", "ar_network")
BLOCK_GRID = (6, 12, 24, 48)


def default_specs(parents: dict) -> dict:
    """The four submitted models as specs, with the observed graph's parents."""
    return {"mean": {"parents": {}, "own": False, "flows": None, "exog": False},
            "ar": {"parents": {}, "own": True, "flows": None, "exog": False},
            "network": {"parents": parents, "own": False, "flows": "t", "exog": False},
            "ar_network": {"parents": parents, "own": True, "flows": "t", "exog": False}}


def main_specs(parents: dict, own_lag: bool = True, with_factor: bool = True) -> dict:
    """The revision R1 model set: mean, ar, network (submitted, no own lag), ar_network (main when
    own_lag), and the market-factor models ar_factor and ar_network_factor (with_factor).
    Factor models need an exog table (the market factor) in rolling_one_step."""
    specs = default_specs(parents)
    specs["ar_network"]["own"] = bool(own_lag)
    if with_factor:
        specs["ar_factor"] = {"parents": {}, "own": True, "flows": None, "exog": True}
        specs["ar_network_factor"] = {"parents": parents, "own": True, "flows": "t", "exog": True}
    return specs


def main_pairs(with_factor: bool = True) -> list:
    """(num, den) increments of the revision R1 report: each model against the mean, then the
    network and factor increments over the own-lag model."""
    vs_mean = ["ar", "network", "ar_network"] + (["ar_factor", "ar_network_factor"] if with_factor else [])
    gains = [("network", "ar"), ("ar_network", "ar")]
    if with_factor:
        gains += [("ar_factor", "ar"), ("ar_network_factor", "ar"),
                  ("ar_network_factor", "ar_factor"), ("ar_network", "ar_factor")]
    return [(m, "mean") for m in vs_mean] + gains


def _predict(X, y, r, alpha):
    """Fit on rows [0, r) and predict row r (intercept only when X has no columns)."""
    if X.shape[1] == 0 or r < 3:
        return float(np.mean(y[:r]))
    m = Ridge(alpha=alpha, fit_intercept=True).fit(X[:r], y[:r])
    return float(m.predict(X[r:r + 1])[0])


def _flow_pivot(flows: pd.DataFrame) -> dict:
    return {(i, j): g.set_index("day").usd_volume
            for (i, j), g in flows.groupby(["from_entity", "to_entity"])}


def _flow_feature(fp: dict, parent, child, index) -> np.ndarray:
    """log1p of the flow parent -> child on each day of index (zeros when there is none)."""
    key = (parent, child)
    if key in fp:
        return np.log1p(fp[key].reindex(index).fillna(0.0).values)
    return np.zeros(len(index))


def _spec_design(stress: pd.DataFrame, fp: dict, e, spec: dict, nodes, ex, idx) -> np.ndarray:
    """Regressor rows (one per design row, i.e. per target hour after the first) of one spec."""
    par = [p for p in spec.get("parents", {}).get(e, []) if p in nodes and p != e]
    cols = []
    if spec.get("own"):
        cols.append(stress[e].values[:-1])
    for p in par:
        cols.append(stress[p].values[:-1])
    flows = spec.get("flows")
    if flows == "t":
        cols += [_flow_feature(fp, p, e, idx)[1:] for p in par]
    elif flows == "t-1":
        cols += [_flow_feature(fp, p, e, idx)[:-1] for p in par]
    elif flows is not None:
        raise ValueError(f"unknown flow timing: {flows!r}")
    if spec.get("exog"):
        if ex is None:
            raise ValueError("a spec uses exogenous terms but no exog table was given")
        cols += [ex[1:, k] for k in range(ex.shape[1])]
    return np.column_stack(cols) if cols else np.zeros((len(idx) - 1, 0))


def rolling_one_step(stress, flows, ev_index, specs: dict | None = None,
                     alpha: float = 1.0, exog: pd.DataFrame | None = None) -> dict:
    """Per-cell predictions of every spec on the event hours (see module docstring).

    specs maps a model name to its spec (default_specs gives the submitted four; "mean" must be
    among them). exog is a DataFrame indexed like stress, required by specs with exog=True.
    Returns arrays over cells ordered by (entity, event step): ent, step, y, pred[model].

    The legacy call rolling_one_step(scm, stress, flows, ev_index) is still accepted: the fitted
    scm's graph gives the specs of the four submitted models."""
    if isinstance(stress, StructuralCausalModel):
        scm = stress
        stress, flows, ev_index = flows, ev_index, specs
        specs = default_specs(scm.parents)
    if specs is None:
        raise ValueError("pass the model specs (see default_specs)")
    if "mean" not in specs:
        raise ValueError("specs must include the 'mean' benchmark")
    ev_index = pd.DatetimeIndex(ev_index)
    idx = stress.index
    rows_ev = np.array([idx.get_loc(t) - 1 for t in ev_index])   # design row = time pos - 1
    nodes = list(stress.columns)
    fp = _flow_pivot(flows)
    ex = None if exog is None else pd.DataFrame(exog).reindex(idx).to_numpy(dtype=float)
    out = {"nodes": nodes, "ent": [], "step": [], "y": [], "pred": {m: [] for m in specs}}
    for k, e in enumerate(nodes):
        y = stress[e].values[1:]
        Xs = {m: _spec_design(stress, fp, e, spec, nodes, ex, idx) for m, spec in specs.items()}
        for s, r in enumerate(rows_ev):
            out["ent"].append(k); out["step"].append(s); out["y"].append(float(y[r]))
            for m in specs:
                out["pred"][m].append(_predict(Xs[m], y, int(r), alpha))
    for key in ("ent", "step", "y"):
        out[key] = np.array(out[key])
    out["pred"] = {m: np.array(v) for m, v in out["pred"].items()}
    return out


def _ratio_stat(S, num_idx, den_idx, idx):
    """1 - sum(S[idx, num]) / sum(S[idx, den]) for a (T, K) per-step SSE matrix."""
    den = S[idx, den_idx].sum()
    return float("nan") if den <= 1e-12 else float(1 - S[idx, num_idx].sum() / den)


def summarize(res: dict, B: int = 2000, block_len: int = 24, seed: int = 7,
              base: str = "ar", pairs=None, blocks=BLOCK_GRID, store_draws: bool = False) -> dict:
    """R2_OS per model (pooled and per entity), increments over `base` and bootstrap intervals.

    Legacy keys (pooled, increment_over_ar, by_entity) keep their meaning for the four submitted
    models: increments are over "ar", and 24- and 8-hour block intervals are reported as before.
    pairs: list of (model, reference) increments, default every model except mean and the base.
    blocks: block lengths of the grid, reported per pair in pairs[...]["ci95"][str(L)] (None when
    L >= T, since then the circular bootstrap has a single block). n_blocks = ceil(T / L).
    store_draws keeps the B bootstrap draws of every interval in pairs[...]["draws"]."""
    nodes = res["nodes"]
    models = list(res["pred"].keys())
    if "mean" not in models:
        raise ValueError("summary needs the 'mean' benchmark")
    T = int(res["step"].max()) + 1
    err = {m: (res["pred"][m] - res["y"]) ** 2 for m in models}
    S = np.zeros((T, len(models)))
    for k, m in enumerate(models):
        S[:, k] = np.bincount(res["step"], weights=err[m], minlength=T)
    mi = {m: k for k, m in enumerate(models)}

    def pooled(num, den, idx=slice(None)):
        return _ratio_stat(S, mi[num], mi[den], idx)

    cache = {}

    def draws(num, den, bl):
        key = (num, den, bl)
        if key not in cache:
            rng = np.random.default_rng(seed)
            v = np.array([pooled(num, den, risk.moving_block_indices(T, T, bl, rng)) for _ in range(B)])
            cache[key] = v[np.isfinite(v)]
        return cache[key]

    def ci(v):
        return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]

    out = {"design": "expanding-window ridge refit (alpha=1) before each event hour; one-step ahead",
           "n_event_hours": T, "n_cells": int(len(res["y"])), "bootstrap": {
               "kind": "circular block over event hours", "B": B, "block_len": block_len,
               "block_len_sensitivity": 8, "note": "48 hours = 2 blocks of 24: indicative only",
               "block_grid": list(blocks)},
           "pooled": {}, "increment_over_ar": {}, "by_entity": {}, "pairs": {}}
    out["pooled"]["sse"] = {m: float(S[:, mi[m]].sum()) for m in models}
    for m in models[1:]:
        v, v8 = draws(m, "mean", block_len), draws(m, "mean", 8)
        out["pooled"][m] = {"r2_os": pooled(m, "mean"), "ci95": ci(v), "ci95_block8": ci(v8)}
    for m in models:
        if m in ("mean", "ar"):
            continue
        v, v8 = draws(m, "ar", block_len), draws(m, "ar", 8)
        out["increment_over_ar"][m] = {"gain": pooled(m, "ar"), "ci95": ci(v), "ci95_block8": ci(v8),
                                       "boot_mean": float(np.mean(v))}
    for k, e in enumerate(nodes):
        sel = res["ent"] == k
        base_sse = err["mean"][sel].sum()
        row = {"sse_mean": float(base_sse)}
        for m in models[1:]:
            row[m] = float(1 - err[m][sel].sum() / base_sse) if base_sse > 1e-12 else None
        a = err["ar"][sel].sum()
        for m in models:
            if m in ("mean", "ar"):
                continue
            row[f"{m}_vs_ar"] = float(1 - err[m][sel].sum() / a) if a > 1e-12 else None
        out["by_entity"][e] = row
    for m in models[1:]:
        v = [r[m] for r in out["by_entity"].values() if r[m] is not None]
        out["pooled"][m]["macro_mean_r2_os"] = float(np.mean(v)) if v else None
    out["pooled"]["note"] = "pooled R2_OS weights entities by benchmark SSE (Aave dominates); macro_mean_r2_os is the equal-weight mean over entities"

    if pairs is None:
        pairs = [(m, base) for m in models if m not in ("mean", base)]
    for num, den in pairs:
        key = f"{num}|{den}"
        entry = {"gain": pooled(num, den), "n_blocks": {}, "ci95": {}}
        if store_draws:
            entry["draws"] = {}
        for bl in blocks:
            entry["n_blocks"][str(bl)] = int(math.ceil(T / bl))
            if bl >= T:
                entry["ci95"][str(bl)] = None
                continue
            v = draws(num, den, bl)
            entry["ci95"][str(bl)] = ci(v)
            if store_draws:
                entry["draws"][str(bl)] = [float(x) for x in v]
        out["pairs"][key] = entry
    return out
