"""Fit one episode under a revision R1 specification, shared by the R7-R13 scripts.

load_episode() builds the hourly context of vein/pipeline.py for an episode (oct2025, ftx, svb),
drops the entities whose fit-window stress has zero standard deviation (they cannot be fitted;
the names are recorded in the result as zero_stress_dropped), restricts the observed graph to the
remaining nodes, fits the structural model on the pre-event rows and assembles the event-window
quantities every counterfactual needs (initial state, s*, pre-crisis median, drift, observed path).

Nothing here reads outcomes: the graph, top-k, factor loadings, component screen and s* all use
pre-event rows only (see vein/pipeline.py and vein/factors.py).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from . import fastscm as fs, hourly_stress as hs, pipeline as pl, risk
from .scm import StructuralCausalModel

S_STAR_Q = 0.95


def restrict_graph(graph: dict, nodes) -> dict:
    """The graph on `nodes`: parents and edges between kept entities only."""
    keep = set(nodes)
    return {"nodes": [n for n in nodes],
            "edges": [e for e in graph.get("edges", []) if e["from"] in keep and e["to"] in keep],
            "parents": {n: [p for p in graph.get("parents", {}).get(n, []) if p in keep] for n in nodes}}


def load_episode(episode: str = "oct2025", *, own_lag: bool = True, graph_window: str = "fit",
                 topk_window: str = "fit", retail_mode: str = "aggregate", min_usd: float = 1e5,
                 label_variant: str = "main", stress_spec: str = "main", k: int = 12,
                 factor: bool = False, graph: dict | None = None, ctx=None) -> SimpleNamespace:
    """One fitted episode. graph overrides the observed graph (for example a reversed or a
    stress-Granger graph on the same panel); the default is the context's graph."""
    if ctx is None:
        ctx = pl.build_hourly_context(k=k, graph_window=graph_window, topk_window=topk_window,
                                      retail_mode=retail_mode, stress_spec=stress_spec,
                                      label_variant=label_variant, min_usd=min_usd, own_lag=own_lag,
                                      episode=episode)
    full = ctx.stress
    ev0, ev1 = ctx.event_start, ctx.event_end
    est_all = full.index[full.index < ev0]
    zero = hs.zero_stress_entities(full, est_all)
    stress_all = full.drop(columns=zero)
    nodes = list(stress_all.columns)
    base_graph = ctx.graph if graph is None else graph
    g = restrict_graph(base_graph, nodes)
    Z = None
    factor_info = None
    if factor:
        fac = pl.market_factor(ctx)
        Z = fac.Z().reindex(full.index)
        if Z.isna().to_numpy().any():
            raise ValueError(f"{episode}: market factor has no value on every stress hour")
        factor_info = fac
    est = stress_all.index[stress_all.index < ev0]
    hs.assert_nonzero_stress(stress_all, est)
    flows = ctx.flows
    flows_fit = flows[flows.day < ev0]
    stress_fit = stress_all.loc[est]
    Z_fit = None if Z is None else Z.loc[est]
    scm = StructuralCausalModel(g, alpha=1.0, own_lag=own_lag).fit(stress_fit, flows_fit,
                                                                   exog=Z_fit)
    scm.set_flows(flows)
    if Z is not None:
        scm.set_exog(Z)
    ev = stress_all.index[(stress_all.index >= ev0) & (stress_all.index <= ev1)]
    pos0 = stress_all.index.get_loc(ev[0])
    S_prev0 = stress_all.iloc[pos0 - 1][nodes].values.astype(float)
    init = {e: float(S_prev0[i]) for i, e in enumerate(nodes)}
    s_star = risk.fit_window_s_star(stress_all, est, S_STAR_Q)
    s_vec = np.array([s_star[e] for e in nodes])
    precrisis = stress_fit.median()[nodes].values.astype(float)
    S_obs = stress_all.loc[ev, nodes].values.astype(float)
    sys = fs.from_scm(scm)
    Z_ev = fs.exog_matrix(scm, ev) if scm.uses_exog else None
    C = fs.drift(sys, fs.log_flows(scm, ev), Z_ev)
    return SimpleNamespace(
        episode=episode, ctx=ctx, scm=scm, sys=sys, nodes=nodes, graph=g,
        stress=stress_all, stress_fit=stress_fit, flows=flows, flows_fit=flows_fit,
        est=est, ev=ev, ev0=ev0, ev1=ev1, init=init, S_prev0=S_prev0, s_star=s_star, s_vec=s_vec,
        precrisis=precrisis, S_obs=S_obs, C=C, Z=Z, Z_fit=Z_fit, Z_ev=Z_ev,
        zero_stress_dropped=list(zero), factor=factor_info,
        spec={"own_lag": bool(own_lag), "graph_window": graph_window, "topk_window": topk_window,
              "retail_mode": retail_mode, "stress_spec": stress_spec, "label_variant": label_variant,
              "min_usd": float(min_usd), "k": int(k), "episode": episode, "factor": bool(factor)})


def named_entities(nodes) -> list:
    """Entities of the stress panel that are named (not retail classes and not the retail node)."""
    from . import entity_resolution as er
    return [n for n in nodes if not er.is_retail_name(n)]


def finite(x) -> bool:
    return bool(np.all(np.isfinite(np.asarray(x, dtype=float))))


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    v = spearmanr(np.asarray(a, dtype=float), np.asarray(b, dtype=float)).statistic
    return float(v) if np.isfinite(v) else float("nan")


def ci(x, lo: float = 0.025, hi: float = 0.975):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return [None, None]
    return [float(np.quantile(x, lo)), float(np.quantile(x, hi))]
