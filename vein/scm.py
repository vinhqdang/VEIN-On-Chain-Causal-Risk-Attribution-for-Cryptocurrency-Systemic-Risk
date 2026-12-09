"""Structural Causal Model (algorithm.md Sections 2.3-2.5).

The structural equation for each entity i is

    S_{i,t} = f_i( S_{i,t-1}, S_{pa(i), t-1},  F_{pa(i)->i, t}, Z_t,  U_{i,t} )

with pa(i) read off the observed on-chain graph (NOT statistically inferred).
f_i is the only estimated component: a ridge-regularized linear map. Its regressors are, in
this order, the entity's own lagged stress (only when own_lag=True), the lagged parent
stresses, the contemporaneous parent->i flows, and the optional exogenous block Z_t (for
example the market factor, fitted with fit(..., exog=...)). With own_lag=False and no exog
the equation is the submitted specification, bit for bit:

    S_{i,t} = b_i + sum_p a_ip S_{p,t-1} + sum_p c_ip log(1 + F_{p->i,t}) + U_{i,t}.

The own-lag coefficient rho_i is stored as coef_[i]["rho"] (0.0 when off) and the exogenous
coefficients as coef_[i]["w_exog"]. The temporal lag on parent stress (identifying
assumption A1, blockchain timestamping) makes the multi-entity system a well-defined
recursive dynamical system even when the flow graph contains cycles: the own lag and the
parent stresses are both lagged, so the system is simulated forward one period at a time.

This module fits {f_i}, exposes forward simulation with do-interventions, and
recovers exogenous shocks U (abduction) for counterfactual queries.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def _flow_span(flows: pd.DataFrame):
    """(first, last) day covered by a flow table, or None if it is empty."""
    if flows is None or len(flows) == 0:
        return None
    days = pd.to_datetime(flows["day"])
    return (pd.Timestamp(days.min()), pd.Timestamp(days.max()))


def _has_exog(c: dict) -> bool:
    w = c.get("w_exog")
    return w is not None and len(w) > 0


class StructuralCausalModel:
    def __init__(self, graph: dict, alpha: float = 1.0, own_lag: bool = False):
        self.graph = graph
        self.nodes = graph["nodes"]
        self.parents = graph["parents"]
        self.alpha = alpha
        self.own_lag = bool(own_lag)
        self.coef_: dict[str, dict] = {}     # entity -> {parents, w_stress, w_flow, b, rho, w_exog}
        self.resid_: dict[str, pd.Series] = {}
        self.stress_cols: list[str] = []
        self.flow_span_: tuple | None = None  # (first, last) flow day the lookup covers
        self.exog_names_: list[str] = []      # columns of the exogenous block Z_t
        self._exog_map: dict | None = None    # day -> Z_t vector
        self.exog_span_: tuple | None = None  # (first, last) day the exogenous lookup covers

    # ------------------------------------------------------------------ fit
    def _flow_feature(self, flows_pivot, parent, child, index):
        key = (parent, child)
        if key in flows_pivot:
            return np.log1p(flows_pivot[key].reindex(index).fillna(0.0).values)
        return np.zeros(len(index))

    def fit(self, stress: pd.DataFrame, flows: pd.DataFrame, exog: pd.DataFrame | None = None):
        self.stress_cols = list(stress.columns)
        for e in self.stress_cols:
            if e in self.parents.get(e, []):
                raise ValueError(f"{e} is listed as its own parent; persistence is own_lag")
        # pivot flows -> dict[(from,to)] = daily usd series
        fp = {}
        for (i, j), g in flows.groupby(["from_entity", "to_entity"]):
            fp[(i, j)] = g.set_index("day").usd_volume
        self._flows_pivot = fp
        self.flow_span_ = _flow_span(flows)
        idx = stress.index
        if exog is not None:
            exog = pd.DataFrame(exog).reindex(idx)
            if exog.isna().to_numpy().any():
                raise ValueError("exog must have a row for every row of the stress panel")
            self.exog_names_ = [str(c) for c in exog.columns]
            exog_vals = exog.to_numpy(dtype=float)
            self.set_exog(exog)
        else:
            self.exog_names_ = []
            exog_vals = np.zeros((len(idx), 0))
        K = len(self.exog_names_)
        o = 1 if self.own_lag else 0

        for ent in self.stress_cols:
            par = [p for p in self.parents.get(ent, []) if p in self.stress_cols]
            y = stress[ent].values[1:]                      # S_{i,t}, t>=1
            feats = []
            names = []
            if self.own_lag:
                feats.append(stress[ent].values[:-1])       # S_{i,t-1}
                names.append(f"own[{ent}]")
            for p in par:
                feats.append(stress[p].values[:-1])         # S_{p,t-1}
                names.append(f"stress[{p}]")
            for p in par:
                ff = self._flow_feature(fp, p, ent, idx)[1:]  # F_{p->i,t}
                feats.append(ff)
                names.append(f"flow[{p}->{ent}]")
            for k, c in enumerate(self.exog_names_):
                feats.append(exog_vals[1:, k])              # Z_{k,t}
                names.append(f"exog[{c}]")
            if feats:
                X = np.column_stack(feats)
            else:
                X = np.zeros((len(y), 0))
            if X.shape[1] == 0:
                # no regressors: pure exogenous entity, f_i = mean
                b = float(np.mean(y)) if len(y) else 0.0
                self.coef_[ent] = {"parents": [], "w_stress": np.array([]),
                                   "w_flow": np.array([]), "b": b, "names": [],
                                   "rho": 0.0, "w_exog": np.zeros(K)}
                pred = np.full(len(y), b)
            else:
                model = Ridge(alpha=self.alpha, fit_intercept=True)
                model.shape_in = X.shape[1]
                model.fit(X, y)
                npar = len(par)
                self.coef_[ent] = {
                    "parents": par,
                    "w_stress": model.coef_[o:o + npar],
                    "w_flow": model.coef_[o + npar:o + 2 * npar],
                    "b": float(model.intercept_),
                    "names": names,
                    "rho": float(model.coef_[0]) if self.own_lag else 0.0,
                    "w_exog": model.coef_[o + 2 * npar:],
                }
                pred = model.predict(X)
            self.resid_[ent] = pd.Series(y - pred, index=idx[1:])
        return self

    # ----------------------------------------------------------- evaluate f_i
    def _f(self, ent, prev_stress: dict, flow_t: dict, z_t=None) -> float:
        c = self.coef_[ent]
        val = c["b"]
        rho = c.get("rho", 0.0)
        if rho != 0.0:
            val += rho * prev_stress.get(ent, 0.0)
        for k, p in enumerate(c["parents"]):
            val += c["w_stress"][k] * prev_stress.get(p, 0.0)
            val += c["w_flow"][k] * np.log1p(flow_t.get((p, ent), 0.0))
        if _has_exog(c):
            if z_t is None:
                raise ValueError(f"the equation of {ent} has exogenous terms; no Z_t given")
            val += float(np.dot(c["w_exog"], z_t))
        return val

    # ------------------------------------------------------- exogenous block
    def set_exog(self, exog: pd.DataFrame):
        """Repoint the exogenous lookup Z_t to a table indexed by day (columns as in fit)."""
        df = pd.DataFrame(exog)
        cols = [str(c) for c in df.columns]
        if self.exog_names_ and cols != self.exog_names_:
            raise ValueError("exog columns differ from those the model was fitted with")
        self._exog_map = {pd.Timestamp(t): row
                          for t, row in zip(df.index, df.to_numpy(dtype=float))}
        self.exog_span_ = ((pd.Timestamp(df.index.min()), pd.Timestamp(df.index.max()))
                           if len(df) else None)
        return self

    @property
    def uses_exog(self) -> bool:
        return any(_has_exog(c) for c in self.coef_.values())

    def exog_on(self, day) -> np.ndarray:
        """Z_t on a day (the exogenous block of the day's equations)."""
        if self._exog_map is None:
            raise ValueError("no exogenous table: call set_exog() or fit(exog=...)")
        key = pd.Timestamp(day)
        if key not in self._exog_map:
            raise ValueError(f"exogenous table has no row for {key}")
        return self._exog_map[key]

    def set_flows(self, flows: pd.DataFrame):
        """Repoint the flow lookup (e.g. to full-window flows for event sim).

        Builds an O(1) dict {(from,to,day): usd_volume} — simulate() queries this
        millions of times in the Monte Carlo, so a dict beats per-call filtering.
        """
        self._flows_pivot = {(i, j): g.set_index("day").usd_volume
                             for (i, j), g in flows.groupby(["from_entity", "to_entity"])}
        agg = flows.groupby(["from_entity", "to_entity", "day"]).usd_volume.sum()
        self._flow_map = {(i, j, pd.Timestamp(d)): float(v)
                          for (i, j, d), v in agg.items()}
        self.flow_span_ = _flow_span(flows)
        return self

    def flow_on(self, parent, child, day) -> float:
        fm = getattr(self, "_flow_map", None)
        if fm is not None:
            return fm.get((parent, child, pd.Timestamp(day)), 0.0)
        s = self._flows_pivot.get((parent, child))
        if s is None:
            return 0.0
        try:
            return float(s.loc[s.index == day].sum())
        except Exception:
            return 0.0

    # ------------------------------------------------------ forward simulation
    def simulate(self, days, init_stress: dict, U: dict,
                 do: dict | None = None) -> pd.DataFrame:
        """Simulate the stress system forward over `days`.

        init_stress: stress at day before the window (dict entity->value)
        U: dict entity-> array of exogenous shocks aligned to `days`
        do: dict entity-> array (or scalar) forcing that entity's stress
            (severs its structural equation / parents per the do-operator).
        """
        do = do or {}
        prev = dict(init_stress)
        out = {e: np.zeros(len(days)) for e in self.stress_cols}
        uses_exog = self.uses_exog
        for ti, day in enumerate(days):
            cur = {}
            flow_t = {}
            z_t = self.exog_on(day) if uses_exog else None
            for e in self.stress_cols:
                for p in self.coef_[e]["parents"]:
                    flow_t[(p, e)] = self.flow_on(p, e, day)
            for e in self.stress_cols:
                if e in do:
                    dv = do[e]
                    cur[e] = float(dv[ti] if np.ndim(dv) else dv)
                else:
                    u = U.get(e, np.zeros(len(days)))
                    cur[e] = self._f(e, prev, flow_t, z_t) + (u[ti] if ti < len(u) else 0.0)
            for e in self.stress_cols:
                out[e][ti] = cur[e]
            prev = cur
        return pd.DataFrame(out, index=pd.DatetimeIndex(days))

    # --------------------------------------------------------------- abduction
    def abduct(self, stress: pd.DataFrame, days) -> dict:
        """Recover realized exogenous shocks U_hat over `days` (Pearl step 1)."""
        U = {}
        for e in self.stress_cols:
            ser = self.resid_[e].reindex(pd.DatetimeIndex(days)).fillna(0.0)
            U[e] = ser.values
        return U

    def event_residuals(self, stress: pd.DataFrame, days,
                        init_stress: dict | None = None) -> dict:
        """Full abduction: invert the structural equations on the observed path.

        U_{e,t} = S_{e,t} - f_e(S_{t-1}, F_t, Z_t), with the lagged stress taken from
        the observed path (init_stress for the first day when `stress` has no
        earlier row) and the flows from set_flows(). Replaying simulate() with
        these shocks and the observed stress of the intervened entities
        reproduces the observed stress of every other entity exactly.

        Unlike abduct(), this does not rely on the pre-event residuals, which
        are zero on the event window (legacy_zero behaviour).

        Requires the observed stress on every day of `days`, a flow span
        (from fit() or set_flows()) that covers the first and last day, and, when the
        model has exogenous terms, an exogenous table covering the window (set_exog()).
        """
        idx = stress.index
        days = pd.DatetimeIndex(days)
        missing = days.difference(idx)
        if len(missing):
            raise ValueError(f"full abduction needs observed stress on every day; "
                             f"{len(missing)} day(s) missing, first {missing[0]}")
        if self.flow_span_ is None or not (self.flow_span_[0] <= days[0]
                                           and days[-1] <= self.flow_span_[1]):
            raise ValueError("full abduction needs flows covering the event window; "
                             "call set_flows() with flows spanning the window")
        uses_exog = self.uses_exog
        if uses_exog and (self.exog_span_ is None or not (self.exog_span_[0] <= days[0]
                                                          and days[-1] <= self.exog_span_[1])):
            raise ValueError("full abduction needs the exogenous table to cover the event "
                             "window; call set_exog() with rows spanning the window")
        U = {e: np.zeros(len(days)) for e in self.stress_cols}
        for ti, day in enumerate(days):
            day = pd.Timestamp(day)
            pos = idx.get_loc(day)
            if pos > 0:
                prev = stress.iloc[pos - 1].to_dict()
            elif init_stress is not None:
                prev = dict(init_stress)
            else:
                raise ValueError("event_residuals needs a stress row before the first day or init_stress")
            flow_t = {(p, e): self.flow_on(p, e, day)
                      for e in self.stress_cols for p in self.coef_[e]["parents"]}
            z_t = self.exog_on(day) if uses_exog else None
            for e in self.stress_cols:
                U[e][ti] = float(stress.loc[day, e]) - self._f(e, prev, flow_t, z_t)
        return U

    def residual_std(self) -> dict:
        return {e: float(self.resid_[e].std() or 0.0) for e in self.stress_cols}
