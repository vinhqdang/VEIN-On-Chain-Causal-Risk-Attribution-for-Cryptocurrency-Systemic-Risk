"""Label coverage of the ledger flows by episode (revision R1, plan 3.7).

Computed offline from the stored snapshot rows (retail-split rows for the flows of every side,
flow rows for the model panel) and from results/coverage.json (full-extract totals D0).

Definitions, per episode and per window (full, fit = before the event start, event = the two or
three event days), in USD:
  D0    total panel-token USD in the extract (full window only: coverage.json has no fit/event
        split). Converted with the window-mean ETH price, as coverage.json does; see D0_ADJUSTED.
  D1    entity-touching flow: at least one side labelled, mint/burn excluded, same-entity flow
        excluded.
  N     named-to-named distinct: both sides labelled, different entities (a subset of D1).
  I     same-entity internal: both sides labelled with one entity.
  P     retained in the model panel: volume of the top-k panel (aggregate mode, fit-window
        ranking, minimum row volume 1e3 USD) with at least one named side (a subset of D1).
  M     mint/burn volume (outside D1).
Ratios: D1/D0, N/D1, I/(D1+I), P/D1, M/D0.

USD conversion is the model's (daily ETH/USD for ETH-denominated tokens, as in
bq_flows.postprocess_flow_rows). D0 from coverage.json uses one window-mean ETH price, so it is
bridged to the daily convention with one factor per token, r_t = (daily USD of token t on the
split rows) / (window-mean USD of token t on the same rows): D0_ADJUSTED = sum_t D0_t * r_t.
The factor is measured on labelled-touching rows and applied to the whole extract (an estimate).

By entity type: 'cex' (labelled CEX and other named entities), 'custodian' (Copper, Ceffu),
'defi' (Aave, MakerSky, Ethena, Lido), 'retail' (the unlabelled classes). A row counts for every
type it touches. Shares with a named counterparty and with an unlabelled counterparty are taken
over the D1 rows touching the type; a retail class always has a named counterparty in these rows
(unlabelled-to-unlabelled flow is not in the extract query), so its unlabelled share is 0 by design.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import bq_flows, config, entity_resolution as er, snapshot as snap

CUSTODIANS = {"Copper", "Ceffu"}
DEFI = {"Aave", "MakerSky", "Ethena", "Lido"}
TYPES = ["cex", "custodian", "defi", "retail"]
TOPK = 12
MIN_ROW_USD = 1e3
EPISODES = {
    "oct25": {"label": "Oct-2025 cascade", "extract": "oct25_hourly", "coverage_key": "oct25_hourly",
              "d0_tokens": "panel", "window": (dt.date(2025, 9, 15), dt.date(2025, 10, 25)),
              "fit_end": dt.date(2025, 10, 10), "event_end": dt.date(2025, 10, 12)},
    "ftx": {"label": "FTX collapse", "extract": "ftx_ext", "coverage_key": "ftx_ext",
            "d0_tokens": "panel", "window": (dt.date(2022, 10, 1), dt.date(2022, 11, 16)),
            "fit_end": dt.date(2022, 11, 8), "event_end": dt.date(2022, 11, 12)},
    "svb": {"label": "SVB failure", "extract": "svb_ext", "coverage_key": "svb_ext",
            "d0_tokens": "panel", "window": (dt.date(2023, 2, 1), dt.date(2023, 3, 16)),
            "fit_end": dt.date(2023, 3, 10), "event_end": dt.date(2023, 3, 14)},
}
TOKENS_BY_EPISODE = {"oct25": snap.HOURLY_TOKENS, "ftx": snap.EVENT_TOKENS, "svb": snap.EVENT_TOKENS}


def _split_frame(raw) -> pd.DataFrame:
    df = pd.DataFrame(raw).copy()
    df["day"] = pd.to_datetime(df["day"], utc=True).dt.tz_localize(None)
    df["volume"] = pd.to_numeric(df["volume"]).astype(float)
    df["n_tx"] = pd.to_numeric(df["n_tx"]).astype(int)
    return df


def usd_frames(df: pd.DataFrame, eth_px: pd.Series | None, mean_px: float | None) -> pd.DataFrame:
    """Adds usd_daily (model convention) and usd_mean (window-mean ETH) to raw rows."""
    eth = df["token"].isin(bq_flows.ETH_TOKENS).to_numpy()
    daily = np.ones(len(df))
    if eth.any():
        if eth_px is None:
            raise ValueError("ETH price series required for ETH-denominated tokens")
        daily[eth] = bq_flows._eth_lookup(eth_px, df.loc[eth, "day"].dt.floor("D"))
    mean = np.where(eth, float(mean_px) if eth.any() else 1.0, 1.0)
    out = df.copy()
    out["usd_daily"] = out["volume"].to_numpy() * daily
    out["usd_mean"] = out["volume"].to_numpy() * mean
    return out


def classify(df: pd.DataFrame) -> pd.DataFrame:
    """Adds the side names (labelled sides normalised as postprocess does), the category of each
    row (mint_burn, same_entity, named_named, one_side) and the entity types of both sides."""
    out = df.copy()
    lab_f = out["from_src"].ne("retail").to_numpy()
    lab_t = out["to_src"].ne("retail").to_numpy()
    names = pd.unique(pd.concat([out["from_entity"], out["to_entity"]]))
    norm = {n: (er.normalize_entity(n) if n not in ("retail",) and not er.is_retail_name(n) else n)
            for n in names}
    out["fe"] = out["from_entity"].map(norm)
    out["te"] = out["to_entity"].map(norm)
    mb = out["from_entity"].eq("retail_mintburn") | out["to_entity"].eq("retail_mintburn")
    same = lab_f & lab_t & out["fe"].eq(out["te"]).to_numpy()
    cat = np.select([mb.to_numpy(), same, lab_f & lab_t, lab_f | lab_t],
                    ["mint_burn", "same_entity", "named_named", "one_side"], default="none")
    out["cat"] = cat
    out["lab_f"], out["lab_t"] = lab_f, lab_t
    out["type_f"] = [_type(n, lab) for n, lab in zip(out["fe"], lab_f)]
    out["type_t"] = [_type(n, lab) for n, lab in zip(out["te"], lab_t)]
    return out


def _type(name: str, labelled: bool) -> str:
    if not labelled or er.is_retail_name(name):
        return "retail"
    if name in CUSTODIANS:
        return "custodian"
    if name in DEFI:
        return "defi"
    return "cex"


def _sum(df, mask) -> float:
    return float(df.loc[mask, "usd_daily"].sum())


def window_block(df: pd.DataFrame, flows_panel: pd.DataFrame, d0: float | None, lo, hi) -> dict:
    """Coverage numbers on the rows with lo <= day < hi (hi exclusive)."""
    m = (df["day"] >= pd.Timestamp(lo)) & (df["day"] < pd.Timestamp(hi))
    r = df[m]
    p = flows_panel[(flows_panel["day"] >= pd.Timestamp(lo)) & (flows_panel["day"] < pd.Timestamp(hi))]
    kept_side = ~p["from_entity"].map(er.is_retail_name) | ~p["to_entity"].map(er.is_retail_name)
    P = float(p.loc[kept_side, "usd_volume"].sum())
    N = _sum(r, r["cat"].eq("named_named"))
    one = _sum(r, r["cat"].eq("one_side"))
    I = _sum(r, r["cat"].eq("same_entity"))
    M = _sum(r, r["cat"].eq("mint_burn"))
    D1 = N + one
    block = {"window": [str(pd.Timestamp(lo).date()), str(pd.Timestamp(hi).date())],
             "D0_usd": d0, "D1_usd": D1, "N_usd": N, "one_side_usd": one, "I_usd": I,
             "M_usd": M, "P_usd": P, "rows": int(len(r)),
             "ratios": {
                 "D1_over_D0": (D1 / d0) if d0 else None,
                 "N_over_D1": (N / D1) if D1 else None,
                 "I_over_D1_plus_I": (I / (D1 + I)) if (D1 + I) else None,
                 "P_over_D1": (P / D1) if D1 else None,
                 "M_over_D0": (M / d0) if d0 else None,
                 "I_over_D0": (I / d0) if d0 else None,
                 "N_over_D0": (N / d0) if d0 else None}}
    types = {}
    d1rows = r[r["cat"].isin(["named_named", "one_side"])]
    for t in TYPES:
        tf = d1rows["type_f"].eq(t).to_numpy()
        tt = d1rows["type_t"].eq(t).to_numpy()
        touch = d1rows[tf | tt]
        # the counterparty of a row for type t is its other side (the to side when both touch)
        other_labelled = np.where(tf, d1rows["lab_t"].to_numpy(), d1rows["lab_f"].to_numpy())[tf | tt]
        vol = float(touch["usd_daily"].sum())
        named = float(touch.loc[other_labelled, "usd_daily"].sum())
        types[t] = {"volume_usd": vol, "rows": int(len(touch)),
                    "share_named_counterparty": (named / vol) if vol else None,
                    "share_unlabelled_counterparty": ((vol - named) / vol) if vol else None}
    block["by_type"] = types
    return block


def by_token(df: pd.DataFrame) -> dict:
    out = {}
    for t, g in df.groupby("token"):
        d1 = g[g["cat"].isin(["named_named", "one_side"])]
        n = float(g.loc[g["cat"].eq("named_named"), "usd_daily"].sum())
        out[t] = {"usd_daily_all_rows": float(g["usd_daily"].sum()),
                  "D1_usd": float(d1["usd_daily"].sum()), "N_usd": n,
                  "N_over_D1": (n / float(d1["usd_daily"].sum())) if len(d1) else None}
    return out


def episode_panel(ep: str):
    """Model panel of an episode: top-k entities ranked on the fit window, aggregate mode."""
    spec = EPISODES[ep]
    s, e = spec["window"]
    tokens = TOKENS_BY_EPISODE[ep]
    rows = snap.flow_rows(s, e, tokens, "hour")
    needs_eth = any(t in bq_flows.ETH_TOKENS for t in tokens)
    eth = snap.eth_daily(s - dt.timedelta(days=1), e) if needs_eth else None
    flows = bq_flows.postprocess_flow_rows(rows, "hour", eth, MIN_ROW_USD)
    flows["day"] = pd.to_datetime(flows["day"])
    fit = flows[flows["day"] < pd.Timestamp(spec["fit_end"])]
    flows = er.top_k_entities(flows, k=TOPK, rank_flows=fit, retail_mode="aggregate")
    flows["day"] = pd.to_datetime(flows["day"])
    return flows


def episode_coverage(ep: str, coverage: dict) -> dict:
    spec = EPISODES[ep]
    s, e = spec["window"]
    tokens = TOKENS_BY_EPISODE[ep]
    raw = snap.retail_rows(s, e, tokens, "hour", spec["fit_end"])
    df = _split_frame(raw)
    eth = snap.eth_daily(s - dt.timedelta(days=1), e) if any(
        t in bq_flows.ETH_TOKENS for t in tokens) else None
    mean_px = bq_flows._eth_usd(s, e) if any(t in bq_flows.ETH_TOKENS for t in tokens) else None
    df = classify(usd_frames(df, eth, mean_px))

    cov = coverage[spec["coverage_key"]]
    panel_tok = cov.get("panel_tokens")
    panel_list = list(panel_tok["tokens"]) if panel_tok else list(tokens)
    d0_mean = float(panel_tok["total_usd"]) if panel_tok else float(cov["total_usd"])
    by_tok_mean = {t: float(cov["by_token_usd"][t]) for t in panel_list}
    # bridge to the daily-ETH convention, one factor per token (1 for stablecoins and sUSDe)
    r = {}
    for t in panel_list:
        g = df[df["token"].eq(t)]
        mu = float(g["usd_mean"].sum())
        r[t] = float(g["usd_daily"].sum() / mu) if mu else 1.0
    d0_adj = float(sum(by_tok_mean[t] * r[t] for t in panel_list))

    panel = episode_panel(ep)
    full = window_block(df, panel, d0_adj, s, e)              # request windows end exclusive
    fit = window_block(df, panel, None, s, spec["fit_end"])
    event = window_block(df, panel, None, spec["fit_end"], spec["event_end"])
    partition_total = float(df["usd_daily"].sum())
    d0_check = {"split_rows_usd_daily": partition_total,
                "split_share_of_D0_adjusted": partition_total / d0_adj if d0_adj else None}
    return {"episode": ep, "label": spec["label"], "extract": spec["extract"],
            "coverage_key": spec["coverage_key"], "tokens": tokens, "panel_tokens": panel_list,
            "d0": {"coverage_json_usd_mean_eth": d0_mean, "adjusted_usd_daily_eth": d0_adj,
                   "per_token_daily_over_mean": r, "per_token_mean_eth_usd": by_tok_mean,
                   "d0_source": f"results/coverage.json:{spec['coverage_key']}"},
            "mean_eth_usd": mean_px, "check": d0_check,
            "full": full, "fit": fit, "event": event,
            "by_token_full": by_token(df)}


def compute(coverage_path: Path) -> dict:
    coverage = json.loads(Path(coverage_path).read_text())
    eps = {ep: episode_coverage(ep, coverage) for ep in EPISODES}
    headline = {ep: {"D1_over_D0": v["full"]["ratios"]["D1_over_D0"],
                     "N_over_D1": v["full"]["ratios"]["N_over_D1"],
                     "I_over_D1_plus_I": v["full"]["ratios"]["I_over_D1_plus_I"],
                     "P_over_D1": v["full"]["ratios"]["P_over_D1"]} for ep, v in eps.items()}
    return {"generated": dt.date.today().isoformat(),
            "source": "snapshot (retail-split and flow rows), results/coverage.json (D0)",
            "conventions": {"topk": TOPK, "min_row_usd": MIN_ROW_USD, "ranking_window": "fit",
                            "usd": "daily ETH/USD for ETH-denominated tokens (model convention)",
                            "d0_bridge": "per-token daily/mean ETH factor measured on split rows"},
            "headline": headline, "episodes": eps}
