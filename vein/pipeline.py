"""Shared hourly data context for the evaluation scripts.

build_hourly_context() loads the resolved flows, the hourly prices, the stETH series and the
stress panel once, so run_best, run_revision*, run_intraday_a3 and run_uncertainty use the
same inputs. Everything is read from the BigQuery cache (no new billing) once the extracts
exist.
"""
from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

import pandas as pd

from . import bq_flows, config, entity_resolution as er, hourly_stress as hs
from . import market_data as md, onchain_graph as og, snapshot as snap

WIN_START = dt.date(2025, 9, 15)        # ~3.5 weeks of pre-event hours to fit f_i
WIN_END = dt.date(2025, 10, 25)
TOKENS = ["USDe", "sUSDe", "wBETH", "USDC", "USDT"]
EVENT_START = pd.Timestamp("2025-10-10 00:00")
EVENT_END = pd.Timestamp("2025-10-11 23:00")
# The episodes of the revision (Oct 2025 main; FTX Nov 2022 and USDC/SVB Mar 2023 as in
# run_multievent.py). win: data window; event: first and last event hour; lido: stETH series stored.
EPISODES = {
    "oct2025": {"win": (WIN_START, WIN_END), "tokens": TOKENS,
                "event": (EVENT_START, EVENT_END), "lido": True},
    "ftx": {"win": (dt.date(2022, 10, 1), dt.date(2022, 11, 16)), "tokens": ["USDC", "USDT", "WETH"],
            "event": (pd.Timestamp("2022-11-08 00:00"), pd.Timestamp("2022-11-11 23:00")), "lido": False},
    "svb": {"win": (dt.date(2023, 2, 1), dt.date(2023, 3, 16)), "tokens": ["USDC", "USDT", "WETH"],
            "event": (pd.Timestamp("2023-03-10 00:00"), pd.Timestamp("2023-03-13 23:00")), "lido": False},
}


GRAPH_WINDOWS = ("fit", "full")
TOPK_WINDOWS = ("fit", "full")
RETAIL_MODES = ("aggregate", "exclude", "exclude_remeasured", "split")
# top-k / row mapping used by each retail mode (vein/entity_resolution.top_k_entities)
_TOPK_MODE = {"aggregate": "aggregate", "exclude": "aggregate", "exclude_remeasured": "exclude",
              "split": "split"}
STRESS_SPECS = ("main", "flow_only", "z168")
LABEL_VARIANTS = ("main", "no_tier0")
RETAIL_MIN_FIT_GROSS = 1e7       # retail classes below this fit-window gross flow merge (plan 3.6)
drop_sweep_labels = bq_flows.drop_sweep_labels


def _check(name, value, allowed):
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")


def merge_small_retail_classes(flows: pd.DataFrame, fit_end, min_gross: float = RETAIL_MIN_FIT_GROSS,
                               other: str = "retail_other") -> pd.DataFrame:
    """Retail classes whose fit-window gross flow (USD, both sides, days before fit_end) is
    below min_gross are renamed retail_other; the rows they then share are re-aggregated.
    A class with no fit-window rows has gross 0 and is merged too."""
    fit = flows[flows["day"] < pd.Timestamp(fit_end)]
    gross = pd.concat([fit.groupby("from_entity").usd_volume.sum(),
                       fit.groupby("to_entity").usd_volume.sum()]).groupby(level=0).sum()
    names = set(flows["from_entity"]) | set(flows["to_entity"])
    small = [n for n in names if er.is_retail_name(n) and n not in ("retail", other)
             and float(gross.get(n, 0.0)) < min_gross]
    if not small:
        return flows
    f = flows.copy()
    f["from_entity"] = f["from_entity"].where(~f["from_entity"].isin(small), other)
    f["to_entity"] = f["to_entity"].where(~f["to_entity"].isin(small), other)
    f = f[f.from_entity != f.to_entity]
    return (f.groupby(["day", "from_entity", "to_entity"], as_index=False)
             .agg(usd_volume=("usd_volume", "sum"), n_tx=("n_tx", "sum"),
                  from_src=("from_src", "max"), to_src=("to_src", "max")))


def build_hourly_context(k: int = 12, win=None, tokens=None, *, graph_window: str = "full",
                         topk_window: str = "full", retail_mode: str = "aggregate",
                         stress_spec: str = "main", label_variant: str = "main",
                         min_usd: float = 1e5, own_lag: bool = False,
                         episode: str = "oct2025") -> SimpleNamespace:
    """Flows (top-k entities), hourly prices, Lido series, stress panel and observed graph.

    The defaults reproduce the submitted analysis (ranking and graph on the full extract window,
    no retail split, main stress, no own lag), so existing scripts are unchanged. The revision R1
    main specification is graph_window="fit", topk_window="fit", own_lag=True.

    episode: "oct2025" (default), "ftx" or "svb" (EPISODES: window, tokens, event hours). The Lido
        series exists for oct2025 only; the other episodes carry no stETH component, as in
        run_multievent.py.
    graph_window / topk_window: "fit" uses the flows before the event start only (ex-ante graph
        and top-k); "full" uses the whole window (look-ahead, kept as a benchmark row).
    retail_mode: "aggregate" (unlabelled counterparties form 'retail'), "split" (unlabelled
        counterparties in retail classes, see bq_flows.load_retail_split_flows_bq; named entities
        outside the top k become retail_named), and the two exclusion variants:
        "exclude" (primary, plan 3.6): the context is built exactly as "aggregate" (same flows,
            top k, stress panel of every named entity, graph); then the retail node is dropped from
            the SCM: its stress column, every edge with retail as parent or child, and every flow
            row with retail on either side. Other entities' stress panels are unchanged.
        "exclude_remeasured" (secondary, the earlier construction): every row touching a retail node
            is dropped before the top k, the stress and the graph, so each named entity's flow
            stress is rebuilt from named-to-named flows only (the measurement changes).
    stress_spec: "main"; "flow_only" (flow component only, no DeFi prices and no Lido series);
        "z168" (z-score window 168 hours).
    label_variant: "main", or "no_tier0" (Tier-0 sweep labels removed from the raw rows).
    own_lag: recorded in the context; the caller passes it to StructuralCausalModel.
    """
    _check("graph_window", graph_window, GRAPH_WINDOWS)
    _check("topk_window", topk_window, TOPK_WINDOWS)
    _check("retail_mode", retail_mode, RETAIL_MODES)
    _check("stress_spec", stress_spec, STRESS_SPECS)
    _check("label_variant", label_variant, LABEL_VARIANTS)
    _check("episode", episode, tuple(EPISODES))
    ep = EPISODES[episode]
    ev0, ev1 = ep["event"]
    start, end = win if win is not None else ep["win"]
    tokens = list(tokens) if tokens is not None else list(ep["tokens"])
    if retail_mode == "split":
        flows = bq_flows.load_retail_split_flows_bq(start, end, tokens, fit_end=ev0,
                                                    bucket="hour", min_addr_volume=1e3,
                                                    label_variant=label_variant)
    else:
        flows = er.load_resolved_flows(start, end, tokens, bucket="hour", min_addr_volume=1e3,
                                       label_variant=label_variant)
    flows["day"] = pd.to_datetime(flows["day"])
    if retail_mode == "split":
        flows = merge_small_retail_classes(flows, ev0)
    fit_flows = flows[flows["day"] < ev0]
    rank = fit_flows if topk_window == "fit" else None
    flows = er.top_k_entities(flows, k=k, rank_flows=rank, retail_mode=_TOPK_MODE[retail_mode])
    flows["day"] = pd.to_datetime(flows["day"])
    etypes = er.entity_types(flows)
    entities = sorted(set(flows.from_entity) | set(flows.to_entity) | set(config.ENTITIES))
    prices = hourly_price_panel(start, end)
    lido = bq_flows.lido_series_bq(start, end) if ep["lido"] else None
    # flow_only: the flow component for every entity (no DeFi price, no Lido series)
    components = {"_default": ["flow"]} if stress_spec == "flow_only" else None
    roll = 168 if stress_spec == "z168" else hs.ROLL
    panel_prices = None if stress_spec == "flow_only" else prices
    panel_lido = None if stress_spec == "flow_only" else lido
    # excluding retail rows (exclude_remeasured) can leave hours without any flow: the panel keeps
    # the full hourly grid
    grid = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="h", inclusive="left") \
        if retail_mode == "exclude_remeasured" else None
    # the component screen (fit-window std) looks at the pre-event rows only
    stress, meta = hs.build_hourly_stress(flows, entities, panel_prices, lido=panel_lido,
                                          fit_end=ev0, roll=roll, freq="h",
                                          window=(start, end), components=components, index=grid)
    stress = stress.sort_index()
    if retail_mode == "exclude":
        # plan 3.6: the aggregate measurement is kept for every named entity; the retail node is
        # then removed from the SCM as a node (stress column), as a parent and as a child (edges and
        # their flow regressors). Nothing else changes.
        stress = stress.drop(columns=[c for c in stress.columns if er.is_retail_name(c)])
        flows = flows[~(flows["from_entity"].map(er.is_retail_name) | flows["to_entity"].map(er.is_retail_name))]
    # the mapped flows before the event start: the same entity names as the stress panel, no event rows
    graph_flows = flows[flows["day"] < ev0] if graph_window == "fit" else flows
    graph = og.build_graph(graph_flows, min_usd=min_usd)
    options = dict(k=k, win=[str(start), str(end)], tokens=tokens, graph_window=graph_window,
                   topk_window=topk_window, retail_mode=retail_mode, stress_spec=stress_spec,
                   label_variant=label_variant, min_usd=min_usd, own_lag=own_lag,
                   episode=episode, fit_end=str(pd.Timestamp(ev0).date()))
    # nodes whose stress has zero fit-window std (no fit-window input): reported, not dropped
    zero = hs.zero_stress_entities(stress, stress.index[stress.index < ev0])
    return SimpleNamespace(flows=flows, etypes=etypes, entities=entities, prices=prices,
                           prices_ffill=prices.ffill(),
                           lido=lido, stress=stress, stress_meta=meta, graph=graph,
                           win=(start, end), tokens=tokens, k=k, own_lag=own_lag,
                           options=options, zero_stress=zero, episode=episode,
                           event_start=ev0, event_end=ev1)


def market_factor(ctx):
    """Market factor (vein/factors.py) of a context: fit window [win start, event start)."""
    from . import factors as fa
    return fa.build_market_factor(ctx.prices, ctx.win[0], ctx.event_start,
                                  path_end=ctx.stress.index.max())


def hourly_price_panel(start, end) -> pd.DataFrame:
    """Hourly prices of config.MARKET_ASSETS on [start, end], observed quotes only."""
    if snap.enabled():
        return snap.price_panel("hourly", config.MARKET_ASSETS, start, end)
    return md.build_hourly_price_panel(config.MARKET_ASSETS, start, end, ffill=False)


def _daily_prices_raw(assets: dict, start, end) -> pd.DataFrame:
    """Daily price panel with observed quotes only (no forward fill)."""
    if snap.enabled():
        return snap.price_panel("daily", assets, start, end)
    cols = {}
    for ticker, cg in assets.items():
        s = md.coingecko_prices(cg, start, end)
        if s is not None and not s.empty:
            cols[ticker] = s
    return pd.DataFrame(cols).sort_index()


def load_window_inputs(start, end, tokens, bucket: str = "hour", min_addr_volume: float = 1e3,
                       k: int = 12, topk_window: str = "full", fit_end=None):
    """Top-k resolved flows and raw (not forward-filled) prices for one event window.

    bucket "hour" gives the primary resolution; "day" the daily robustness variant (the
    caller passes the daily min_addr_volume, 1e6). topk_window="fit" ranks the entities on the
    rows before fit_end only (ex-ante top-k); "full" ranks on the whole window (submitted)."""
    _check("topk_window", topk_window, TOPK_WINDOWS)
    flows = er.load_resolved_flows(start, end, list(tokens), bucket=bucket,
                                   min_addr_volume=min_addr_volume)
    if flows.empty:
        return flows, pd.DataFrame()
    flows["day"] = pd.to_datetime(flows["day"])
    rank = None
    if topk_window == "fit":
        if fit_end is None:
            raise ValueError("topk_window='fit' needs fit_end")
        rank = flows[flows["day"] < pd.Timestamp(fit_end)]
    flows = er.top_k_entities(flows, k=k, rank_flows=rank)
    flows["day"] = pd.to_datetime(flows["day"])
    if bucket == "hour":
        prices = hourly_price_panel(start, end)
    else:
        prices = _daily_prices_raw(config.MARKET_ASSETS, start, end)
    return flows, prices
