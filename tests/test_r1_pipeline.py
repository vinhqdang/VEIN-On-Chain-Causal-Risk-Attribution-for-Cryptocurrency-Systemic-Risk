"""Revision R1 pipeline tests: retail split (T9), ex-ante graph and top-k (T11), sweep-label
variant (T13), and the retail-split SQL text.

The real-rows conservation check (T9) runs on the stored snapshot and is skipped when the
snapshot is absent; every other test uses fixtures and needs no BigQuery or network access."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from vein import bq_flows, bq_sql, config, entity_resolution as er, pipeline as pl
from vein import snapshot as snap

FIT_END = pd.Timestamp("2025-10-10 00:00")
WIN = (dt.date(2025, 9, 15), dt.date(2025, 10, 25))


# ---------------------------------------------------------------------------
# T9: retail conservation (real rows and fixture)
# ---------------------------------------------------------------------------
def _raw(rows):
    cols = bq_flows.RAW_FLOW_COLS
    return pd.DataFrame(rows, columns=cols)


def test_conservation_fixture_exact_and_detects_a_lost_row():
    day = "2025-10-09T01:00:00+00:00"
    agg = _raw([
        (day, "USDC", "Binance", "retail", "seed", "retail", 100.0, 2),
        (day, "USDC", "retail", "Binance", "retail", "seed", 40.0, 1),
        (day, "USDT", "retail", "Aave", "retail", "seed", 7.0, 3),
        (day, "USDC", "Binance", "Aave", "seed", "seed", 5.0, 1),
    ])
    split = _raw([
        (day, "USDC", "Binance", "retail_small", "seed", "retail", 60.0, 1),
        (day, "USDC", "Binance", "retail_large", "seed", "retail", 40.0, 1),
        (day, "USDC", "retail_new", "Binance", "retail", "seed", 30.0, 1),
        (day, "USDC", "retail_mintburn", "Binance", "retail", "seed", 10.0, 0),
        (day, "USDT", "retail_small", "Aave", "retail", "seed", 7.0, 3),
        (day, "USDC", "Binance", "Aave", "seed", "seed", 5.0, 1),
    ])
    m = bq_flows.retail_conservation(agg, split)
    assert (m["diff"].abs() < 1e-9).all()
    assert (m["n_tx_agg"] == m["n_tx_split"]).all()
    # dropping one class loses its volume and shows up as a non-zero difference
    lost = split.iloc[1:]
    m2 = bq_flows.retail_conservation(agg, lost)
    assert (m2["diff"].abs() > 1).any()


@pytest.mark.skipif(not (snap.DEFAULT_DIR / snap.MANIFEST).exists(),
                    reason="snapshot not built")
@pytest.mark.parametrize("ep", ["oct25", "ftx", "svb"])
def test_conservation_real_rows(ep):
    key, bucket, tokens, start, end, fit_end = snap.RETAIL_REQUESTS[ep]
    agg_file = {"oct25_hourly": "flows_raw_oct25.csv.gz", "ftx_ext": "flows_raw_ftx_ext.csv.gz",
                "svb_ext": "flows_raw_svb_ext.csv.gz"}[key]
    agg = snap._flows(agg_file)
    agg = agg[agg.req == snap.request_key(bucket, tokens, start, end)]
    split = snap._flows(snap.RETAIL_FILES[ep])
    split = split[split.req == snap.retail_request_key(bucket, tokens, start, end, fit_end)]
    assert len(agg) and len(split)
    m = bq_flows.retail_conservation(agg, split)
    # every (day, token, from, to) of the aggregate is in the split and conversely
    assert m[["volume_agg", "volume_split"]].isna().sum().sum() == 0
    assert m["rel_diff"].max() < 1e-9
    assert (m["n_tx_agg"] == m["n_tx_split"]).all()


def test_retail_split_sql_text():
    tables = ["`p.d.x_a`"]
    sql = bq_sql.retail_split_flow_sql(tables, "p.d.labels_e2025", "fp123", ["h1"],
                                       dt.date(2025, 9, 15), dt.date(2025, 10, 25),
                                       ["USDC", "USDT"], "hour", dt.date(2025, 10, 10),
                                       {"USDC": 1.0, "USDT": 1.0})
    assert sql.startswith("-- vein:flows_retail_split extract=h1 labels=fp123 fit_end=2025-10-10")
    assert "xw.bucket < TIMESTAMP('2025-10-10 00:00:00+00')" in sql
    assert "'retail_mintburn'" in sql and "'retail_small'" in sql and "'retail_large'" in sql
    assert "< 10000" in sql
    assert "'retail_new'" in sql and "COALESCE(lf.src, 'retail')" in sql
    assert "WHERE (lf.entity IS NOT NULL OR lt.entity IS NOT NULL)" in sql
    assert "thr=10000 contracts=0" in sql
    with pytest.raises(NotImplementedError):
        bq_sql.retail_split_flow_sql(tables, "p.d.l", "fp", ["h"], dt.date(2025, 9, 15),
                                     dt.date(2025, 10, 25), ["USDC"], "hour", dt.date(2025, 10, 10),
                                     {"USDC": 1.0}, contracts=True)


# ---------------------------------------------------------------------------
# T13: sweep-label variant
# ---------------------------------------------------------------------------
def test_drop_sweep_labels_remaps_and_conserves():
    d = "2025-10-09T02:00:00+00:00"
    raw = _raw([
        (d, "USDC", "Binance", "Aave", "sweep", "seed", 100.0, 2),     # sweep -> Aave
        (d, "USDC", "Bybit", "Aave", "sweep", "seed", 50.0, 1),        # sweep -> Aave
        (d, "USDC", "Bybit", "retail", "sweep", "retail", 25.0, 1),    # sweep -> unlabelled
        (d, "USDC", "retail", "Binance", "retail", "seed", 10.0, 1),   # untouched
        (d, "USDT", "Aave", "Lido", "seed", "seed", 5.0, 1),           # untouched
        (d, "USDT", "Binance", "Bybit", "seed", "sweep", 8.0, 1),      # sweep -> retail
    ])
    out = bq_flows.drop_sweep_labels(raw)
    assert "sweep" not in set(out.from_src) | set(out.to_src)
    # the sweep-to-unlabelled row lost both sides to retail: dropped; the rest remain
    assert not ((out.from_src == "retail") & (out.to_src == "retail")).any()
    total_after = out["volume"].sum()
    dropped = 25.0                                   # the only retail<->retail row after remap
    assert total_after == pytest.approx(raw["volume"].sum() - dropped)
    # the sweep sides are now unlabelled: the Binance and Bybit mass into Aave is retail -> Aave
    to_aave = out[(out.to_entity == "Aave") & (out.from_entity == "retail")]
    assert to_aave["volume"].sum() == pytest.approx(150.0)
    assert out["n_tx"].sum() == raw["n_tx"].sum() - 1


def test_drop_sweep_labels_empty_and_no_sweep_identity():
    empty = bq_flows.drop_sweep_labels([])
    assert empty.empty and list(empty.columns) == bq_flows.RAW_FLOW_COLS
    d = "2025-10-09T02:00:00+00:00"
    raw = _raw([(d, "USDC", "Binance", "Aave", "seed", "seed", 3.0, 1)])
    out = bq_flows.drop_sweep_labels(raw)
    pd.testing.assert_frame_equal(out.reset_index(drop=True), raw.reset_index(drop=True))


# ---------------------------------------------------------------------------
# top-k ranking and ex-ante graph (T11)
# ---------------------------------------------------------------------------
ENTS = ["Binance", "Bybit", "Aave", "Ethena", "Lido", "MakerSky", "Coinbase", "Bitfinex", "retail"]


def _flows(seed=0, event_scale=1.0, event_extra=False):
    """Hourly flows over the window; the event rows (day >= FIT_END) differ between calls."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(pd.Timestamp(WIN[0]), pd.Timestamp(WIN[1]), freq="h", inclusive="left")
    rows = []
    for d in days:
        for _ in range(6):
            f, t = rng.choice(ENTS, 2, replace=False)
            v = float(rng.uniform(1e5, 5e6))
            if d >= FIT_END:
                v *= event_scale
            rows.append((d, f, t, v, 1, "seed" if f in config.ENTITIES else "retail",
                         "seed" if t in config.ENTITIES else "retail"))
    if event_extra:
        for d in days[days >= FIT_END][:24]:
            rows.append((d, "Coinbase", "Bitfinex", 9e9, 3, "label", "label"))
    df = pd.DataFrame(rows, columns=["day", "from_entity", "to_entity", "usd_volume", "n_tx",
                                     "from_src", "to_src"])
    return df


def _fake_prices(start, end, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="h", inclusive="left")
    cols = {}
    for k, a in enumerate(config.MARKET_ASSETS):
        steps = rng.normal(0, 0.01, len(idx))
        if a in ("USDC", "USDe", "DAI"):
            cols[a] = 1.0 + 0.001 * rng.normal(size=len(idx))
        else:
            cols[a] = 100.0 * np.exp(np.cumsum(steps))
    return pd.DataFrame(cols, index=idx)


@pytest.fixture
def fake_inputs(monkeypatch):
    def install(flows):
        monkeypatch.setattr(pl.er, "load_resolved_flows",
                            lambda *a, **k: flows.copy())
        monkeypatch.setattr(pl, "hourly_price_panel",
                            lambda s, e: _fake_prices(s, e))
        monkeypatch.setattr(pl.bq_flows, "lido_series_bq",
                            lambda s, e: pl.bq_flows.lido_frame([], s, e))
    return install


def test_topk_fit_ranking_ignores_event_flows():
    base = _flows(event_scale=1.0)
    alt = _flows(event_scale=7.0, event_extra=True)
    fit_base = base[base.day < FIT_END]
    fit_alt = alt[alt.day < FIT_END]
    pd.testing.assert_frame_equal(fit_base.reset_index(drop=True), fit_alt.reset_index(drop=True))
    m_fit_b = er.top_k_entities(base, k=3, rank_flows=fit_base)
    m_fit_a = er.top_k_entities(alt, k=3, rank_flows=fit_alt)
    fit_rows_b = m_fit_b[m_fit_b.day < FIT_END].reset_index(drop=True)
    fit_rows_a = m_fit_a[m_fit_a.day < FIT_END].reset_index(drop=True)
    pd.testing.assert_frame_equal(fit_rows_b, fit_rows_a)
    # ranking on the full window does change the named set when event flows change
    full_b = er.top_k_entities(base, k=3)
    full_a = er.top_k_entities(alt, k=3)
    assert set(full_b.from_entity) | set(full_b.to_entity) != set(full_a.from_entity) | set(full_a.to_entity)


def test_context_fit_graph_and_fit_stress_invariant_to_event_flows(fake_inputs):
    fake_inputs(_flows(event_scale=1.0))
    a = pl.build_hourly_context(k=3, graph_window="fit", topk_window="fit", own_lag=True)
    fake_inputs(_flows(event_scale=7.0, event_extra=True))
    b = pl.build_hourly_context(k=3, graph_window="fit", topk_window="fit", own_lag=True)
    assert a.entities == b.entities
    assert a.graph["edges"] == b.graph["edges"]
    fit = a.stress.index < FIT_END
    np.testing.assert_allclose(a.stress[fit].to_numpy(), b.stress[fit].to_numpy(), rtol=0, atol=1e-12)
    assert a.options["own_lag"] is True and a.options["graph_window"] == "fit"
    # the full-window graph is the look-ahead benchmark: it does see the event flows
    fake_inputs(_flows(event_scale=1.0))
    fa = pl.build_hourly_context(k=3, graph_window="full", topk_window="full")
    fake_inputs(_flows(event_scale=7.0, event_extra=True))
    fb = pl.build_hourly_context(k=3, graph_window="full", topk_window="full")
    assert fa.graph["edges"] != fb.graph["edges"]


def test_context_defaults_are_the_submitted_options(fake_inputs):
    fake_inputs(_flows())
    c = pl.build_hourly_context(k=3)
    assert c.options["graph_window"] == "full" and c.options["topk_window"] == "full"
    assert c.options["retail_mode"] == "aggregate" and c.options["stress_spec"] == "main"
    assert c.options["own_lag"] is False and c.options["min_usd"] == 1e5


def test_context_variants_run(fake_inputs):
    fake_inputs(_flows())
    grid = len(pd.date_range(pl.WIN_START, pl.WIN_END, freq="h", inclusive="left"))
    for kw in [dict(stress_spec="flow_only"), dict(stress_spec="z168"),
               dict(retail_mode="exclude"), dict(label_variant="no_tier0")]:
        c = pl.build_hourly_context(k=3, graph_window="fit", topk_window="fit", **kw)
        assert c.stress.shape[0] == grid          # the full hourly grid in every variant
        assert np.isfinite(c.stress.to_numpy()).all()


def test_option_validation():
    with pytest.raises(ValueError):
        pl.build_hourly_context(graph_window="later")
    with pytest.raises(ValueError):
        pl.build_hourly_context(retail_mode="all")


def test_merge_small_retail_classes_keeps_named_and_totals():
    d = _flows()
    d.loc[d.index[:5], "from_entity"] = "retail_small"
    d.loc[d.index[:5], "from_src"] = "retail"
    out = pl.merge_small_retail_classes(d, FIT_END, min_gross=1e12)
    assert "retail_small" not in set(out.from_entity) | set(out.to_entity)
    assert "retail_other" in set(out.from_entity) | set(out.to_entity)
    # renaming moves volume between nodes; no row is lost (no self-loop in this fixture)
    assert out.usd_volume.sum() == pytest.approx(d.usd_volume.sum(), rel=1e-12)
    untouched = _flows()
    same = pl.merge_small_retail_classes(untouched, FIT_END)
    assert same is untouched        # nothing to merge: returned as is


def test_top_k_split_mode_names_and_exclude_mode():
    f = _flows().replace({"retail": "retail_new"})
    f.loc[f.index[:10], "from_entity"] = "retail_large"
    s = er.top_k_entities(f, k=2, retail_mode="split")
    names = set(s.from_entity) | set(s.to_entity)
    assert "retail_large" in names and "retail" not in names and "retail_new" in names
    assert "retail_named" in names
    e = er.top_k_entities(f, k=2, retail_mode="exclude")
    assert not any(er.is_retail_name(n) for n in set(e.from_entity) | set(e.to_entity))
    assert set(er.entity_types(s).values()) >= {"CEX", "RETAIL"}


def test_retail_rows_refuses_unregistered_requests():
    with pytest.raises(snap.SnapshotError):
        snap.retail_rows(dt.date(2025, 9, 15), dt.date(2025, 10, 25), snap.HOURLY_TOKENS, "hour",
                         dt.date(2025, 10, 11))          # fit_end is not the event start
    with pytest.raises(snap.SnapshotError):
        snap.retail_rows(dt.date(2025, 9, 15), dt.date(2025, 10, 24), snap.HOURLY_TOKENS, "hour",
                         dt.date(2025, 10, 10))          # window not stored


def test_retail_exclude_keeps_aggregate_measurement_and_drops_retail_node(fake_inputs):
    """Primary exclusion (plan 3.6): the named entities' stress panels equal the aggregate
    variant's; the retail node has no stress column, no edge and no flow row. The secondary
    exclude_remeasured construction drops the rows before the measurement instead."""
    fake_inputs(_flows())
    agg = pl.build_hourly_context(k=3, graph_window="fit", topk_window="fit", retail_mode="aggregate")
    exc = pl.build_hourly_context(k=3, graph_window="fit", topk_window="fit", retail_mode="exclude")
    rem = pl.build_hourly_context(k=3, graph_window="fit", topk_window="fit",
                                  retail_mode="exclude_remeasured")
    named = [c for c in agg.stress.columns if not er.is_retail_name(c)]
    assert "retail" in agg.stress.columns and "retail" not in exc.stress.columns
    assert set(exc.stress.columns) == set(named)
    pd.testing.assert_frame_equal(agg.stress[named], exc.stress[named], check_exact=True)
    retail_edges = [e for e in exc.graph["edges"] if er.is_retail_name(e["from"]) or er.is_retail_name(e["to"])]
    assert retail_edges == []
    assert not (exc.flows.from_entity.map(er.is_retail_name) | exc.flows.to_entity.map(er.is_retail_name)).any()
    assert len(exc.graph["edges"]) < len(agg.graph["edges"]) or not any(
        er.is_retail_name(e["from"]) or er.is_retail_name(e["to"]) for e in agg.graph["edges"])
    assert exc.options["retail_mode"] == "exclude"
    # the secondary construction re-measures: its stress panel is not the aggregate one
    assert "retail" not in rem.stress.columns
    common = [c for c in named if c in rem.stress.columns]
    assert not np.allclose(agg.stress[common].to_numpy(), rem.stress[common].to_numpy())
