"""Offline tests for vein/snapshot.py: with VEIN_SNAPSHOT=1 the flow rows, the stETH series, the
ETH price and the market panels must give frames identical to the BigQuery / price-API path.

The BigQuery path is faked by a function that applies flow_sql's rule to the same raw rows
(window on the bucket, truncation to the bucket, group by, sum), so the fixture is the source of
truth for both sides; the snapshot files are written from that same fake query, as the real
run_snapshot.py writes them from the real query."""
import datetime as dt
import gzip
import json
import os

import numpy as np
import pandas as pd
import pytest

from vein import bq_flows, bq_sql, config, market_data as md, pipeline as pl, snapshot as snap
import run_snapshot

EXT_START, EXT_END = dt.date(2022, 10, 1), dt.date(2022, 11, 16)   # ftx_ext
TOKENS = ["USDC", "USDT", "WETH"]
ENTITIES = ["Binance", "Bybit", "retail", "Aave", "Lido"]
SRC = {"Binance": "seed", "Bybit": "label", "retail": "retail", "Aave": "seed", "Lido": "seed"}


def _raw_rows(seed=3, n=4000):
    """Raw hourly flow rows (what the extract plus labels resolve to before flow_sql groups)."""
    rng = np.random.default_rng(seed)
    hours = pd.date_range(EXT_START, EXT_END, freq="h", inclusive="left")
    fe = rng.choice(ENTITIES, n)
    te = rng.choice(ENTITIES, n)
    return pd.DataFrame({
        "hour_ts": hours[rng.integers(0, len(hours), n)],
        "token": rng.choice(TOKENS, n),
        "from_entity": fe, "to_entity": te,
        "from_src": [SRC[x] for x in fe], "to_src": [SRC[x] for x in te],
        "volume": rng.uniform(1e2, 5e6, n) * rng.choice([1.0, 1e-3], n),
        "n_tx": rng.integers(1, 6, n)})


def _flow_sql_like(raw, bucket, start, end, tokens):
    """flow_sql's rule on raw rows: window on the bucket, truncate, group, sum; ISO day strings
    exactly as bq._jsonable_value writes them."""
    df = raw[raw["token"].isin(list(tokens))]
    ts = pd.to_datetime(df["hour_ts"])
    m = (ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end))
    df = df.loc[m].assign(day=ts[m].dt.floor("D" if bucket == "day" else "h"))
    g = df.groupby(["day", "token", "from_entity", "to_entity", "from_src", "to_src"],
                   as_index=False).agg(volume=("volume", "sum"), n_tx=("n_tx", "sum"))
    g["day"] = g["day"].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    return g.to_dict("records")


def _eth_series():
    days = pd.date_range("2022-09-29", "2022-11-20", freq="D")
    return _sec(pd.Series(1200 + np.cos(np.arange(len(days)) / 3.0) * 40, index=days,
                          name="ethereum"))


def _sec(s):
    """Second-resolution index, as the price loaders build it (Timestamp(unit="s"))."""
    s = s.copy()
    s.index = pd.DatetimeIndex(s.index).as_unit("s")
    return s


def _request_slice(series, start, end, step):
    """What the price API returns for a request: the points of [start, end] plus the point just
    before `start` (DefiLlama stamps the first point a few seconds early, 23:59:55, which floors
    or normalises to the step before the window). The extra point depends on the request."""
    lo = pd.Timestamp(start) - step
    s = series[(series.index >= lo) & (series.index <= pd.Timestamp(end))]
    return _sec(s)


def _cg_slice(series, start, end):
    s = _request_slice(series, start, end, pd.Timedelta(days=1))
    s.name = "ethereum"
    return s


def _hourly_quotes(seed=5):
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2022-09-30", "2022-11-17", freq="h")
    out = {}
    for ticker, cg in config.MARKET_ASSETS.items():
        if ticker == "ENA":          # no quotes in 2022: the column must be dropped on both sides
            out[cg] = pd.Series(dtype=float, name=cg)
            continue
        keep = rng.random(len(hours)) > 0.02        # a few missing hours, as in DefiLlama
        s = pd.Series(100 + rng.normal(0, 1, len(hours)).cumsum(), index=hours)[keep]
        out[cg] = _sec(s.rename(cg))
    return out


def _daily_quotes(hourly):
    out = {}
    for cg, s in hourly.items():
        if len(s):   # DefiLlama's daily points carry no frequency: rebuild the index without one
            d = s.resample("D").last().dropna()
            out[cg] = _sec(pd.Series(d.to_numpy(), index=pd.DatetimeIndex(list(d.index)), name=cg))
        else:
            out[cg] = s
    return out


@pytest.fixture
def fixture_world(tmp_path, monkeypatch):
    raw = _raw_rows()
    eth = _eth_series()
    hourly = _hourly_quotes()
    daily = _daily_quotes(hourly)
    lido = pd.DataFrame({"hour": pd.date_range("2025-09-15", "2025-10-25", freq="h")[:400].strftime(
        "%Y-%m-%dT%H:%M:%S+00:00"), "steth_mint": 0.0, "steth_wq_in": 0.0,
        "steth_gross": 0.0, "n_tx": 1})
    rng = np.random.default_rng(9)
    lido["steth_gross"] = rng.uniform(0, 1e4, len(lido)).round(6)
    lido.loc[::7, "steth_mint"] = rng.uniform(0, 1e3, len(lido[::7]))
    lido["steth_wq_in"] = (lido.steth_gross * 0.1).round(6)

    snapdir = tmp_path / "snap"
    snapdir.mkdir()
    files = {}

    def write(name, df, **meta):
        p = snapdir / name
        df.to_csv(p, index=False, compression={"method": "gzip", "mtime": 0})
        files[name] = snap.file_entry(p, rows=len(df), **meta)

    def fake_hourly(coin_id, start, end):
        s = hourly.get(coin_id, pd.Series(dtype=float))
        if s.empty:
            return s
        return _request_slice(s, start, end, pd.Timedelta(hours=1))

    def fake_coingecko(coin_id, start, end):
        if coin_id == "ethereum":
            return _cg_slice(eth, start, end)
        s = daily.get(coin_id, pd.Series(dtype=float))
        if s.empty:
            return s
        return _request_slice(s, start, end, pd.Timedelta(days=1))

    # flows: one request per (bucket, tokens, window), rows as the query returns them
    reqs, parts = [], []
    for b in ["hour", "day"]:
        req = snap.request_key(b, TOKENS, EXT_START, EXT_END)
        reqs.append(req)
        parts.append(pd.DataFrame(_flow_sql_like(raw, b, EXT_START, EXT_END, TOKENS)).assign(req=req))
    flows = pd.concat(parts, ignore_index=True)[["req", "day", "token", "from_entity", "to_entity",
                                                  "from_src", "to_src", "volume", "n_tx"]]
    write(snap.FLOW_FILES["ftx_ext"], flows, kind="flows_raw", extract="ftx_ext", requests=reqs)
    write(snap.LIDO_FILE, lido, kind="lido_raw", extract="oct25_lido")
    # ETH and market prices: the series each request returns, stored unfiltered
    ereqs = [(EXT_START - dt.timedelta(days=1), EXT_END)]
    eth_df = pd.concat([pd.DataFrame({"req_start": str(s), "req_end": str(e),
                                      "ts": fake_coingecko("ethereum", s, e).index.strftime("%Y-%m-%d"),
                                      "price": fake_coingecko("ethereum", s, e).to_numpy()})
                        for s, e in ereqs], ignore_index=True)
    write(snap.ETH_FILE, eth_df, kind="eth_daily")
    for kind, fetch in (("hourly", fake_hourly), ("daily", fake_coingecko)):
        rows = []
        for ticker, cg in config.MARKET_ASSETS.items():
            s = fetch(cg, EXT_START, EXT_END)
            if s is None or s.empty:
                continue
            rows.append(pd.DataFrame({"asset": ticker, "coingecko_id": cg,
                                      "ts": s.index.strftime("%Y-%m-%dT%H:%M:%S"),
                                      "price": s.to_numpy()}))
        write(f"prices_{kind}_ftx.csv.gz", pd.concat(rows, ignore_index=True), kind=f"prices_{kind}")
    man = {"generated": "test", "label_fingerprints": {"e2025": "0123456789ab"}, "files": files,
           "total_bytes": sum(v["bytes"] for v in files.values())}
    (snapdir / snap.MANIFEST).write_text(json.dumps(man))

    monkeypatch.setenv("VEIN_SNAPSHOT_DIR", str(snapdir))
    snap.reset_caches()
    monkeypatch.setattr(snap, "EPISODES", {"ftx": (EXT_START, EXT_END)})

    def fake_flow_rows_bq(start, end, tokens, bucket="hour", meta=None):
        return _flow_sql_like(raw, bucket, start, end, tokens)

    def fake_lido_rows(start, end, key="oct25_lido"):
        df = lido[(lido.hour >= pd.Timestamp(start).strftime("%Y-%m-%dT%H")) &
                  (lido.hour < pd.Timestamp(end).strftime("%Y-%m-%dT%H"))]
        return df.to_dict("records")

    monkeypatch.setattr(bq_flows, "flow_rows_bq", fake_flow_rows_bq)
    monkeypatch.setattr(md, "coingecko_prices", fake_coingecko)
    monkeypatch.setattr(md, "hourly_prices", fake_hourly)
    monkeypatch.setattr(bq_flows, "lido_rows_bq", lambda start, end, key="oct25_lido": fake_lido_rows(start, end, key))
    yield {"lido": lido, "snapdir": snapdir}
    snap.reset_caches()


def _with_env(monkeypatch, enabled: bool):
    monkeypatch.setenv("VEIN_SNAPSHOT", "1" if enabled else "0")
    snap.reset_caches()


@pytest.mark.parametrize("bucket,min_vol", [("hour", 1e3), ("day", 1e6)])
def test_flow_frame_identical_to_bigquery_path(fixture_world, monkeypatch, bucket, min_vol):
    args = (EXT_START, EXT_END, TOKENS, None, bucket, min_vol)
    _with_env(monkeypatch, False)
    from_bq = bq_flows.load_resolved_flows_bq(*args)
    _with_env(monkeypatch, True)
    from_snap = bq_flows.load_resolved_flows_bq(*args)
    assert len(from_bq) > 0
    pd.testing.assert_frame_equal(from_bq, from_snap, check_exact=True)


def test_hourly_flow_rows_and_eth_series_identical(fixture_world, monkeypatch):
    _with_env(monkeypatch, False)
    rows_bq = bq_flows.flow_rows_bq(EXT_START, EXT_END, TOKENS, "day")
    _with_env(monkeypatch, True)
    rows_snap = snap.flow_rows(EXT_START, EXT_END, TOKENS, "day")
    assert rows_bq == rows_snap
    eth = snap.eth_daily(dt.date(2022, 9, 30), dt.date(2022, 11, 16))
    pd.testing.assert_series_equal(eth, _cg_slice(_eth_series(), dt.date(2022, 9, 30),
                                                  dt.date(2022, 11, 16)), check_names=False,
                                   check_freq=False, check_exact=True)
    # the point before the request start (API timestamp jitter) is part of the series
    assert eth.index[0] == pd.Timestamp("2022-09-29")


def test_lido_series_identical(fixture_world, monkeypatch):
    s, e = dt.date(2025, 9, 15), dt.date(2025, 9, 16)
    _with_env(monkeypatch, False)
    a = bq_flows.lido_series_bq(s, e)
    _with_env(monkeypatch, True)
    b = bq_flows.lido_series_bq(s, e)
    assert len(a) == 24
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_hourly_and_daily_price_panels_identical(fixture_world, monkeypatch):
    s, e = EXT_START, EXT_END
    _with_env(monkeypatch, False)
    hb = pl.hourly_price_panel(s, e)
    db = pl._daily_prices_raw(config.MARKET_ASSETS, s, e)
    _with_env(monkeypatch, True)
    hs_ = pl.hourly_price_panel(s, e)
    ds_ = pl._daily_prices_raw(config.MARKET_ASSETS, s, e)
    assert "ENA" not in hb.columns and len(hb.columns) >= 5
    # a request returns the quote stamped just before its start; the reader must not cut it
    assert hb.index.min() < pd.Timestamp(s) and db.index.min() < pd.Timestamp(s)
    pd.testing.assert_frame_equal(hb, hs_, check_exact=True)
    pd.testing.assert_frame_equal(db, ds_, check_exact=True)


def test_out_of_snapshot_requests_raise(fixture_world, monkeypatch):
    _with_env(monkeypatch, True)
    # the Oct-2025 extract is not in this fixture: refused, not read from elsewhere
    with pytest.raises(snap.SnapshotError):
        snap.flow_rows(dt.date(2025, 10, 1), dt.date(2025, 10, 2), ["USDC"], "hour")
    with pytest.raises(snap.SnapshotError):
        snap.price_panel("hourly", config.MARKET_ASSETS, dt.date(2024, 1, 1), dt.date(2024, 1, 2))


def test_request_not_in_snapshot_is_refused(fixture_world, monkeypatch):
    _with_env(monkeypatch, True)
    # same extract, but another token set: BigQuery would sum in another order, so the rows of
    # the snapshot's query are not a substitute
    with pytest.raises(snap.SnapshotError, match="outside"):
        snap.flow_rows(EXT_START, EXT_END, ["USDC", "USDT"], "hour")
    with pytest.raises(snap.SnapshotError, match="outside"):
        snap.flow_rows(dt.date(2022, 10, 8), dt.date(2022, 11, 12), TOKENS, "hour")
    # prices and ETH are keyed by the exact request window as well
    with pytest.raises(snap.SnapshotError):
        snap.price_panel("hourly", config.MARKET_ASSETS, dt.date(2022, 10, 8), EXT_END)
    with pytest.raises(snap.SnapshotError):
        snap.eth_daily(dt.date(2022, 10, 8), EXT_END)


def test_snapshot_requests_match_the_analysis_defaults():
    """The stored requests must be the ones the pipeline and the harness issue."""
    assert snap.HOURLY_TOKENS == pl.TOKENS
    from run_multievent import TOKENS as multi_tokens
    from vein.onchain_graph import CORE_TOKENS
    assert snap.EVENT_TOKENS == multi_tokens and snap.CORE_TOKENS == CORE_TOKENS
    assert snap.EPISODES["oct25"] == (pl.WIN_START, pl.WIN_END)
    for key, bucket, tokens, s, e in snap.FLOW_REQUESTS:
        assert bq_sql.select_extract(s, e, tokens, bucket) == key


def test_tampered_file_is_rejected(fixture_world, monkeypatch):
    path = fixture_world["snapdir"] / snap.ETH_FILE
    with gzip.open(path, "at") as f:
        f.write("2030-01-01,1.0\n")
    _with_env(monkeypatch, True)
    with pytest.raises(snap.SnapshotError, match="sha256"):
        snap.eth_daily(dt.date(2022, 10, 1), dt.date(2022, 10, 2))


def test_label_fingerprint_check(fixture_world, monkeypatch):
    _with_env(monkeypatch, True)
    snap.check_fingerprint("e2025", "0123456789ab")
    with pytest.raises(snap.SnapshotError):
        snap.check_fingerprint("e2025", "ffffffffffff")
    with pytest.raises(snap.SnapshotError):
        snap.check_fingerprint("eftx_ext", "0123456789ab")


def test_snapshot_off_by_default(monkeypatch):
    monkeypatch.delenv("VEIN_SNAPSHOT", raising=False)
    assert not snap.enabled()
    monkeypatch.setenv("VEIN_SNAPSHOT", "1")
    assert snap.enabled()
    assert os.environ["VEIN_SNAPSHOT"] == "1"


# ---------------------------------------------------------------------------
# labelled-edge request of the entity-resolution validation (run_evaluation step 2b)
# ---------------------------------------------------------------------------
EDGE_TOKEN, EDGE_START, EDGE_END = "USDe", dt.date(2025, 10, 8), dt.date(2025, 10, 14)


def _edge_fixture_rows():
    """Rows as bq.run_sql returns them: NULL labels are None, volumes are floats with full
    precision (0.1 + 0.2 must survive the gzip round trip bit for bit)."""
    return [
        {"from_addr": "0x" + "a" * 40, "to_addr": "0x" + "b" * 40, "volume": 1234.56789012345678,
         "n_tx": 3, "from_cex": None, "to_cex": "Binance"},
        {"from_addr": "0x" + "c" * 40, "to_addr": "0x" + "d" * 40, "volume": 0.1 + 0.2,
         "n_tx": 1, "from_cex": "Bybit", "to_cex": None},
        {"from_addr": "0x" + "e" * 40, "to_addr": "0x" + "f" * 40, "volume": 9.87e9,
         "n_tx": 12, "from_cex": None, "to_cex": None},
    ]


@pytest.fixture
def edge_world(tmp_path, monkeypatch):
    rows = _edge_fixture_rows()
    snapdir = tmp_path / "snap"
    snapdir.mkdir()
    req = snap.edge_request_key(EDGE_TOKEN, EDGE_START, EDGE_END)
    df = pd.DataFrame(rows, columns=snap.EDGE_COLS)
    df.insert(0, "req", req)
    path = snapdir / snap.EDGE_FILE
    run_snapshot._gzip_csv(df[["req"] + snap.EDGE_COLS], path)
    man = {"generated": "test", "label_fingerprints": {}, "files": {
        snap.EDGE_FILE: snap.file_entry(path, rows=len(df), kind="labelled_edges", requests=[req],
                                        label_fingerprint="0123456789ab")}}
    (snapdir / snap.MANIFEST).write_text(json.dumps(man))
    monkeypatch.setenv("VEIN_SNAPSHOT_DIR", str(snapdir))
    snap.reset_caches()
    yield rows
    snap.reset_caches()


def test_edge_request_is_the_analysis_request():
    """The stored request is the one run_evaluation's validation issues (USDe, event window)."""
    assert snap.EDGE_REQUESTS == [("oct25_hourly", EDGE_TOKEN, config.EVENT_START, config.EVENT_END)]
    key, token, s, e = snap.EDGE_REQUESTS[0]
    assert bq_sql.select_extract(s, e, [token], "hour") == key


def test_edge_rows_identical_to_bigquery_path(edge_world, monkeypatch):
    rows = edge_world
    assert snap.edge_rows(EDGE_TOKEN, EDGE_START, EDGE_END) == rows   # exact, None and floats
    monkeypatch.setattr(bq_flows, "edges_request", lambda token, start, end, meta=None: rows)
    _with_env(monkeypatch, False)
    bq_frame = bq_flows.fetch_labeled_edges_bq(EDGE_TOKEN, EDGE_START, EDGE_END)
    _with_env(monkeypatch, True)
    snap_frame = bq_flows.fetch_labeled_edges_bq(EDGE_TOKEN, EDGE_START, EDGE_END)
    pd.testing.assert_frame_equal(bq_frame, snap_frame, check_exact=True)


def test_unknown_edge_requests_are_refused(edge_world, monkeypatch):
    _with_env(monkeypatch, True)
    with pytest.raises(snap.SnapshotError):      # other window
        snap.edge_rows(EDGE_TOKEN, dt.date(2025, 10, 8), dt.date(2025, 10, 15))
    with pytest.raises(snap.SnapshotError):      # other token
        snap.edge_rows("USDC", EDGE_START, EDGE_END)
    with pytest.raises(snap.SnapshotError):      # the fetch must fail, not return an empty frame
        bq_flows.fetch_labeled_edges_bq(EDGE_TOKEN, dt.date(2025, 10, 1), dt.date(2025, 10, 14))


def test_edge_file_tamper_is_rejected(edge_world, monkeypatch):
    path = snap.snapshot_dir() / snap.EDGE_FILE
    with gzip.open(path, "at") as f:
        f.write("x,y,1.0,1,,\n")
    _with_env(monkeypatch, True)
    with pytest.raises(snap.SnapshotError, match="sha256"):
        snap.edge_rows(EDGE_TOKEN, EDGE_START, EDGE_END)


def test_validation_runs_from_snapshot_and_fails_loudly(edge_world, monkeypatch):
    import run_evaluation as ev
    monkeypatch.setattr(config, "DATA_BACKEND", "bigquery")
    _with_env(monkeypatch, True)
    res = ev.entity_resolution_validation()
    assert res["ok"] and res["n_addresses"] == 6 and res["n_cex_labeled"] == 2
    # a failure with the snapshot on must stop the run, not leave the keys out
    monkeypatch.setattr(ev.resolver, "run_resolution_validation",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        ev.entity_resolution_validation()
    # without the snapshot the failure is recorded with its reason
    _with_env(monkeypatch, False)
    res = ev.entity_resolution_validation()
    assert res["ok"] is False and "boom" in res["skipped"]
