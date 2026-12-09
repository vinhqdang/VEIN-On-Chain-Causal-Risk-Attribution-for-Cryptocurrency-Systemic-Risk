"""Offline snapshot of the BigQuery-derived and market inputs (revision R1, P0.6).

results/data_snapshot/ holds the raw inputs of every hourly and daily context the analysis
uses, so the reruns need neither BigQuery nor the price APIs:

  flows_raw_<extract>.csv.gz   raw flow_sql rows (before USD conversion, the minimum-volume
                               threshold and top-k), one file per extract; each row carries the
                               request it answers (column req = bucket|tokens|start|end)
  retail_split_<ep>.csv.gz     raw rows of the retail-split query (bq_sql.retail_split_flow_sql)
                               for oct25, ftx and svb; each request carries its fit_end (the event
                               start), the classes of unlabelled counterparties use fit-window data
  lido_oct25.csv.gz            raw hourly stETH rows (lido_series_sql)
  eth_daily.csv.gz             daily ETH/USD exactly as coingecko_prices returned it for each
                               request window (columns req_start, req_end, ts, price)
  prices_hourly_<ep>.csv.gz    hourly prices of config.MARKET_ASSETS, per episode, exactly as the
  prices_daily_<ep>.csv.gz     price API returned them for the episode window (no margin)
  manifest.json                sha256, row counts, source SQL hashes and label fingerprint

The reader applies the same postprocessing as the BigQuery path (bq_flows.postprocess_flow_rows,
bq_flows.lido_frame and the panel builders), so with VEIN_SNAPSHOT=1 the frames are identical
to the ones read from BigQuery and the price APIs. Requests outside the snapshot raise
SnapshotError instead of falling back silently.

Flow rows are keyed by request too. BigQuery sums float volumes in an order that depends on
the query, so the rows of a query for tokens {USDC, USDT} differ from the rows of the same
tokens cut out of a query for {USDC, USDT, WETH} in the last bits (about 3e-7 relative to 1e-16
in a third of the groups). The snapshot therefore stores the rows of each query the analysis
issues (FLOW_REQUESTS, same SQL text as the analysis, hence the same bq cache entry) and returns
them untouched; a request that is not in the list raises SnapshotError.

Price series are keyed by the exact request window, not filtered to it: DefiLlama stamps its
points a few seconds off the hour (23:59:55 and 01:00:04 are both common), so the first point
of a request that starts at 00:00 can floor to the hour before the window, and the points a
request returns depend on where its 480-point chunks start. A series fetched with a margin and
cut to the window therefore differs from one fetched for the window itself (one row at the
edges). The snapshot stores the series of the request the analysis makes and returns it as is.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import bq_sql

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "results" / "data_snapshot"
MANIFEST = "manifest.json"
FLOW_FILES = {"oct25_hourly": "flows_raw_oct25.csv.gz", "ftx_ext": "flows_raw_ftx_ext.csv.gz",
              "svb_ext": "flows_raw_svb_ext.csv.gz", "core_daily": "flows_raw_core_daily.csv.gz"}
LIDO_FILE = "lido_oct25.csv.gz"
ETH_FILE = "eth_daily.csv.gz"
# Flow requests the analysis issues: (extract, bucket, tokens, start, end), tokens in the order
# the caller passes them (the order is part of the SQL text and hence of the cache key).
HOURLY_TOKENS = ["USDe", "sUSDe", "wBETH", "USDC", "USDT"]      # pipeline.TOKENS
EVENT_TOKENS = ["USDC", "USDT", "WETH"]                          # run_multievent.TOKENS
CORE_TOKENS = ["USDe", "sUSDe", "wBETH"]                         # onchain_graph.CORE_TOKENS
FLOW_REQUESTS = [
    ("oct25_hourly", "hour", HOURLY_TOKENS, dt.date(2025, 9, 15), dt.date(2025, 10, 25)),
    ("oct25_hourly", "day", EVENT_TOKENS, dt.date(2025, 10, 1), dt.date(2025, 10, 22)),
    ("ftx_ext", "hour", EVENT_TOKENS, dt.date(2022, 10, 1), dt.date(2022, 11, 16)),
    ("ftx_ext", "day", EVENT_TOKENS, dt.date(2022, 10, 1), dt.date(2022, 11, 16)),
    ("svb_ext", "hour", EVENT_TOKENS, dt.date(2023, 2, 1), dt.date(2023, 3, 16)),
    ("svb_ext", "day", EVENT_TOKENS, dt.date(2023, 2, 1), dt.date(2023, 3, 16)),
    ("core_daily", "day", CORE_TOKENS, dt.date(2025, 1, 1), dt.date(2026, 6, 30)),
]


def request_key(bucket: str, tokens, start, end) -> str:
    return f"{bucket}|{','.join(tokens)}|{pd.Timestamp(start).date()}|{pd.Timestamp(end).date()}"


# Retail-split requests (revision R1, plan 3.6): one query per episode, run once on BigQuery.
# Each row of the stored file answers (episode window, fit_end); fit_end is the event start, so
# the retail classes use fit-window activity only.
RETAIL_FILES = {"oct25": "retail_split_oct25.csv.gz", "ftx": "retail_split_ftx.csv.gz",
                "svb": "retail_split_svb.csv.gz"}
RETAIL_REQUESTS = {   # episode: (extract, bucket, tokens, start, end, fit_end)
    "oct25": ("oct25_hourly", "hour", HOURLY_TOKENS, dt.date(2025, 9, 15), dt.date(2025, 10, 25),
              dt.date(2025, 10, 10)),
    "ftx": ("ftx_ext", "hour", EVENT_TOKENS, dt.date(2022, 10, 1), dt.date(2022, 11, 16),
            dt.date(2022, 11, 8)),
    "svb": ("svb_ext", "hour", EVENT_TOKENS, dt.date(2023, 2, 1), dt.date(2023, 3, 16),
            dt.date(2023, 3, 10)),
}


def retail_request_key(bucket: str, tokens, start, end, fit_end) -> str:
    return f"{request_key(bucket, tokens, start, end)}|fit={pd.Timestamp(fit_end).date()}"


# Episode windows whose market prices are stored: the windows the analysis requests, exactly.
EPISODES = {"oct25": (dt.date(2025, 9, 15), dt.date(2025, 10, 25)),
            "ftx": (dt.date(2022, 10, 1), dt.date(2022, 11, 16)),
            "svb": (dt.date(2023, 2, 1), dt.date(2023, 3, 16))}
# Windows [start, end] of the flow requests whose ETH-denominated tokens need a daily ETH price;
# the price request is (start - 1 day, end) (bq_flows.load_resolved_flows_bq).
ETH_FLOW_WINDOWS = [*EPISODES.values(),
                    (dt.date(2025, 1, 1), dt.date(2026, 6, 30)),     # core_daily
                    (dt.date(2025, 10, 1), dt.date(2025, 10, 22))]   # run_validation extra flows
ETH_REQUESTS = [(s - dt.timedelta(days=1), e) for s, e in ETH_FLOW_WINDOWS]
RAW_COLS = ["day", "token", "from_entity", "to_entity", "from_src", "to_src", "volume", "n_tx"]


class SnapshotError(RuntimeError):
    """A request the snapshot cannot serve (missing file, window outside the episode)."""


def enabled() -> bool:
    return os.environ.get("VEIN_SNAPSHOT", "") == "1"


def snapshot_dir() -> Path:
    return Path(os.environ.get("VEIN_SNAPSHOT_DIR") or DEFAULT_DIR)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=None)
def manifest() -> dict:
    path = snapshot_dir() / MANIFEST
    if not path.exists():
        raise SnapshotError(f"{path} missing: run run_snapshot.py first")
    return json.loads(path.read_text())


@lru_cache(maxsize=None)
def _verified(name: str) -> Path:
    """Path of a snapshot file after checking its sha256 against the manifest (once per process)."""
    entry = manifest()["files"].get(name)
    if entry is None:
        raise SnapshotError(f"{name} is not in the snapshot manifest")
    path = snapshot_dir() / name
    if not path.exists():
        raise SnapshotError(f"{path} missing")
    got = sha256_file(path)
    if got != entry["sha256"]:
        raise SnapshotError(f"{name}: sha256 {got} does not match the manifest {entry['sha256']}")
    return path


@lru_cache(maxsize=None)
def _flows(name: str) -> pd.DataFrame:
    df = pd.read_csv(_verified(name), dtype=str, keep_default_na=False, float_precision="round_trip")
    df["volume"] = df["volume"].astype(float)
    df["n_tx"] = df["n_tx"].astype(int)
    return df


def flow_rows(start, end, tokens, bucket: str) -> list[dict]:
    """Raw flow_sql rows of the query (start, end, tokens, bucket) as bq.run_sql returned them."""
    key = bq_sql.select_extract(pd.Timestamp(start).date(), pd.Timestamp(end).date(), tokens, bucket)
    if key not in FLOW_FILES:
        raise SnapshotError(f"extract {key} is not in the snapshot")
    entry = manifest()["files"].get(FLOW_FILES[key])
    if entry is None:
        raise SnapshotError(f"{FLOW_FILES[key]} (extract {key}) is not in the snapshot manifest")
    req = request_key(bucket, tokens, start, end)
    if req not in entry.get("requests", []):
        raise SnapshotError(f"{key} snapshot holds the requests {entry.get('requests')}; "
                            f"{req} is outside it")
    df = _flows(FLOW_FILES[key])
    return df.loc[df["req"] == req, RAW_COLS].to_dict("records")


def retail_rows(start, end, tokens, bucket: str, fit_end) -> list[dict]:
    """Raw rows of the retail-split query (bq_sql.retail_split_flow_sql) for the request, as
    bq.run_sql returned them. Only the requests in RETAIL_REQUESTS are stored."""
    s, e, f = pd.Timestamp(start).date(), pd.Timestamp(end).date(), pd.Timestamp(fit_end).date()
    ep = next((n for n, r in RETAIL_REQUESTS.items()
               if (r[1], list(r[2]), r[3], r[4], r[5]) == (bucket, list(tokens), s, e, f)), None)
    if ep is None:
        raise SnapshotError(f"no stored retail-split request for {bucket} {list(tokens)} "
                            f"{s}..{e} fit_end={f}")
    name = RETAIL_FILES[ep]
    entry = manifest()["files"].get(name)
    if entry is None:
        raise SnapshotError(f"{name} is not in the snapshot manifest")
    req = retail_request_key(bucket, tokens, start, end, fit_end)
    if req not in entry.get("requests", []):
        raise SnapshotError(f"{name} holds {entry.get('requests')}; {req} is outside it")
    df = _flows(name)
    return df.loc[df["req"] == req, RAW_COLS].to_dict("records")




# Labelled-edge request of the entity-resolution validation (run_evaluation step 2b,
# resolver.run_resolution_validation): the edges_sql query of bq_flows.edges_request, one token and
# window. Rows are keyed by request and stored as the query returned them (same SQL text, same bq
# cache entry). Entries are (extract, token, start, end).
EDGE_FILE = "labelled_edges_oct25.csv.gz"
EDGE_REQUESTS = [("oct25_hourly", "USDe", dt.date(2025, 10, 8), dt.date(2025, 10, 14))]
EDGE_COLS = ["from_addr", "to_addr", "volume", "n_tx", "from_cex", "to_cex"]


def edge_request_key(token: str, start, end) -> str:
    return f"edges|{token}|{pd.Timestamp(start).date()}|{pd.Timestamp(end).date()}"


def edge_rows(token: str, start, end) -> list[dict]:
    """Rows of the labelled-edge query for (token, start, end) as bq.run_sql returned them. Empty
    CEX labels are stored as empty strings and returned as None (the query's NULL)."""
    s, e = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    if not any((t, rs, re_) == (token, s, e) for _, t, rs, re_ in EDGE_REQUESTS):
        raise SnapshotError(f"no stored labelled-edge request for {token} {s}..{e}; "
                            f"the snapshot holds {[(t, str(a), str(b)) for _, t, a, b in EDGE_REQUESTS]}")
    entry = manifest()["files"].get(EDGE_FILE)
    if entry is None:
        raise SnapshotError(f"{EDGE_FILE} is not in the snapshot manifest")
    req = edge_request_key(token, s, e)
    if req not in entry.get("requests", []):
        raise SnapshotError(f"{EDGE_FILE} holds {entry.get('requests')}; {req} is outside it")
    df = _edges()
    return df.loc[df["req"] == req, EDGE_COLS].to_dict("records")


@lru_cache(maxsize=None)
def _edges() -> pd.DataFrame:
    df = pd.read_csv(_verified(EDGE_FILE), dtype=str, keep_default_na=False,
                     float_precision="round_trip")
    df["volume"] = df["volume"].astype(float)
    df["n_tx"] = df["n_tx"].astype(int)
    for c in ["from_cex", "to_cex"]:   # object column holding None, as the BigQuery rows do
        df[c] = pd.Series([v if v != "" else None for v in df[c]], index=df.index, dtype=object)
    return df


def _series(df: pd.DataFrame, name: str) -> pd.Series:
    """Series as the price loaders build it: second-resolution timestamps, no frequency."""
    s = pd.Series(df["price"].to_numpy(), index=pd.DatetimeIndex(df["ts"]).as_unit("s"), name=name)
    s.index.name = None
    return s


def eth_daily(start, end) -> pd.Series:
    """Daily ETH/USD exactly as coingecko_prices('ethereum', start, end) returned it. Only the
    request windows listed in ETH_REQUESTS are stored."""
    df = _eth_frame()
    m = (df["req_start"] == str(pd.Timestamp(start).date())) & \
        (df["req_end"] == str(pd.Timestamp(end).date()))
    if not m.any():
        raise SnapshotError(f"no ETH price series for the request {start}..{end} in the snapshot")
    return _series(df.loc[m], "ethereum")


@lru_cache(maxsize=None)
def _eth_frame() -> pd.DataFrame:
    df = pd.read_csv(_verified(ETH_FILE), dtype=str, keep_default_na=False)
    df["ts"] = pd.to_datetime(df["ts"])
    df["price"] = df["price"].astype(float)
    return df


def lido_rows(start, end) -> list[dict]:
    """Raw hourly stETH rows of [start, end) (lido_series_sql output shape)."""
    df = _lido_frame()
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    m = (df["hour_ts"] >= s) & (df["hour_ts"] < e)
    return df.loc[m, ["hour", "steth_mint", "steth_wq_in", "steth_gross", "n_tx"]].to_dict("records")


@lru_cache(maxsize=None)
def _lido_frame() -> pd.DataFrame:
    df = pd.read_csv(_verified(LIDO_FILE), dtype={"hour": str}, keep_default_na=False,
                     float_precision="round_trip")
    df["hour_ts"] = pd.to_datetime(df["hour"], utc=True).dt.tz_localize(None)
    for c in ["steth_mint", "steth_wq_in", "steth_gross"]:
        df[c] = df[c].astype(float)
    df["n_tx"] = df["n_tx"].astype(int)
    return df


@lru_cache(maxsize=None)
def _prices(kind: str, episode: str) -> pd.DataFrame:
    df = pd.read_csv(_verified(f"prices_{kind}_{episode}.csv.gz"), keep_default_na=False,
                     float_precision="round_trip")
    df["ts"] = pd.to_datetime(df["ts"])
    df["price"] = df["price"].astype(float)
    return df


def price_panel(kind: str, assets: dict, start, end) -> pd.DataFrame:
    """Same panel as market_data.build_hourly_price_panel (kind 'hourly', ffill=False) or
    pipeline._daily_prices_raw (kind 'daily'): the quotes the API returned for the request
    [start, end] (not cut to it), one column per asset with at least one quote, built in the
    order of `assets`. Only the episode windows are stored."""
    start, end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    ep = next((n for n, (s, e) in EPISODES.items() if (s, e) == (start, end)), None)
    if ep is None:
        raise SnapshotError(f"no snapshot price request for exactly {start}..{end}")
    df = _prices(kind, ep)
    cols = {}
    for ticker in assets:
        sub = df.loc[df["asset"] == ticker]
        if not sub.empty:
            cols[ticker] = _series(sub, ticker)
    return pd.DataFrame(cols).sort_index()


def check_fingerprint(epoch: str, fingerprint: str) -> None:
    """Raise if the snapshot was built from a different label table for `epoch` (e2025,
    eftx_ext, esvb_ext: each epoch has its own label table)."""
    got = manifest().get("label_fingerprints", {}).get(epoch)
    if got != fingerprint:
        raise SnapshotError(f"snapshot label fingerprint for {epoch} is {got}, not {fingerprint}")


def reset_caches() -> None:
    """Drop the in-process caches (tests and the equality check switch snapshot directories)."""
    for fn in (manifest, _verified, _flows, _edges, _eth_frame, _lido_frame, _prices):
        fn.cache_clear()


def file_entry(path, **meta) -> dict:
    p = Path(path)
    return {"sha256": sha256_file(p), "bytes": p.stat().st_size, **meta}


def episode_windows() -> dict:
    return {k: [str(s), str(e)] for k, (s, e) in EPISODES.items()}

