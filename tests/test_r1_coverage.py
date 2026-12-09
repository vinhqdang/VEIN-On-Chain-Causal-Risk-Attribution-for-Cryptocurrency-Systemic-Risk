"""T14: coverage shares (vein/coverage.py) partition the rows they are computed from."""
import json
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vein import bq_flows, coverage as cov, snapshot as snap

ROOT = Path(__file__).resolve().parents[1]
COVERAGE_V2 = ROOT / "results" / "coverage_v2.json"
DAY = "2025-10-09T01:00:00+00:00"


def _rows():
    raw = pd.DataFrame([
        (DAY, "USDC", "Binance", "Aave", "seed", "seed", 100.0, 2),        # named-named
        (DAY, "USDC", "Binance", "Binance", "seed", "label", 30.0, 1),     # same entity
        (DAY, "USDC", "retail_small", "Bybit", "retail", "label", 40.0, 1),   # one side, CEX
        (DAY, "USDT", "retail_mintburn", "Ethena", "retail", "seed", 20.0, 1),  # mint/burn
        (DAY, "USDT", "Copper", "retail_large", "label", "retail", 10.0, 1),  # custodian -> retail
        (DAY, "USDT", "Lido", "Aave", "seed", "seed", 5.0, 1),             # DeFi named-named
    ], columns=bq_flows.RAW_FLOW_COLS)
    raw["day"] = pd.to_datetime(raw["day"], utc=True).dt.tz_localize(None)
    return raw


def test_categories_partition_the_rows():
    df = cov.classify(cov.usd_frames(_rows(), None, None))
    cats = df.groupby("cat")["usd_daily"].sum().to_dict()
    assert set(cats) == {"named_named", "same_entity", "one_side", "mint_burn"}
    assert cats["named_named"] == pytest.approx(105.0)
    assert cats["same_entity"] == pytest.approx(30.0)
    assert cats["one_side"] == pytest.approx(50.0)
    assert cats["mint_burn"] == pytest.approx(20.0)
    assert sum(cats.values()) == pytest.approx(df["usd_daily"].sum())


def test_window_block_shares_sum_to_one_and_types_partition():
    df = cov.classify(cov.usd_frames(_rows(), None, None))
    panel = pd.DataFrame({"day": [pd.Timestamp(DAY).tz_localize(None)] * 2,
                          "from_entity": ["Binance", "Aave"], "to_entity": ["Aave", "retail"],
                          "usd_volume": [100.0, 7.0]})
    b = cov.window_block(df, panel, 1000.0, dt.date(2025, 10, 8), dt.date(2025, 10, 12))
    d1, n, i, m = b["D1_usd"], b["N_usd"], b["I_usd"], b["M_usd"]
    total = float(df["usd_daily"].sum())
    assert d1 + i + m == pytest.approx(total)                   # D1, I and M partition the rows
    assert (n + b["one_side_usd"]) == pytest.approx(d1)
    assert b["ratios"]["N_over_D1"] == pytest.approx(n / d1)
    assert b["ratios"]["I_over_D1_plus_I"] == pytest.approx(i / (d1 + i))
    assert b["P_usd"] == pytest.approx(107.0)                   # both rows keep a named side
    for t, v in b["by_type"].items():
        if v["volume_usd"]:
            assert v["share_named_counterparty"] + v["share_unlabelled_counterparty"] == pytest.approx(1.0)
    # retail: its counterpart is always labelled in these rows, so its unlabelled share is 0
    assert b["by_type"]["retail"]["share_unlabelled_counterparty"] == pytest.approx(0.0)


def test_usd_daily_uses_daily_eth_and_mean_eth_separately():
    raw = pd.DataFrame([(DAY, "WETH", "Binance", "Aave", "seed", "seed", 2.0, 1)],
                       columns=bq_flows.RAW_FLOW_COLS)
    raw["day"] = pd.to_datetime(raw["day"], utc=True).dt.tz_localize(None)
    eth = pd.Series([1500.0], index=pd.DatetimeIndex(["2025-10-09"]))
    out = cov.usd_frames(raw, eth, 3000.0)
    assert out["usd_daily"].iloc[0] == pytest.approx(3000.0)
    assert out["usd_mean"].iloc[0] == pytest.approx(6000.0)


@pytest.mark.skipif(not COVERAGE_V2.exists(), reason="results/coverage_v2.json not written")
def test_coverage_v2_partitions_and_matches_coverage_json():
    res = json.loads(COVERAGE_V2.read_text())
    for ep, v in res["episodes"].items():
        for w in ["full", "fit", "event"]:
            b = v[w]
            # the split rows: D1 + I + M is the whole row volume (checked in the stored check block)
            assert b["D1_usd"] + b["I_usd"] + b["M_usd"] > 0
            assert b["N_usd"] + b["one_side_usd"] == pytest.approx(b["D1_usd"], rel=1e-12)
            for t, x in b["by_type"].items():
                if x["volume_usd"]:
                    assert x["share_named_counterparty"] + x["share_unlabelled_counterparty"] == \
                        pytest.approx(1.0, abs=1e-12)
        assert 0 < v["check"]["split_share_of_D0_adjusted"] <= 1.0
    # the October panel ratios agree with the submitted coverage table (panel tokens, coverage.json):
    # D1/D0 = one-side share + distinct named share; N/D1 = distinct / entity-touching
    cj = json.loads((ROOT / "results" / "coverage.json").read_text())["oct25_hourly"]["panel_tokens"]
    o = res["episodes"]["oct25"]["full"]["ratios"]
    assert o["D1_over_D0"] == pytest.approx(cj["one_side"] + cj["both_resolved_distinct"], abs=2e-4)
    assert o["N_over_D1"] == pytest.approx(cj["named_distinct_share_of_touching"], abs=2e-4)


@pytest.mark.skipif(not (snap.DEFAULT_DIR / snap.MANIFEST).exists(), reason="snapshot not built")
def test_real_split_rows_partition_into_categories():
    s, e = dt.date(2022, 10, 1), dt.date(2022, 11, 16)
    raw = snap.retail_rows(s, e, snap.EVENT_TOKENS, "hour", dt.date(2022, 11, 8))
    df = cov.classify(cov.usd_frames(cov._split_frame(raw), snap.eth_daily(s - dt.timedelta(days=1), e),
                                     bq_flows._eth_usd(s, e)))
    assert set(df["cat"]) <= {"named_named", "same_entity", "one_side", "mint_burn"}
    assert not (df["cat"] == "none").any()
    total = float(df["usd_daily"].sum())
    parts = df.groupby("cat")["usd_daily"].sum().sum()
    assert parts == pytest.approx(total, rel=1e-12)
