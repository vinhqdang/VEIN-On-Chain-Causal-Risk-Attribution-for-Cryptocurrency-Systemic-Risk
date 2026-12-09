"""T10: the market factor (vein/factors.py) is estimated on the fit window only."""
import numpy as np
import pandas as pd
import pytest

from vein import factors as fa

FIT_START = pd.Timestamp("2025-09-15 00:00")
EVENT_START = pd.Timestamp("2025-10-10 00:00")
END = pd.Timestamp("2025-10-11 23:00")
ASSETS = ["BTC", "ETH", "BNB", "AAVE", "stETH"]


def _prices(seed=5, market_sign=1.0):
    """Hourly quotes on the hour: one common market shock plus idiosyncratic noise."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(FIT_START, END, freq="h")
    common = rng.normal(0, 0.01, len(idx))
    cols = {}
    for k, a in enumerate(ASSETS):
        beta = 1.0 + 0.2 * k
        eps = rng.normal(0, 0.004, len(idx))
        cols[a] = 100.0 * np.exp(np.cumsum(market_sign * beta * common + eps))
    px = pd.DataFrame(cols, index=idx)
    px["USDC"] = 1.0                     # stablecoin: excluded from the factor
    return px, common


def test_loadings_and_sign_do_not_depend_on_event_prices():
    px, _ = _prices()
    base = fa.build_market_factor(px, FIT_START, EVENT_START)
    pert = px.copy()
    ev = pert.index >= EVENT_START
    rng = np.random.default_rng(99)
    pert.loc[ev, ASSETS] = pert.loc[ev, ASSETS] * np.exp(rng.normal(0, 0.5, (ev.sum(), len(ASSETS))))
    pert.loc[ev, ASSETS] = pert.loc[ev, ASSETS].where(rng.random((ev.sum(), len(ASSETS))) > 0.3)
    other = fa.build_market_factor(pert, FIT_START, EVENT_START)
    pd.testing.assert_series_equal(base.loadings, other.loadings, check_exact=True)
    pd.testing.assert_series_equal(base.mean, other.mean, check_exact=True)
    pd.testing.assert_series_equal(base.sd, other.sd, check_exact=True)
    assert base.sign == other.sign and base.assets == other.assets
    # the path is identical wherever both quotes of the bucket precede the event; the last fit
    # hour and the event hours use event-window quotes
    pre = base.M.index + pd.Timedelta(hours=1) < EVENT_START
    pd.testing.assert_series_equal(base.M[pre], other.M[pre], check_exact=True)
    assert not np.allclose(base.M[~pre], other.M[~pre])


def test_sign_positive_means_market_falls():
    px, common = _prices(market_sign=1.0)
    f = fa.build_market_factor(px, FIT_START, EVENT_START)
    r = fa.filled_returns(px, f.assets, FIT_START, END)
    mean_ret = r.mean(axis=1)
    ok = mean_ret.notna()
    assert np.corrcoef(f.M[ok], mean_ret[ok])[0, 1] < -0.9
    # the factor tracks the (negated) common shock on the fit window: the return over [t, t+1)
    # carries the shock of the quote at t+1 (common[k] is the increment into hour k)
    c_ret = pd.Series(common[1:], index=px.index[:-1])
    fit = (f.M.index >= FIT_START) & (f.M.index + pd.Timedelta(hours=1) < EVENT_START)
    assert np.corrcoef(f.M[fit], -c_ret.reindex(f.M.index[fit]))[0, 1] > 0.9


def test_asset_gate_excludes_stablecoins_and_sparse_assets():
    px, _ = _prices()
    rng = np.random.default_rng(1)
    sparse = px["AAVE"].copy()
    fit_idx = px.index[px.index < EVENT_START]
    drop = rng.choice(fit_idx, int(0.3 * len(fit_idx)), replace=False)   # 70% observed: below 0.75
    sparse.loc[drop] = np.nan
    px["AAVE"] = sparse
    kept = fa.factor_assets(px, FIT_START, EVENT_START)
    assert "AAVE" not in kept and "USDC" not in kept
    assert set(kept) == {"BTC", "ETH", "BNB", "stETH"}
    f = fa.build_market_factor(px, FIT_START, EVENT_START)
    assert "AAVE" in f.excluded and "AAVE" not in f.assets
    assert 0.6 < f.shares["AAVE"] < 0.75 and f.shares["BTC"] == 1.0


def test_asset_gate_is_inclusive_at_three_quarters():
    px, _ = _prices()
    fit_idx = px.index[px.index < EVENT_START]
    n = len(fit_idx)                                  # 600 fit hours
    assert n == 600
    aave = px.loc[fit_idx, "AAVE"].copy()
    px.loc[fit_idx, "AAVE"] = aave.where(np.arange(n) < 450)     # 450 / 600 = 0.75 observed
    assert fa.observed_shares(px, FIT_START, EVENT_START)["AAVE"] == pytest.approx(0.75)
    assert "AAVE" in fa.factor_assets(px, FIT_START, EVENT_START)
    px.loc[fit_idx, "AAVE"] = aave.where(np.arange(n) < 447)     # 0.745: excluded
    assert "AAVE" not in fa.factor_assets(px, FIT_START, EVENT_START)


def test_fit_rows_cover_most_of_fit_window_when_coverage_is_at_least_75_percent():
    px, _ = _prices(seed=21)
    rng = np.random.default_rng(3)
    fit_idx = px.index[px.index < EVENT_START]
    n = len(fit_idx)
    for a in ASSETS:                                    # exactly 20% of fit hours missing: 80% observed
        gaps = np.zeros(n, dtype=bool)
        gaps[rng.choice(n, int(0.2 * n), replace=False)] = True
        px.loc[fit_idx[gaps], a] = np.nan
    f = fa.build_market_factor(px, FIT_START, EVENT_START)
    assert set(f.assets) == set(ASSETS)
    assert all(f.shares[a] >= 0.75 for a in ASSETS)
    assert f.n_fit_rows >= 0.9 * f.n_fit_hours
    assert f.n_fit_rows <= f.n_fit_hours - 1          # the last fit hour is never a fit row
    assert 0.0 < f.explained <= 1.0 and f.loadings.pow(2).sum() == pytest.approx(1.0)


def test_no_back_fill_and_no_look_ahead_in_filled_prices():
    px, _ = _prices()
    first = FIT_START + pd.Timedelta(hours=5)
    px.loc[px.index < first, "BTC"] = np.nan          # BTC has its first quote at hour 5
    lp = fa.filled_log_prices(px, ["BTC"], FIT_START, END)
    assert lp["BTC"].loc[:first - pd.Timedelta(hours=1)].isna().all()     # no back-fill
    # rows before the first quote cannot enter the fit: 5 leading rows are dropped
    f = fa.build_market_factor(px, FIT_START, EVENT_START)
    assert f.n_fit_rows == f.n_fit_hours - 1 - 5
    # filled prices at t do not change when quotes after t change
    cut = FIT_START + pd.Timedelta(hours=200)
    alt = px.copy()
    later = alt.index > cut
    alt.loc[later, ASSETS] = alt.loc[later, ASSETS] * 1.5
    lp2 = fa.filled_log_prices(alt, ASSETS, FIT_START, END)
    lp1 = fa.filled_log_prices(px, ASSETS, FIT_START, END)
    pd.testing.assert_frame_equal(lp1.loc[:cut], lp2.loc[:cut])


def test_z_matrix_columns_and_lag():
    M = pd.Series([0.5, -1.0, 2.0], index=pd.date_range("2025-10-10", periods=3, freq="h"))
    Z = fa.market_matrix(M)
    assert list(Z.columns) == fa.MARKET_COLS
    assert Z["M_lag1"].tolist() == [0.0, 0.5, -1.0]
    assert Z["M_pos"].tolist() == [0.5, 0.0, 2.0]


def test_leave_one_out_mean_is_lagged_and_excludes_self():
    idx = pd.date_range("2025-10-10", periods=4, freq="h")
    S = pd.DataFrame({"A": [1.0, 2, 3, 4], "B": [3.0, 4, 5, 6], "C": [5.0, 6, 7, 8]}, index=idx)
    loo = fa.leave_one_out_mean_lag(S, "A")
    assert loo.tolist() == [0.0, 4.0, 5.0, 6.0]         # mean(B, C) at t-1
    with pytest.raises(ValueError):
        fa.leave_one_out_mean_lag(S[["A"]], "A")


def test_too_few_assets_raises():
    px, _ = _prices()
    with pytest.raises(ValueError):
        fa.build_market_factor(px[["BTC", "USDC"]], FIT_START, EVENT_START)
