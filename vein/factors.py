"""Market factor Z_t for the sensitivity analysis (revision R1, plan Main 1).

The factor is the first principal component (PC1) of hourly log returns of the non-stable market
assets (config.MARKET_ASSETS without the stablecoins) whose observed hourly quotes cover at least
MIN_OBSERVED = 0.75 of the fit-window hours. Everything that estimates the factor (the asset set,
the forward-filled return grid, the standardisation and the loadings) uses fit-window information
only. Event-window quotes enter only through the score M_t, so changing them leaves the loadings
unchanged.

Conventions:
  Quotes    observed hourly quotes, floored to the hour (DefiLlama stamps a few seconds off the hour).
            Forward fill as of each hour: P~_{a,t} is the last observed quote at or before hour t
            (quotes before the window start count, they are past information). There is no back-fill:
            hours before an asset's first quote have no price, and a return is defined only where
            the filled prices at t and t+1 both exist.
  Returns   r_{a,t} = log P~_{a,t+1} - log P~_{a,t}, the return of the flow bucket [t, t+1) UTC.
  Fit rows  hours t with fit_start <= t and t + 1h < fit_end (the last fit hour is excluded because
            its return uses the first event-window quote), with a defined return for every selected
            asset. Standardisation (mean, sd), PC1 loadings w and the sign are estimated on these rows.
  M_t       s * (z_t . w) with z_t = (r_t - mean) / sd, s = -1 or +1 so that M_t > 0 means the market
            falls (corr(M, mean standardised return) < 0 on the fit rows). M_t is NaN where a return
            is undefined (an asset without any quote yet); the callers refuse NaN factor values.
            The last hour of the path uses the filled price at the following hour.
  Z_t       = [M_t, M_{t-1}, max(M_t, 0)] (columns MARKET_COLS); M_{-1} is set to 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config

STABLE_ASSETS = {"USDe", "USDC", "DAI"}        # stablecoins among config.MARKET_ASSETS
MIN_OBSERVED = 0.75                             # share of fit-window hours with an observed quote
MIN_COMPLETE_ROWS = 30                          # fit rows needed for the PC1 fit
MARKET_COLS = ["M", "M_lag1", "M_pos"]


@dataclass(frozen=True)
class MarketFactor:
    assets: tuple               # assets in the PC1 fit (order of the loadings)
    excluded: tuple             # non-stable market assets below the observed-quote gate
    shares: pd.Series           # observed-quote share in the fit window, every non-stable market asset
    mean: pd.Series             # fit-row mean of r_{a,t} per asset
    sd: pd.Series               # fit-row standard deviation of r_{a,t} per asset
    loadings: pd.Series         # PC1 loadings w (unit norm)
    sign: int                   # s in M_t = s * z_t . w
    explained: float            # share of the variance of the standardised fit rows explained by PC1
    n_fit_rows: int             # fit rows with complete filled returns used for the fit
    n_fit_hours: int            # hours in the fit window [fit_start, fit_end)
    M: pd.Series                # factor path, indexed by hour (UTC, tz-naive); NaN where undefined

    @property
    def fit_row_share(self) -> float:
        """Fit rows used over the hours of the fit window."""
        return self.n_fit_rows / self.n_fit_hours

    def Z(self) -> pd.DataFrame:
        """Z_t = [M_t, M_{t-1}, max(M_t, 0)] indexed by hour."""
        return market_matrix(self.M)

    def event_summary(self, ev0, ev1) -> dict:
        """Diagnostics of the factor path on the event hours [ev0, ev1]."""
        m = self.M[(self.M.index >= pd.Timestamp(ev0)) & (self.M.index <= pd.Timestamp(ev1))]
        return {"n_event_hours": int(len(m)), "n_missing": int(m.isna().sum()),
                "max_abs_M": float(m.abs().max()), "max_M": float(m.max()),
                "min_M": float(m.min()), "sd_M": float(m.std())}


def hourly_quotes(prices: pd.DataFrame) -> pd.DataFrame:
    """Quotes on the hour: timestamps floored to the hour (a quote 1 s early and one 3 s late
    stamp the same hour); the last quote wins if two floor to one hour."""
    p = prices.copy()
    p.index = pd.DatetimeIndex(p.index).floor("h")
    p = p[~p.index.duplicated(keep="last")].sort_index()
    return p.astype(float)


def _hour_grid(start, end) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="h")


def observed_shares(prices: pd.DataFrame, fit_start, fit_end) -> pd.Series:
    """Share of fit-window hours [fit_start, fit_end) with an observed (not filled) quote, for every
    non-stable market asset in prices."""
    grid = pd.date_range(pd.Timestamp(fit_start), pd.Timestamp(fit_end), freq="h", inclusive="left")
    q = hourly_quotes(prices).reindex(grid)
    names = [c for c in prices.columns if c not in STABLE_ASSETS and c in config.MARKET_ASSETS]
    return pd.Series({c: float(q[c].notna().mean()) for c in names}, name="observed_share", dtype=float)


def factor_assets(prices: pd.DataFrame, fit_start, fit_end,
                  min_observed: float = MIN_OBSERVED) -> list[str]:
    """Non-stable market assets with observed quotes in at least min_observed of the fit hours."""
    sh = observed_shares(prices, fit_start, fit_end)
    return [c for c in sh.index if sh[c] >= min_observed]


def filled_log_prices(prices: pd.DataFrame, assets, start, end) -> pd.DataFrame:
    """log P~_{a,t} on the hourly grid [start, end]: the last observed quote at or before each hour
    (forward fill only; no back-fill, so hours before the first quote stay NaN)."""
    q = hourly_quotes(prices)[list(assets)]
    grid = _hour_grid(start, end)
    filled = q.reindex(q.index.union(grid)).sort_index().ffill().reindex(grid)
    return np.log(filled)


def filled_returns(prices: pd.DataFrame, assets, start, end) -> pd.DataFrame:
    """r_{a,t} = log P~_{a,t+1} - log P~_{a,t} for the hours t in [start, end]; NaN until both
    filled prices exist."""
    grid = _hour_grid(start, pd.Timestamp(end) + pd.Timedelta(hours=1))
    lp = filled_log_prices(prices, assets, grid[0], grid[-1])
    r = lp.shift(-1) - lp
    return r.loc[pd.Timestamp(start):pd.Timestamp(end)]


def build_market_factor(prices: pd.DataFrame, fit_start, fit_end,
                        min_observed: float = MIN_OBSERVED, path_end=None) -> MarketFactor:
    """PC1 market factor with the asset gate, standardisation, loadings and sign estimated on the
    fit window [fit_start, fit_end) only. The path M is returned on [fit_start, path_end]
    (default: the last price hour); event-window and later quotes contribute to the path only.

    prices: hourly quotes (not forward-filled) of the market assets, one column per asset."""
    fit_start, fit_end = pd.Timestamp(fit_start), pd.Timestamp(fit_end)
    path_end = pd.Timestamp(path_end) if path_end is not None else pd.DatetimeIndex(prices.index).max()
    shares = observed_shares(prices, fit_start, fit_end)
    assets = [c for c in shares.index if shares[c] >= min_observed]
    excluded = tuple(c for c in shares.index if c not in assets)
    if len(assets) < 2:
        raise ValueError(f"market factor needs at least two non-stable assets with observed quotes in "
                         f"at least {min_observed:.0%} of the fit hours, found {assets} "
                         f"(shares {shares.round(3).to_dict()})")
    r = filled_returns(prices, assets, fit_start, path_end)
    fit_hours = pd.date_range(fit_start, fit_end, freq="h", inclusive="left")
    # a fit return needs the filled price at t+1, so the last fit hour (its t+1 is the event
    # start) is excluded
    fit = r[(r.index >= fit_start) & (r.index + pd.Timedelta(hours=1) < fit_end)]
    complete_fit = fit.dropna()
    if len(complete_fit) < MIN_COMPLETE_ROWS:
        raise ValueError(f"only {len(complete_fit)} complete fit rows (need {MIN_COMPLETE_ROWS})")
    mean = complete_fit.mean()
    sd = complete_fit.std()
    if (sd <= 0).any() or sd.isna().any():
        raise ValueError(f"degenerate fit-row return std for {list(sd[sd <= 0 | sd.isna()].index)}")
    zfit = (complete_fit - mean) / sd
    X = zfit.to_numpy()
    _, s_vals, vt = np.linalg.svd(X, full_matrices=False)
    w = vt[0]
    w = w if w.sum() >= 0 else -w            # fixes the arbitrary SVD sign before the orientation
    explained = float(s_vals[0] ** 2 / np.sum(s_vals ** 2))
    score_fit = X @ w
    ref = zfit.mean(axis=1).to_numpy()
    corr = np.corrcoef(score_fit, ref)[0, 1]
    sign = -1 if corr > 0 else 1             # M > 0 when the market falls
    z_all = (r - mean) / sd                  # NaN where an asset has no price yet
    M = pd.Series(sign * (z_all.to_numpy() @ w), index=r.index, name="M")
    M[z_all.isna().any(axis=1)] = np.nan
    return MarketFactor(assets=tuple(assets), excluded=excluded, shares=shares,
                        mean=mean, sd=sd, loadings=pd.Series(w, index=assets, name="loading"),
                        sign=int(sign), explained=explained, n_fit_rows=int(len(complete_fit)),
                        n_fit_hours=int(len(fit_hours)), M=M)


def market_matrix(M: pd.Series) -> pd.DataFrame:
    """Z_t = [M_t, M_{t-1}, max(M_t, 0)] on the hours of M (M_{-1} = 0)."""
    m = pd.Series(M).astype(float)
    lag = m.shift(1).fillna(0.0)
    return pd.DataFrame({"M": m, "M_lag1": lag, "M_pos": m.clip(lower=0.0)}, index=m.index)[MARKET_COLS]


def leave_one_out_mean_lag(stress: pd.DataFrame, entity: str) -> pd.Series:
    """F2 helper: S̄_{-i,t-1}, the mean over the other entities of their lagged stress (0 at the
    first hour)."""
    others = stress.drop(columns=[entity])
    if others.shape[1] == 0:
        raise ValueError("leave-one-out mean needs at least two entities")
    return others.mean(axis=1).shift(1).fillna(0.0).rename(f"loo_mean_lag[{entity}]")
