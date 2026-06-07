"""
Shared EPS calculation utility.

Formula: EPS = (稅後淨利 − 特別股股利) / 流通在外普通股股數
           = NetIncomeCommonStockholders / BasicAverageShares

NetIncomeCommonStockholders already equals (NetIncome - PreferredStockDividends),
so it directly implements the standard formula. If that row is unavailable, we fall
back to plain NetIncome (covers companies with no preferred stock).
"""

import numpy as np
import pandas as pd


def _safe(val) -> float | None:
    try:
        v = float(val)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def compute_quarterly_eps(income_quarterly: pd.DataFrame) -> list[float]:
    """
    Calculate quarterly EPS from raw financial statement rows.

    Returns a list of EPS values ordered newest-first (same as yfinance column order),
    filtering out quarters where either input is missing or shares == 0.
    """
    if income_quarterly.empty:
        return []

    # (稅後淨利 - 特別股股利)
    net_income_row = None
    for label in ["NetIncomeCommonStockholders", "NetIncome",
                  "NetIncomeFromContinuingOperationNetMinorityInterest"]:
        if label in income_quarterly.index:
            net_income_row = income_quarterly.loc[label]
            break
    if net_income_row is None:
        return []

    # 流通在外普通股股數 (加權平均)
    shares_row = None
    for label in ["BasicAverageShares", "DilutedAverageShares"]:
        if label in income_quarterly.index:
            shares_row = income_quarterly.loc[label]
            break
    if shares_row is None:
        return []

    eps_values = []
    for ni_val, sh_val in zip(net_income_row.values, shares_row.values):
        ni = _safe(ni_val)
        sh = _safe(sh_val)
        if ni is None or sh is None or sh == 0:
            continue
        eps_values.append(ni / sh)

    return eps_values


def historical_ttm_pe(price_df: pd.DataFrame, dated_eps: list) -> list[float]:
    """
    Compute a series of historical trailing P/E ratios.

    Args:
        price_df:  OHLCV DataFrame indexed by date.
        dated_eps: list of (date, quarterly_eps) tuples, newest-first.

    Uses a ROLLING TTM window (step = 1 quarter): each point sums a quarter and
    the 3 quarters before it into an annualised EPS, then divides the closing
    price as of that quarter-end. Stepping by 1 (instead of 4) yields far more
    sample points — e.g. ~5 from 2 years of data instead of 2 — so the median
    is statistically meaningful.

    Returns the list of P/E values filtered to the plausible range 1 < pe < 500.
    """
    if not dated_eps:
        return []

    pe_list = []
    for i in range(0, len(dated_eps) - 3):
        annual_eps = sum(e for _, e in dated_eps[i:i + 4])
        if annual_eps <= 0:
            continue
        target_date = dated_eps[i][0]
        if target_date is None:
            continue
        price_slice = price_df[price_df.index <= target_date]
        if price_slice.empty:
            continue
        pe = price_slice["Close"].iloc[-1] / annual_eps
        if 1 < pe < 500:
            pe_list.append(pe)
    return pe_list


def nth_valid(df: pd.DataFrame, labels: list[str], idx: int) -> float | None:
    """
    Return the idx-th valid (finite) value from the first matching label row.
    idx=0 is the most recent period. Returns None if unavailable.
    """
    for label in labels:
        if label in df.index:
            vals = [_safe(v) for v in df.loc[label].values]
            vals = [v for v in vals if v is not None]
            if idx < len(vals):
                return vals[idx]
            return None
    return None
