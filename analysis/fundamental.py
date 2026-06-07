"""
Fundamental analysis using TTM (Trailing Twelve Months) from quarterly statements.
Falls back to annual statements when quarterly data is unavailable.

Metrics:
  - Revenue YoY growth
  - Gross margin
  - Net profit margin
  - ROE
  - Debt ratio
"""

import numpy as np
import pandas as pd
from analysis.utils import nth_valid


def _safe(val) -> float | None:
    try:
        v = float(val)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _row_sum(df: pd.DataFrame, labels: list[str], n: int = 4) -> float | None:
    """Sum of the first n valid values in the first matching label row."""
    for label in labels:
        if label in df.index:
            vals = [_safe(v) for v in df.loc[label].values[:n]]
            vals = [v for v in vals if v is not None]
            if vals:
                return sum(vals[:n])
    return None


def _row_latest(df: pd.DataFrame, labels: list[str]) -> float | None:
    """First valid value from the first matching label row."""
    for label in labels:
        if label in df.index:
            for v in df.loc[label].values:
                sv = _safe(v)
                if sv is not None:
                    return sv
    return None


def _stmt_date(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    try:
        return pd.to_datetime(df.columns[0]).strftime("%Y-%m-%d")
    except Exception:
        return ""


def analyze(
    income_annual: pd.DataFrame,
    balance_sheet: pd.DataFrame,
    income_quarterly: pd.DataFrame = None,
    balance_sheet_quarterly: pd.DataFrame = None,
    finmind_income: pd.DataFrame = None,
    finmind_balance: pd.DataFrame = None,
) -> dict:
    """
    Returns {"score": float 0-100, "details": {label: str}, "signals": [str]}

    Source priority for Taiwan stocks:
      1. FinMind quarterly statements (most reliable & current — reaches 2026 Q1)
      2. yfinance quarterly TTM
      3. yfinance annual statements
    """
    if income_quarterly is None:
        income_quarterly = pd.DataFrame()
    if balance_sheet_quarterly is None:
        balance_sheet_quarterly = pd.DataFrame()
    if finmind_income is None:
        finmind_income = pd.DataFrame()
    if finmind_balance is None:
        finmind_balance = pd.DataFrame()

    signals = []
    details = {}
    raw = 0
    max_raw = 125

    # Decide data source: FinMind quarterly > yfinance quarterly TTM > annual
    use_finmind  = not finmind_income.empty and len(finmind_income.columns) >= 4
    use_quarterly = use_finmind or (not income_quarterly.empty and len(income_quarterly.columns) >= 4)

    if use_finmind:
        inc = finmind_income
        bs  = finmind_balance if not finmind_balance.empty else (
            balance_sheet_quarterly if not balance_sheet_quarterly.empty else balance_sheet)
        source_label = "FinMind季報TTM"
    elif use_quarterly:
        inc = income_quarterly
        bs  = balance_sheet_quarterly if not balance_sheet_quarterly.empty else balance_sheet
        source_label = "季報TTM"
    else:
        inc = income_annual
        bs  = balance_sheet
        source_label = "年報"

    n = 4 if use_quarterly else 1   # how many periods to sum for TTM
    date_str = _stmt_date(inc)

    # --- Revenue YoY growth (TTM vs prior TTM) ---
    rev_labels = ["TotalRevenue", "OperatingRevenue"]
    if use_quarterly and len(inc.columns) >= 8:
        rev_ttm  = _row_sum(inc, rev_labels, n=4)
        rev_prior = _row_sum(
            inc.iloc[:, 4:],   # shift by 4 quarters
            rev_labels, n=4
        )
    else:
        rev_ttm  = _row_latest(inc, rev_labels)
        rev_prior = None
        if not income_annual.empty:
            for label in rev_labels:
                if label in income_annual.index:
                    vals = [_safe(v) for v in income_annual.loc[label].values if _safe(v) is not None]
                    if len(vals) >= 2:
                        rev_ttm, rev_prior = vals[0], vals[1]
                    break

    if rev_ttm is not None and rev_prior not in (None, 0):
        yoy = (rev_ttm - rev_prior) / abs(rev_prior)
        details["營收YoY"] = f"{yoy*100:.1f}%"
        if yoy > 0.20:
            raw += 25
            signals.append(f"營收年增 {yoy*100:.1f}%，成長強勁")
        elif yoy > 0.10:
            raw += 20
        elif yoy > 0:
            raw += 15
        else:
            raw += 5
            signals.append(f"營收年減 {yoy*100:.1f}%")
    else:
        details["營收YoY"] = "N/A"
        raw += 10

    # --- Gross margin (TTM) ---
    gross_ttm = _row_sum(inc, ["GrossProfit"], n=n)
    if gross_ttm is not None and rev_ttm not in (None, 0):
        gm = gross_ttm / rev_ttm
        details["毛利率"] = f"{gm*100:.1f}%"
        if gm > 0.50:
            raw += 25
            signals.append(f"毛利率 {gm*100:.1f}%，極佳競爭力")
        elif gm > 0.35:
            raw += 20
        elif gm > 0.20:
            raw += 15
        else:
            raw += 5
    else:
        details["毛利率"] = "N/A"
        raw += 10

    # --- Net profit margin (TTM) ---
    net_ttm = _row_sum(inc, [
        "NetIncome", "NetIncomeCommonStockholders",
        "NetIncomeContinuousOperations",
        "NetIncomeFromContinuingOperationNetMinorityInterest",
    ], n=n)
    if net_ttm is not None and rev_ttm not in (None, 0):
        nm = net_ttm / rev_ttm
        details["淨利率"] = f"{nm*100:.1f}%"
        if nm > 0.20:
            raw += 25
        elif nm > 0.10:
            raw += 20
        elif nm > 0:
            raw += 10
        else:
            raw += 0
            signals.append("淨利率為負，注意虧損風險")
    else:
        details["淨利率"] = "N/A"
        raw += 10

    # --- ROE: TTM net income / AVERAGE equity ---
    # Net income is a flow over the period, so the denominator should be the
    # average of beginning and ending equity (期初+期末)/2, not a point-in-time
    # snapshot. "Beginning" is one TTM ago: n=4 quarters back, or 1 year back.
    equity_labels = [
        "StockholdersEquity", "CommonStockEquity",
        "TotalEquityGrossMinorityInterest",
    ]
    equity_end   = _row_latest(bs, equity_labels)
    equity_begin = nth_valid(bs, equity_labels, n)  # n periods ago
    if equity_end is not None and equity_begin is not None:
        equity = (equity_end + equity_begin) / 2
    else:
        equity = equity_end  # fall back to ending equity when history is short
    if net_ttm is not None and equity not in (None, 0):
        roe = net_ttm / abs(equity)
        details["ROE"] = f"{roe*100:.1f}%"
        if roe > 0.20:
            raw += 25
            signals.append(f"ROE {roe*100:.1f}%，股東報酬率優異")
        elif roe > 0.15:
            raw += 20
        elif roe > 0.10:
            raw += 15
        else:
            raw += 5
    else:
        details["ROE"] = "N/A"
        raw += 10

    # --- Debt ratio: latest quarter ---
    assets = _row_latest(bs, ["TotalAssets"])
    liab   = _row_latest(bs, [
        "TotalLiabilitiesNetMinorityInterest", "TotalLiabilities",
    ])
    if assets not in (None, 0) and liab is not None:
        dr = liab / assets
        details["負債比"] = f"{dr*100:.1f}%"
        if dr < 0.30:
            raw += 25
            signals.append(f"負債比 {dr*100:.1f}%，財務結構穩健")
        elif dr < 0.50:
            raw += 20
        elif dr < 0.70:
            raw += 10
        else:
            raw += 0
            signals.append(f"負債比 {dr*100:.1f}%，財務槓桿偏高")
    else:
        details["負債比"] = "N/A"
        raw += 10

    score = round((raw / max_raw) * 100, 1)

    if date_str:
        details["資料來源"] = source_label
        details["財報截至"] = date_str

    return {"score": score, "details": details, "signals": signals}
