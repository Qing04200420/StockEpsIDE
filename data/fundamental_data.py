import os
import warnings
from datetime import datetime, timedelta
import yfinance as yf
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

warnings.filterwarnings("ignore", category=FutureWarning)

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"


def fetch_financials(symbol: str) -> dict:
    """
    Returns a dict with keys:
      info, income_annual, income_quarterly, balance_sheet, pe_history
    All values may be None/empty if data is unavailable.
    """
    ticker = yf.Ticker(symbol)

    info = {}
    try:
        info = ticker.info or {}
    except Exception:
        pass

    income_annual = pd.DataFrame()
    income_quarterly = pd.DataFrame()
    try:
        result = ticker.get_income_stmt(freq="yearly")
        if result is not None and not result.empty:
            income_annual = result
    except Exception:
        pass
    try:
        result = ticker.get_income_stmt(freq="quarterly")
        if result is not None and not result.empty:
            income_quarterly = result
    except Exception:
        pass

    balance_sheet = pd.DataFrame()
    try:
        result = ticker.get_balance_sheet(freq="yearly")
        if result is not None and not result.empty:
            balance_sheet = result
    except Exception:
        pass

    balance_sheet_quarterly = pd.DataFrame()
    try:
        result = ticker.get_balance_sheet(freq="quarterly")
        if result is not None and not result.empty:
            balance_sheet_quarterly = result
    except Exception:
        pass

    # FinMind supplementary data (primary source for fundamentals when available).
    # One call to TaiwanStockFinancialStatements yields BOTH the EPS series and the
    # income-statement rows, so we don't pay for two requests.
    # NOTE: strip the suffix via split('.') — do NOT chain .replace('.TW','') because
    # '.TW' is a prefix of '.TWO', so OTC symbols like '3324.TWO' would become
    # '3324O' and silently return no FinMind data (falling back to stale yfinance).
    stock_id = symbol.split(".")[0]
    finmind_eps, finmind_income, st_status = _fetch_finmind_statements(stock_id)
    finmind_balance, bs_status = _fetch_finmind_balance(stock_id)
    institutional = _fetch_finmind_institutional(stock_id)

    # "degraded" = FinMind was reachable-attempted but the call FAILED (timeout,
    # rate-limit, HTTP error) — distinct from a genuine empty (stock not covered)
    # or no token configured. In that case fundamentals silently fall back to the
    # often-stale yfinance data, so we surface a warning on the panel.
    finmind_degraded = "error" in (st_status, bs_status)

    return {
        "info": info,
        "income_annual": income_annual,
        "income_quarterly": income_quarterly,
        "balance_sheet": balance_sheet,
        "balance_sheet_quarterly": balance_sheet_quarterly,
        "finmind_eps": finmind_eps,
        "finmind_income": finmind_income,
        "finmind_balance": finmind_balance,
        "institutional": institutional,
        "finmind_degraded": finmind_degraded,
    }


def _finmind_get(params: dict) -> tuple[list, str]:
    """
    Call FinMind. Returns (data, status) where status is:
      'ok'       — request succeeded (data may still be empty if uncovered)
      'no_token' — no FINMIND_TOKEN configured (expected, not a failure)
      'error'    — timeout / rate-limit / HTTP error (transient failure → degrade)
    """
    token = os.getenv("FINMIND_TOKEN", "")
    if not token:
        return [], "no_token"
    try:
        import requests
        resp = requests.get(FINMIND_URL, params={**params, "token": token}, timeout=15)
        resp.raise_for_status()
        return (resp.json().get("data", []) or []), "ok"
    except Exception:
        return [], "error"


def _pivot_statements(data: list, type_map: dict[str, str]) -> pd.DataFrame:
    """
    Reshape FinMind statement rows (long format: date/type/value) into a
    yfinance-style DataFrame: index = mapped labels, columns = quarter-end dates
    NEWEST-FIRST. Values are single-quarter (FinMind reports per-quarter, not
    cumulative), so downstream TTM summation of 4 quarters is correct.
    """
    if not data:
        return pd.DataFrame()
    df = pd.DataFrame(data)
    df = df[df["type"].isin(type_map)].copy()
    if df.empty:
        return pd.DataFrame()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["label"] = df["type"].map(type_map)
    wide = df.pivot_table(index="label", columns="date", values="value", aggfunc="first")
    # newest-first columns to match yfinance convention used across analysis/
    wide = wide.reindex(sorted(wide.columns, reverse=True), axis=1)
    return wide


def _fetch_finmind_statements(stock_id: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Returns (eps_df, income_df, status).
      eps_df    — columns [date, value], oldest-first (unchanged legacy format).
      income_df — yfinance-shaped income statement (TotalRevenue/GrossProfit/NetIncome),
                  newest-first columns.
      status    — FinMind call status from _finmind_get ('ok'/'no_token'/'error').
    """
    data, status = _finmind_get({
        "dataset": "TaiwanStockFinancialStatements",
        "data_id": stock_id,
        "start_date": "2020-01-01",
    })
    if not data:
        return pd.DataFrame(), pd.DataFrame(), status

    df = pd.DataFrame(data)

    # EPS series (legacy format: oldest-first date/value)
    eps_df = df[df["type"] == "EPS"][["date", "value"]].copy()
    eps_df["date"] = pd.to_datetime(eps_df["date"])
    eps_df["value"] = pd.to_numeric(eps_df["value"], errors="coerce")
    eps_df = eps_df.dropna().sort_values("date")

    income_df = _pivot_statements(data, {
        "Revenue":         "TotalRevenue",
        "GrossProfit":     "GrossProfit",
        "IncomeAfterTaxes": "NetIncome",   # 稅後淨利
    })
    return eps_df, income_df, status


def _fetch_finmind_balance(stock_id: str) -> tuple[pd.DataFrame, str]:
    """yfinance-shaped quarterly balance sheet from FinMind (newest-first), with status."""
    data, status = _finmind_get({
        "dataset": "TaiwanStockBalanceSheet",
        "data_id": stock_id,
        "start_date": "2020-01-01",
    })
    return _pivot_statements(data, {
        "TotalAssets":  "TotalAssets",
        "Liabilities":  "TotalLiabilitiesNetMinorityInterest",
        "Equity":       "StockholdersEquity",
    }), status


def _fetch_finmind_institutional(stock_id: str) -> pd.DataFrame:
    """
    Daily net institutional buy/sell (法人籌碼) over the last ~120 days.
    Returns DataFrame indexed by date (ascending) with net-shares columns:
      foreign (外資)、trust (投信)、dealer (自營商).
    Empty DataFrame if unavailable.
    """
    start = (datetime.now() - timedelta(days=120)).strftime("%Y-%m-%d")
    data, _status = _finmind_get({
        "dataset": "TaiwanStockInstitutionalInvestorsBuySell",
        "data_id": stock_id,
        "start_date": start,
    })
    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    for col in ("buy", "sell"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["net"] = df["buy"] - df["sell"]

    # collapse FinMind's 5 investor names into 3 standard categories
    cat = {
        "Foreign_Investor":     "foreign",
        "Foreign_Dealer_Self":  "foreign",
        "Investment_Trust":     "trust",
        "Dealer_self":          "dealer",
        "Dealer_Hedging":       "dealer",
    }
    df["cat"] = df["name"].map(cat)
    df = df.dropna(subset=["cat"])
    if df.empty:
        return pd.DataFrame()

    wide = df.pivot_table(index="date", columns="cat", values="net", aggfunc="sum").fillna(0)
    wide.index = pd.to_datetime(wide.index)
    wide = wide.sort_index()  # ascending by date
    for c in ("foreign", "trust", "dealer"):
        if c not in wide.columns:
            wide[c] = 0.0
    return wide[["foreign", "trust", "dealer"]]
