"""
Market overview data: TAIEX, OTC index, and TX futures (台指期).

Data sources:
  - yfinance  ^TWII  → 加權指數
  - yfinance  ^TWOII → 上櫃指數（若 yfinance 支援）
  - FinMind   TaiwanFuturesDaily / TX → 台指期（日收盤；夜盤即時需付費 API）
"""

import datetime
import yfinance as yf
import pandas as pd
from data.fundamental_data import _finmind_get


# ── session helper ───────────────────────────────────────────────────────────

def _tw_session() -> str:
    """Return current Taiwan market session label."""
    tz_tw = datetime.timezone(datetime.timedelta(hours=8))
    now   = datetime.datetime.now(tz_tw)
    t     = now.hour * 60 + now.minute  # minutes since midnight (Taiwan time)

    # Weekends: futures are off
    if now.weekday() >= 5:
        return "假日休市"
    if 9 * 60 <= t < 13 * 60 + 30:
        return "日盤交易中"
    if 13 * 60 + 30 <= t < 15 * 60 + 45:
        return "盤後"
    if t >= 15 * 60 + 45 or t < 5 * 60:
        return "夜盤交易中"
    return "盤前"


# ── index fetch ──────────────────────────────────────────────────────────────

def _fetch_index(symbol: str, label: str) -> dict:
    """Fetch latest close + 20-day sparkline for a yfinance index symbol."""
    try:
        hist = yf.Ticker(symbol).history(period="1mo")
        if hist.empty:
            return {"available": False, "label": label}

        close = float(hist["Close"].iloc[-1])
        prev  = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else close
        chg   = close - prev
        pct   = chg / prev * 100 if prev else 0.0
        spark = [round(float(v), 2) for v in hist["Close"].values[-20:]]
        vol   = int(hist["Volume"].iloc[-1]) if "Volume" in hist.columns else 0

        return {
            "available":  True,
            "label":      label,
            "price":      round(close, 2),
            "change":     round(chg, 2),
            "change_pct": round(pct, 2),
            "volume":     vol,
            "as_of":      hist.index[-1].strftime("%Y-%m-%d"),
            "sparkline":  spark,
        }
    except Exception:
        return {"available": False, "label": label}


# ── TX futures ───────────────────────────────────────────────────────────────

def _fetch_tx_futures() -> dict:
    """
    Fetch TX (台指期) front-month contract from FinMind.
    Returns daily settlement data; real-time night-session requires a paid feed.
    Falls back to 'unavailable' when FinMind token is absent.
    """
    start = (datetime.datetime.now() - datetime.timedelta(days=10)).strftime("%Y-%m-%d")
    data, status = _finmind_get({
        "dataset":    "TaiwanFuturesDaily",
        "data_id":    "TX",
        "start_date": start,
    })

    if status == "no_token":
        return {"available": False, "label": "台指期 TX", "note": "需設定 FINMIND_TOKEN"}

    if not data or status != "ok":
        return {"available": False, "label": "台指期 TX", "note": "資料取得失敗"}

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])

    # Exclude calendar spread rows (contract_date contains "/", e.g. "202606/202607")
    df = df[~df["contract_date"].astype(str).str.contains("/", regex=False, na=False)]

    if df.empty:
        return {"available": False, "label": "台指期 TX"}

    latest_date = df["date"].max()
    df_latest   = df[df["date"] == latest_date].copy()

    # FinMind splits sessions: "position" = 日盤, "after_market" = 夜盤
    # Prefer night session (after_market) when available — it's the most current
    has_session_col = "trading_session" in df_latest.columns
    df_night = df_latest[df_latest["trading_session"] == "after_market"].copy() if has_session_col else pd.DataFrame()
    df_pos   = df_latest[df_latest["trading_session"] == "position"].copy()     if has_session_col else df_latest.copy()

    # Front-month = highest volume in the chosen session
    def _front_month(frame: pd.DataFrame) -> pd.Series | None:
        if frame.empty:
            return None
        if "volume" in frame.columns:
            frame = frame.sort_values("volume", ascending=False)
        return frame.iloc[0]

    night_row = _front_month(df_night)
    pos_row   = _front_month(df_pos)

    # Use night session if it exists AND has meaningful volume; else fall back to day
    row     = night_row if (night_row is not None and float(night_row.get("volume") or 0) > 0) else pos_row
    session = "夜盤" if (row is not None and night_row is not None and float(night_row.get("volume") or 0) > 0) else "日盤"

    if row is None:
        return {"available": False, "label": "台指期 TX"}

    close = float(row.get("close") or 0)
    open_ = float(row.get("open")  or close)
    high  = float(row.get("max")   or row.get("high") or close)  # FinMind uses "max"/"min"
    low   = float(row.get("min")   or row.get("low")  or close)
    vol   = int(row.get("volume")  or 0)

    # Use FinMind's pre-calculated spread/spread_per — already correct:
    #   spread     = today's close − previous settlement (前日結算價)
    #   spread_per = spread / previous settlement × 100
    chg = float(row.get("spread")     or 0)
    pct = float(row.get("spread_per") or 0)

    # If spread is 0 (e.g. first day of new contract), fall back to open-based delta
    if chg == 0 and close != open_:
        chg = close - open_
        pct = chg / open_ * 100 if open_ else 0.0

    # Sparkline: one price per trading day = highest-volume contract close
    # sort_values volume desc → drop_duplicates date keeps the highest-volume row per day
    df_spark = (
        df.sort_values("volume", ascending=False)
          .drop_duplicates(subset=["date"], keep="first")
          .sort_values("date")
          .tail(20)
    )
    spark = [round(float(v), 0) for v in df_spark["close"].values if v]

    return {
        "available":  True,
        "label":      "台指期 TX",
        "price":      round(close, 0),
        "open":       round(open_, 0),
        "high":       round(high, 0),
        "low":        round(low, 0),
        "change":     round(chg, 0),
        "change_pct": round(pct, 2),
        "volume":     vol,
        "session":    session,
        "as_of":      latest_date.strftime("%Y-%m-%d"),
        "sparkline":  spark,
        "note":       f"{session}結算價（前日結算為基準）",
    }


# ── public entry point ───────────────────────────────────────────────────────

def fetch_market_overview() -> dict:
    """
    Returns:
      {
        "session":  str,          # current Taiwan market session
        "taiex":   {...},         # 加權指數
        "otc":     {...},         # 上櫃指數
        "futures": {...},         # 台指期 TX
        "fetched_at": str,
      }
    """
    return {
        "session":    _tw_session(),
        "taiex":      _fetch_index("^TWII",  "加權指數"),
        "otc":        _fetch_index("^TWOII", "上櫃指數"),
        "futures":    _fetch_tx_futures(),
        "fetched_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
