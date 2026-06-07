import logging
import yfinance as yf
import pandas as pd

logging.getLogger("yfinance").setLevel(logging.CRITICAL)


class DataFetchError(Exception):
    pass


def _ticker_symbol(stock_id: str) -> tuple[str, str]:
    """Return (yfinance_symbol, exchange) — tries .TW first, then .TWO."""
    for suffix, exchange in [(".TW", "TWSE"), (".TWO", "OTC")]:
        symbol = f"{stock_id}{suffix}"
        ticker = yf.Ticker(symbol)
        info = ticker.fast_info
        try:
            if info.last_price and info.last_price > 0:
                return symbol, exchange
        except Exception:
            pass
    raise DataFetchError(f"找不到股票代號 {stock_id}，請確認代號是否正確。")


def fetch_price_history(stock_id: str, period: str = "2y") -> tuple[pd.DataFrame, str, str]:
    """
    Returns (ohlcv_df, yf_symbol, exchange).
    ohlcv_df columns: Open High Low Close Volume (index = Date)
    """
    symbol, exchange = _ticker_symbol(stock_id)
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, auto_adjust=True)
    if df.empty:
        raise DataFetchError(f"無法取得 {symbol} 的歷史價格資料。")
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df[["Open", "High", "Low", "Close", "Volume"]], symbol, exchange
