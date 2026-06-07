from config import DEFAULT_PERIOD
from data.price_data import fetch_price_history, DataFetchError
from data.fundamental_data import fetch_financials


def fetch_all(stock_id: str, period: str = DEFAULT_PERIOD) -> dict:
    """
    Unified entry point. Returns:
      {
        "stock_id": str,
        "symbol": str,          # e.g. "2330.TW"
        "exchange": str,        # "TWSE" or "OTC"
        "price_df": DataFrame,
        "info": dict,
        "income_annual": DataFrame,
        "income_quarterly": DataFrame,
        "balance_sheet": DataFrame,
        "finmind_eps": DataFrame,
        "finmind_income": DataFrame,     # FinMind quarterly income (primary fundamentals)
        "finmind_balance": DataFrame,    # FinMind quarterly balance sheet
        "institutional": DataFrame,      # daily net 外資/投信/自營商 buy-sell (法人籌碼)
      }
    Raises DataFetchError if the ticker cannot be resolved.
    """
    price_df, symbol, exchange = fetch_price_history(stock_id, period)
    fundamentals = fetch_financials(symbol)

    return {
        "stock_id": stock_id,
        "symbol": symbol,
        "exchange": exchange,
        "price_df": price_df,
        **fundamentals,
    }


__all__ = ["fetch_all", "DataFetchError"]
