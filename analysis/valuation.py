import numpy as np
import pandas as pd
from config import SECTOR_PE_BENCHMARKS
from analysis.utils import compute_quarterly_eps, historical_ttm_pe


def _safe_float(val) -> float | None:
    try:
        v = float(val)
        return v if np.isfinite(v) and v > 0 else None
    except (TypeError, ValueError):
        return None


def _historical_pe(price_df: pd.DataFrame, income_quarterly: pd.DataFrame,
                   finmind_eps: pd.DataFrame = None) -> list[float]:
    """Estimate historical trailing P/E (rolling TTM).
    Prefers FinMind (more complete) over yfinance quarterly formula."""
    # Build (date, eps) list — newest-first
    dated_eps = []

    if finmind_eps is not None and not finmind_eps.empty and "date" in finmind_eps.columns:
        for _, row in finmind_eps.iterrows():
            try:
                dated_eps.append((pd.to_datetime(row["date"]), float(row["value"])))
            except Exception:
                pass
        dated_eps.sort(key=lambda x: x[0], reverse=True)  # newest-first
    else:
        eps_vals = compute_quarterly_eps(income_quarterly)
        dates = [pd.to_datetime(c) for c in income_quarterly.columns]
        dated_eps = list(zip(dates, eps_vals))

    return historical_ttm_pe(price_df, dated_eps)


def analyze(price_df: pd.DataFrame, income_quarterly: pd.DataFrame, info: dict,
            finmind_eps: pd.DataFrame = None) -> dict:
    """
    Returns {"score": float 0-100, "details": {label: str}, "signals": [str]}
    """
    signals = []
    details = {}
    raw = 0

    trailing_pe = _safe_float(info.get("trailingPE"))
    forward_pe  = _safe_float(info.get("forwardPE"))
    sector      = info.get("sector", "default") or "default"

    details["目前本益比(P/E)"] = f"{trailing_pe:.1f}" if trailing_pe else "N/A"
    details["遠期P/E"]         = f"{forward_pe:.1f}"  if forward_pe  else "N/A"
    details["產業"]            = sector

    # Determine active P/E: prefer trailing, fall back to forward
    if trailing_pe is not None:
        active_pe       = trailing_pe
        active_pe_label = "P/E"
    elif forward_pe is not None:
        active_pe       = forward_pe
        active_pe_label = "遠期P/E"
        signals.append("無當期本益比，以遠期P/E估算")
    else:
        details["估值分析"] = "無本益比資料"
        return {"score": 50.0, "details": details, "signals": ["本益比資料完全不可用，以中性分數計算"]}

    sector_pe = SECTOR_PE_BENCHMARKS.get(sector, SECTOR_PE_BENCHMARKS["default"])
    details["產業均值P/E"] = f"{sector_pe:.1f}"

    if finmind_eps is None:
        finmind_eps = pd.DataFrame()

    # --- Active P/E vs historical median ---
    hist_pe = _historical_pe(price_df, income_quarterly, finmind_eps)
    if hist_pe:
        median_pe = float(np.median(hist_pe))
        details[f"歷史P/E中位數"] = f"{median_pe:.1f}"
        pct_dev = (active_pe - median_pe) / median_pe

        if pct_dev < -0.20:
            raw += 40
            signals.append(f"{active_pe_label} ({active_pe:.1f}) 低於歷史中位數 {abs(pct_dev)*100:.0f}%，具吸引力")
        elif pct_dev < 0:
            raw += 30
        elif pct_dev < 0.30:
            raw += 20
        else:
            raw += 5
            signals.append(f"{active_pe_label} ({active_pe:.1f}) 高於歷史中位數 {pct_dev*100:.0f}%，估值偏高")
    else:
        details["歷史P/E中位數"] = "N/A"
        raw += 20

    # --- Active P/E vs sector benchmark ---
    sector_diff = (active_pe - sector_pe) / sector_pe

    if sector_diff < -0.30:
        raw += 35
        signals.append(f"{active_pe_label} 低於產業均值 {abs(sector_diff)*100:.0f}%，相對便宜")
    elif sector_diff < -0.10:
        raw += 25
    elif abs(sector_diff) <= 0.10:
        raw += 15
    else:
        raw += 5
        signals.append(f"{active_pe_label} 高於產業均值 {sector_diff*100:.0f}%，留意估值溢價")

    # --- Forward P/E vs trailing P/E (only meaningful when both exist) ---
    if trailing_pe is not None and forward_pe is not None:
        ratio = forward_pe / trailing_pe
        if ratio < 0.95:
            raw += 25
            signals.append("遠期P/E < 當前P/E，市場預期盈利成長")
        elif ratio < 1.05:
            raw += 15
        else:
            raw += 5
            signals.append("遠期P/E > 當前P/E，市場預期盈利下滑")
    elif forward_pe is None and trailing_pe is not None:
        raw += 15  # neutral when no forward estimate

    score = round(min(raw, 100), 1)

    # Data currency — prefer FinMind date when available
    date_str = ""
    if not finmind_eps.empty and "date" in finmind_eps.columns:
        try:
            date_str = pd.to_datetime(finmind_eps["date"].max()).strftime("%Y-%m-%d")
        except Exception:
            pass
    if not date_str and not income_quarterly.empty:
        try:
            date_str = pd.to_datetime(income_quarterly.columns[0]).strftime("%Y-%m-%d")
        except Exception:
            pass
    if date_str:
        details["季報截至"] = date_str

    return {"score": score, "details": details, "signals": signals}
