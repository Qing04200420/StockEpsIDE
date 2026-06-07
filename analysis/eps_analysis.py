import numpy as np
import pandas as pd
from analysis.utils import compute_quarterly_eps


def _safe_float(val) -> float | None:
    try:
        v = float(val)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _extract_eps_from_finmind(finmind_eps: pd.DataFrame) -> list[float]:
    if finmind_eps.empty:
        return []
    # FinMind is oldest-first; take last 8 then reverse to newest-first
    # so it matches the yfinance convention used throughout eps_analysis
    vals = finmind_eps["value"].dropna().tolist()
    return list(reversed(vals[-8:]))


def analyze(income_quarterly: pd.DataFrame, finmind_eps: pd.DataFrame) -> dict:
    """
    Returns {"score": float 0-100, "details": {label: str}, "signals": [str]}
    """
    signals = []
    details = {}
    raw = 0

    # Prefer FinMind data; fall back to formula-calculated EPS
    eps_vals = _extract_eps_from_finmind(finmind_eps)
    source = "FinMind"
    if len(eps_vals) < 4:
        eps_vals = compute_quarterly_eps(income_quarterly)
        source = "公式計算"

    if len(eps_vals) < 2:
        details["EPS資料"] = "不足"
        return {"score": 50.0, "details": details, "signals": ["EPS 資料不足，以中性分數計算"]}

    details["EPS資料來源"] = source
    details["近期EPS(季)"] = ", ".join(f"{v:.2f}" for v in eps_vals[:4])

    # --- 4Q linear trend ---
    # eps_vals is newest-first; reverse so index 0 = oldest for correct slope direction
    recent4 = list(reversed(eps_vals[:4]))
    x = np.arange(len(recent4))
    slope = np.polyfit(x, recent4, 1)[0]
    all_positive = all(v > 0 for v in recent4)
    details["EPS趨勢斜率"] = f"{slope:.3f}"

    if slope > 0 and all_positive:
        raw += 30
        signals.append("近4季 EPS 逐季成長且全為正值")
    elif slope > 0:
        raw += 20
    elif abs(slope) < 0.05:
        raw += 10
    else:
        raw += 0
        signals.append("近4季 EPS 呈下降趨勢")

    # --- YoY EPS growth (annual sum of 4Q) ---
    if len(eps_vals) >= 5:
        latest_annual = sum(eps_vals[:4])
        # use whatever prior quarters are available (up to 4)
        prior_count = min(4, len(eps_vals) - 4)
        prior_annual = sum(eps_vals[4:4+prior_count]) * (4 / prior_count) if prior_count > 0 else 0
        details["年化EPS(近4Q)"] = f"{latest_annual:.2f}"
        if len(eps_vals) >= 8:
            details["年化EPS(前4Q)"] = f"{prior_annual:.2f}"
        if prior_annual != 0:
            yoy = (latest_annual - prior_annual) / abs(prior_annual)
            details["EPS YoY"] = f"{yoy*100:.1f}%"
            if yoy > 0.30:
                raw += 40
                signals.append(f"EPS 年增 {yoy*100:.1f}%，盈利能力大幅提升")
            elif yoy > 0.15:
                raw += 30
            elif yoy > 0:
                raw += 20
            else:
                raw += 5
                signals.append(f"EPS 年減 {yoy*100:.1f}%")
        else:
            raw += 20
    else:
        details["EPS YoY"] = "N/A"
        raw += 20

    # --- EPS stability (Coefficient of Variation) ---
    if len(eps_vals) >= 4:
        mean_eps = np.mean(recent4)
        std_eps  = np.std(recent4)
        cov = std_eps / abs(mean_eps) if mean_eps != 0 else 1.0
        details["EPS穩定性(CoV)"] = f"{cov:.2f}"
        if cov < 0.15:
            raw += 30
            signals.append("EPS 穩定性高（CoV < 0.15）")
        elif cov < 0.30:
            raw += 20
        elif cov < 0.50:
            raw += 10
        else:
            raw += 0
            signals.append("EPS 波動較大，盈利穩定性偏低")

    score = round(min(raw, 100), 1)

    # Data currency — prefer FinMind date when it's the source
    date_str = ""
    if source == "FinMind" and not finmind_eps.empty and "date" in finmind_eps.columns:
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
