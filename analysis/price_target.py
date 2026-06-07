import numpy as np
import pandas as pd
from config import SECTOR_PE_BENCHMARKS
from analysis.utils import compute_quarterly_eps, historical_ttm_pe

# Weight given to forward EPS when blending with trailing EPS for 正常價.
# 0 = pure trailing, 1 = pure forward. 0.5 lifts growth names out of a false
# "高估" while only half-trusting a noisy analyst forward.
FORWARD_BLEND_WEIGHT = 0.5


def _safe_float(val) -> float | None:
    try:
        v = float(val)
        return v if np.isfinite(v) and v > 0 else None
    except (TypeError, ValueError):
        return None


def _annual_eps(
    income_quarterly: pd.DataFrame,
    finmind_eps: pd.DataFrame,
    income_annual: pd.DataFrame,
    info: dict,
) -> tuple[float | None, str]:
    """
    Obtain annual EPS using: (稅後淨利 - 特別股股利) / 流通在外普通股股數
    Falls back through multiple sources if primary is unavailable.
    """
    # 1. FinMind (oldest-first quarterly EPS)
    if not finmind_eps.empty and "value" in finmind_eps.columns:
        vals = finmind_eps["value"].dropna().tolist()
        vals = [v for v in vals if np.isfinite(v)]
        if len(vals) >= 4:
            return sum(vals[-4:]), "FinMind"

    # 2. Formula: NetIncomeCommonStockholders / BasicAverageShares (quarterly)
    eps_vals = compute_quarterly_eps(income_quarterly)
    if len(eps_vals) >= 4:
        return sum(eps_vals[:4]), "公式計算(季報)"

    # 3. yfinance info.trailingEps (TTM, pre-calculated)
    try:
        trailing = float(info.get("trailingEps") or 0)
        if np.isfinite(trailing) and trailing > 0:
            return trailing, "trailingEps"
    except (TypeError, ValueError):
        pass

    # 4. Annual income statement — use the MOST RECENT year's pre-calculated EPS.
    #    Only look at the 2 newest columns to avoid using peak-cycle profits from
    #    years ago when the company has been losing money recently.
    #    DO NOT call compute_quarterly_eps() here: yfinance annual statements
    #    sometimes report BasicAverageShares in thousands while NetIncome is in
    #    absolute NT$, producing wildly incorrect EPS values.
    if not income_annual.empty:
        for label in ["BasicEPS", "DilutedEPS"]:
            if label in income_annual.index:
                recent_vals = income_annual.loc[label].values[:2]  # at most 2 recent years
                for v in recent_vals:
                    eps = _safe_float(v)
                    if eps is not None and eps > 0:
                        return eps, "yfinance 年報EPS"

    return None, ""


def _historical_pe_stats(
    price_df: pd.DataFrame, income_quarterly: pd.DataFrame
) -> tuple[float | None, float | None]:
    """Return (median_pe, p75_pe) using rolling-TTM formula-calculated EPS."""
    eps_vals = compute_quarterly_eps(income_quarterly)
    if not eps_vals:
        return None, None

    dates = [pd.to_datetime(c) for c in income_quarterly.columns]
    dated_eps = list(zip(dates, eps_vals))  # newest-first
    pe_list = historical_ttm_pe(price_df, dated_eps)

    if not pe_list:
        return None, None
    return float(np.median(pe_list)), float(np.percentile(pe_list, 75))


def _etf_price_targets(price_df: pd.DataFrame) -> dict:
    """For ETFs with no EPS, derive price levels from 52-week price range."""
    close = price_df["Close"]
    year_data = close.iloc[-252:] if len(close) >= 252 else close

    high52  = float(year_data.max())
    low52   = float(year_data.min())
    avg52   = float(year_data.mean())

    # stop anchored below 52週均價 (正常價), optionally tightened by an MA support
    # that is itself below the average — keeps 52週高點 > 52週均價 > 止損價.
    stop_loss, stop_basis = round(avg52 * 0.8, 0), "52週均價 × 80%"
    ma_supports = []
    if len(close) >= 60:
        ma60 = float(close.rolling(60).mean().iloc[-1])
        if np.isfinite(ma60) and ma60 > 0:
            ma_supports.append((round(ma60, 0), "MA60"))
    if len(close) >= 20:
        ma20 = float(close.rolling(20).mean().iloc[-1])
        if np.isfinite(ma20) and ma20 > 0:
            ma_supports.append((round(ma20 * 0.95, 0), "MA20 × 95%"))
    below_avg = [(v, b) for v, b in ma_supports if stop_loss < v < avg52]
    if below_avg:
        stop_loss, stop_basis = max(below_avg, key=lambda x: x[0])

    current = float(close.iloc[-1])

    if current >= high52 * 0.95:
        status, color = "近52週高點 ⚠", "bold red"
    elif current >= avg52 * 1.05:
        status, color = "偏高", "red"
    elif current >= avg52 * 0.95:
        status, color = "合理", "green"
    elif current >= stop_loss if stop_loss else False:
        status, color = "偏低 (買點)", "bold green"
    else:
        status, color = "跌破止損 ⚠", "bold red"

    return {
        "annual_eps":         None,
        "fair_value":         round(avg52, 0),
        "overvalue":          round(high52, 0),
        "stop_loss":          stop_loss,
        "stop_loss_basis":    stop_basis,
        "fair_pe":            None,
        "fair_pe_source":     "52週均價",
        "overvalue_source":   "52週高點",
        "fair_value_label":   "52週均價",
        "overvalue_label":    "52週高點",
        "current_price":      current,
        "price_status":       status,
        "price_status_color": color,
        "is_etf":             True,
    }


def estimate(
    price_df: pd.DataFrame,
    income_quarterly: pd.DataFrame,
    finmind_eps: pd.DataFrame,
    info: dict,
    income_annual: pd.DataFrame | None = None,
    override_eps: float | None = None,
    override_pe: float | None = None,
) -> dict:
    """
    Returns a dict with keys:
      annual_eps, fair_value, overvalue, stop_loss, stop_loss_basis,
      fair_pe, fair_pe_source, current_price, price_status, price_status_color,
      fair_value_label, overvalue_label, is_etf
    """
    if income_annual is None:
        income_annual = pd.DataFrame()

    current_price = float(price_df["Close"].iloc[-1]) if not price_df.empty else 0.0
    quote_type = info.get("quoteType", "")

    # ETFs and funds: use price-based levels
    if quote_type in ("ETF", "MUTUALFUND") or (
        income_quarterly.empty and income_annual.empty and info.get("trailingEps") is None
    ):
        return _etf_price_targets(price_df)

    sector    = info.get("sector", "default") or "default"
    sector_pe = SECTOR_PE_BENCHMARKS.get(sector, SECTOR_PE_BENCHMARKS["default"])

    # Manual override has highest priority
    if override_eps is not None:
        annual_eps = float(override_eps)
        eps_source = "手動輸入 (--eps)"
    else:
        annual_eps, eps_source = _annual_eps(income_quarterly, finmind_eps, income_annual, info)

    # Attach data coverage period so renderer can display it
    data_as_of = ""
    if not income_quarterly.empty:
        try:
            latest_col = pd.to_datetime(income_quarterly.columns[0])
            data_as_of = latest_col.strftime("%Y-%m")
        except Exception:
            pass

    # --- Forward EPS (前瞻) blended into the valuation basis ---
    # Pure trailing EPS structurally UNDER-values growth names (the market prices
    # forward earnings), so the P/E ladder flags fast growers as "高估" even when
    # they are reasonably priced on forward estimates. To fix this we fold forward
    # EPS into the basis used for 正常價:
    #   • losses / barely-positive turnaround (TTM≤0 or TTM P/E>45) → forward ONLY
    #   • otherwise → BLEND  annual = (1-w)·TTM + w·forward
    # The blend lifts growers out of a false "高估" yet only takes HALF the weight,
    # so a noisy/over-optimistic forward (e.g. yfinance overstates 2330) is
    # moderated rather than trusted wholesale. For stable names forward≈TTM so the
    # blend is a no-op. Manual --eps always bypasses this.
    forward_eps = _safe_float(info.get("forwardEps"))
    ttm_eps      = annual_eps          # trailing-based figure (may be None/≤0)
    used_forward = False
    blend_eps    = None                # (ttm, forward) when a blend is applied
    if override_eps is None and forward_eps is not None:
        ttm_pe = (current_price / ttm_eps) if (ttm_eps and ttm_eps > 0) else None
        if ttm_eps is None or ttm_eps <= 0 or (ttm_pe is not None and ttm_pe > 45):
            annual_eps   = forward_eps
            eps_source   = "前瞻EPS (forwardEps)"
            used_forward = True
        else:
            w = FORWARD_BLEND_WEIGHT
            annual_eps   = round(ttm_eps * (1 - w) + forward_eps * w, 2)
            eps_source   = "TTM×前瞻 混合"
            used_forward = True
            blend_eps    = (ttm_eps, forward_eps)

    # EPS ≤ 0 means P/E-based targets are meaningless (negative price)
    # Fall back to price-based levels and show the reason
    if annual_eps is None or annual_eps <= 0:
        result = _etf_price_targets(price_df)
        result["annual_eps"]   = annual_eps
        result["eps_source"]   = eps_source
        result["data_as_of"]   = data_as_of
        result["is_etf"]       = False
        result["fair_pe_source"] = (
            f"EPS 為負 ({annual_eps:.2f})，改以技術面估算" if annual_eps is not None
            else "EPS 資料不足，改以技術面估算"
        )
        return result

    # --- Fair P/E ---
    median_pe, p75_pe = _historical_pe_stats(price_df, income_quarterly)

    if median_pe is not None:
        fair_pe       = median_pe
        fair_pe_src   = "歷史中位數"
        over_pe       = max(p75_pe, median_pe * 1.2) if p75_pe is not None else median_pe * 1.3
    else:
        fair_pe     = sector_pe
        fair_pe_src = "產業均值"
        over_pe     = sector_pe * 1.3

    # Manual P/E override (--pe) takes precedence over historical/sector.
    if override_pe is not None and override_pe > 0:
        fair_pe     = float(override_pe)
        fair_pe_src = "手動輸入 (--pe)"
        over_pe     = fair_pe * 1.3

    # --- Price targets ---
    fair_value = round(annual_eps * fair_pe, 0) if annual_eps else None
    overvalue  = round(annual_eps * over_pe, 0) if annual_eps else None

    # --- Stop loss ---
    # Hard invariant: 高估價 > 正常價 > 止損價. The stop is anchored to a
    # fundamental floor (正常價 × 0.8) so it ALWAYS sits below 正常價. A moving-
    # average support may only TIGHTEN it (raise it) when that MA is itself below
    # 正常價 — i.e. a nearer support that still respects the ladder. When the price
    # is extended far above fair value the MAs lie above 正常價 and are ignored.
    close = price_df["Close"]
    stop_loss  = round(fair_value * 0.8, 0)
    stop_basis = "正常價 × 80%"

    ma_supports = []
    if len(close) >= 60:
        ma60 = float(close.rolling(60).mean().iloc[-1])
        if np.isfinite(ma60) and ma60 > 0:
            ma_supports.append((round(ma60, 0), "MA60"))
    if len(close) >= 20:
        ma20 = float(close.rolling(20).mean().iloc[-1])
        if np.isfinite(ma20) and ma20 > 0:
            ma_supports.append((round(ma20 * 0.95, 0), "MA20 × 95%"))
    below_fair = [(v, b) for v, b in ma_supports if stop_loss < v < fair_value]
    if below_fair:
        stop_loss, stop_basis = max(below_fair, key=lambda x: x[0])

    # --- Price status ---
    if fair_value and overvalue and stop_loss:
        if current_price >= overvalue:
            status, color = "高估 ⚠", "bold red"
        elif current_price >= fair_value * 1.05:
            status, color = "偏高", "red"
        elif current_price >= fair_value * 0.95:
            status, color = "合理", "green"
        elif current_price >= stop_loss:
            status, color = "偏低 (買點)", "bold green"
        else:
            status, color = "跌破止損 ⚠", "bold red"
    elif fair_value:
        if current_price >= fair_value * 1.1:
            status, color = "偏高", "red"
        elif current_price >= fair_value * 0.9:
            status, color = "合理", "green"
        else:
            status, color = "偏低", "bold green"
    else:
        status, color = "資料不足，無法估算", "dim"

    # forward-EPS reference (always surfaced when available, even if TTM is primary)
    forward_fair = round(forward_eps * fair_pe, 0) if forward_eps is not None else None

    # Divergence protection: if price is STILL far above the overvalue line even
    # after blending forward EPS, the P/E ladder simply doesn't capture how the
    # market is valuing this name (often a single-quarter / stale EPS, or a story
    # stock). Don't assert "高估" with false confidence — flag it.
    valuation_warning = ""
    if overvalue and current_price > overvalue * 1.3:
        valuation_warning = (
            "現價遠高於高估價，P/E 估值恐不適用（EPS 可能為單季或過時），建議改參考前瞻或技術面"
        )

    return {
        "annual_eps":         annual_eps,
        "eps_source":         eps_source,
        "blend_eps":          blend_eps,
        "valuation_warning":  valuation_warning,
        "data_as_of":         data_as_of,
        "fair_value":         fair_value,
        "overvalue":          overvalue,
        "stop_loss":          stop_loss,
        "stop_loss_basis":    stop_basis,
        "fair_pe":            fair_pe,
        "fair_pe_source":     fair_pe_src,
        "fair_value_label":   "正常價",
        "overvalue_label":    "高估價",
        "current_price":      current_price,
        "price_status":       status,
        "price_status_color": color,
        "is_etf":             False,
        "forward_eps":        forward_eps,
        "ttm_eps":            ttm_eps,
        "used_forward":       used_forward,
        "forward_fair":       forward_fair,
    }
