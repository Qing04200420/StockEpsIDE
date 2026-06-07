import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD
from ta.volatility import BollingerBands


def analyze(price_df: pd.DataFrame, institutional: pd.DataFrame | None = None) -> dict:
    """
    Technical + chip (法人籌碼) analysis.

    Args:
        price_df:      OHLCV DataFrame.
        institutional: optional daily net institutional buy/sell, indexed by date
                       with columns foreign/trust/dealer (net shares). When present,
                       a chip sub-score is folded into the technical score.

    Returns:
      {"score": float 0-100, "details": {indicator: value_str}, "signals": [str]}
    """
    df = price_df.copy()
    close = df["Close"]
    volume = df["Volume"]
    signals = []
    details = {}

    # max_raw grows as optional indicators (KD, chips) become computable, so a
    # missing data source neither helps nor penalises the normalised score.
    raw = 0
    max_raw = 20

    # --- MA trend alignment ---
    ma5  = close.rolling(5).mean()
    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()

    last_close = close.iloc[-1]
    last_ma5   = ma5.iloc[-1]
    last_ma20  = ma20.iloc[-1]
    last_ma60  = ma60.iloc[-1] if len(close) >= 60 else None

    details["MA5"]  = f"{last_ma5:.2f}"
    details["MA20"] = f"{last_ma20:.2f}"
    details["MA60"] = f"{last_ma60:.2f}" if last_ma60 else "N/A"

    ma_score = 0
    if last_ma60 is not None and not np.isnan(last_ma60):
        if last_close > last_ma5 > last_ma20 > last_ma60:
            ma_score = 4
            signals.append("MA 完美多頭排列 (Close>MA5>MA20>MA60)")
        elif last_close > last_ma20 > last_ma60:
            ma_score = 3
        elif last_close > last_ma60:
            ma_score = 2
        elif last_close > last_ma20:
            ma_score = 1
        else:
            signals.append("MA 空頭排列，注意下行風險")
    else:
        # fewer than 60 bars: partial check
        if last_close > last_ma5 > last_ma20:
            ma_score = 3
        elif last_close > last_ma20:
            ma_score = 2
        elif last_close > last_ma5:
            ma_score = 1
    raw += ma_score

    # --- Golden/death cross (MA5 vs MA20, last 10 days) ---
    cross_score = 1
    if len(ma5.dropna()) >= 10 and len(ma20.dropna()) >= 10:
        recent_ma5  = ma5.iloc[-10:]
        recent_ma20 = ma20.iloc[-10:]
        prev_diff = (recent_ma5.iloc[:-1].values - recent_ma20.iloc[:-1].values)
        curr_diff = (recent_ma5.iloc[1:].values  - recent_ma20.iloc[1:].values)
        golden = any((prev_diff[i] < 0) and (curr_diff[i] >= 0) for i in range(len(prev_diff)))
        death  = any((prev_diff[i] > 0) and (curr_diff[i] <= 0) for i in range(len(prev_diff)))
        if golden:
            cross_score = 3
            signals.append("MA5/MA20 黃金交叉（近10日）")
        elif death:
            cross_score = 0
            signals.append("MA5/MA20 死亡交叉（近10日）")
    raw += cross_score
    details["MA交叉"] = "黃金" if cross_score == 3 else ("死亡" if cross_score == 0 else "無")

    # --- RSI ---
    rsi_score = 1
    rsi_val = None
    if len(close) >= 15:
        rsi_series = RSIIndicator(close=close, window=14).rsi()
        rsi_val = rsi_series.iloc[-1]
        details["RSI(14)"] = f"{rsi_val:.1f}"
        if 40 <= rsi_val <= 60:
            rsi_score = 2
        elif 60 < rsi_val <= 70:
            rsi_score = 3
            signals.append(f"RSI {rsi_val:.1f} 強勢上升區間")
        elif rsi_val < 30:
            rsi_score = 3
            signals.append(f"RSI {rsi_val:.1f} 超賣，留意反彈")
        elif rsi_val > 70:
            rsi_score = 1
            signals.append(f"RSI {rsi_val:.1f} 超買，注意回落")
        else:
            rsi_score = 1
    else:
        details["RSI(14)"] = "N/A"
    raw += rsi_score

    # --- KD (Stochastic 9,3,3) — Taiwan's most-watched oscillator ---
    if len(close) >= 12:
        so = StochasticOscillator(
            high=df["High"], low=df["Low"], close=close,
            window=9, smooth_window=3,
        )
        k_series = so.stoch()
        d_series = so.stoch_signal()
        last_k, last_d = k_series.iloc[-1], d_series.iloc[-1]
        prev_k, prev_d = k_series.iloc[-2], d_series.iloc[-2]
        details["KD(9)"] = f"{last_k:.0f}/{last_d:.0f}"

        golden = prev_k <= prev_d and last_k > last_d
        death  = prev_k >= prev_d and last_k < last_d
        if golden and last_k < 30:
            kd_score = 4
            signals.append(f"KD 低檔黃金交叉（K{last_k:.0f}>D，<30 超賣區，反轉訊號）")
        elif golden:
            kd_score = 3
            signals.append("KD 黃金交叉（K 上穿 D）")
        elif last_k < 20:
            kd_score = 3
            signals.append(f"KD 進入超賣區（K {last_k:.0f}），留意反彈")
        elif death and last_k > 70:
            kd_score = 0
            signals.append(f"KD 高檔死亡交叉（K{last_k:.0f}<D，>70 超買區）")
        elif last_k > 80:
            kd_score = 1
            signals.append(f"KD 超買區（K {last_k:.0f}），注意回落")
        elif last_k > last_d:
            kd_score = 2
        else:
            kd_score = 1
        raw += kd_score
        max_raw += 4
    else:
        details["KD(9)"] = "N/A"

    # --- MACD ---
    macd_score = 0
    if len(close) >= 35:
        macd_obj = MACD(close=close)
        macd_line = macd_obj.macd()
        signal_line = macd_obj.macd_signal()
        hist = macd_obj.macd_diff()

        last_macd = macd_line.iloc[-1]
        last_sig  = signal_line.iloc[-1]
        last_hist = hist.iloc[-1]
        prev_hist = hist.iloc[-2]

        details["MACD"] = f"{last_macd:.3f}"
        details["MACD Signal"] = f"{last_sig:.3f}"

        if last_macd > last_sig and last_hist > prev_hist:
            macd_score = 4
            signals.append("MACD 快線上穿慢線且柱狀體放大")
        elif last_macd > last_sig:
            macd_score = 2
        else:
            signals.append("MACD 空頭排列")
    else:
        details["MACD"] = "N/A"
    raw += macd_score

    # --- Bollinger Bands ---
    bb_score = 2
    if len(close) >= 20:
        bb = BollingerBands(close=close, window=20, window_dev=2)
        upper = bb.bollinger_hband().iloc[-1]
        lower = bb.bollinger_lband().iloc[-1]
        mid   = bb.bollinger_mavg().iloc[-1]
        band_width = upper - lower
        pct_from_lower = (last_close - lower) / band_width if band_width > 0 else 0.5

        details["布林上軌"] = f"{upper:.2f}"
        details["布林下軌"] = f"{lower:.2f}"

        if pct_from_lower < 0.15:
            bb_score = 3
            signals.append("收盤價接近布林下軌，超賣訊號")
        elif pct_from_lower > 0.85:
            bb_score = 1
            signals.append("收盤價接近布林上軌，超買訊號")
        else:
            bb_score = 2
    else:
        details["布林"] = "N/A"
    raw += bb_score

    # --- Volume trend ---
    vol_score = 1
    if len(volume) >= 20:
        vol5  = volume.iloc[-5:].mean()
        vol20 = volume.iloc[-20:].mean()
        ratio = vol5 / vol20 if vol20 > 0 else 1.0
        details["量比(5/20日)"] = f"{ratio:.2f}x"
        if ratio >= 1.5:
            vol_score = 3
            signals.append(f"成交量爆量放大（5日均量是20日的 {ratio:.1f}x）")
        elif ratio >= 1.0:
            vol_score = 2
        else:
            vol_score = 1
    else:
        details["量比"] = "N/A"
    raw += vol_score

    # --- 法人籌碼面 (institutional chips) — folded into the technical score ---
    if institutional is not None and not institutional.empty:
        def cum(col: str, days: int) -> float:
            return float(institutional[col].iloc[-days:].sum()) if col in institutional else 0.0

        f5, f20 = cum("foreign", 5), cum("foreign", 20)
        t5, t20 = cum("trust", 5),   cum("trust", 20)
        main5 = f5 + t5

        # display in 張 (1 張 = 1,000 shares)
        details["外資5日"] = f"{f5/1000:+,.0f} 張"
        details["投信5日"] = f"{t5/1000:+,.0f} 張"

        if f5 > 0 and t5 > 0 and f20 > 0 and t20 > 0:
            chip_score = 6
            signals.append("外資+投信近20日同步買超，籌碼面強勢")
        elif f5 > 0 and t5 > 0:
            chip_score = 5
            signals.append("外資與投信近5日同步買超")
        elif f5 < 0 and t5 < 0:
            chip_score = 1
            signals.append("外資與投信近5日同步賣超，籌碼面轉弱")
        elif main5 > 0:
            chip_score = 4
        else:
            chip_score = 2
        raw += chip_score
        max_raw += 6

    score = round((raw / max_raw) * 100, 1)

    # Data currency
    if not price_df.empty:
        last_date = price_df.index[-1]
        details["資料截至"] = pd.to_datetime(last_date).strftime("%Y-%m-%d")

    return {"score": score, "details": details, "signals": signals}
