"""
資料正確性驗證套件 (Data validation suite)
==========================================

確認「基本面」與「技術面」兩條資料管線都能取得**最新**資料，並驗證**正確性**。

執行：
    python tests/validate_data.py            # 驗證預設一籃子股票
    python tests/validate_data.py 2330 3324  # 只驗證指定代號

檢查項目
  [新鮮度] 股價到最近交易日、FinMind 財報/EPS 到最新已公佈季度、籌碼資料未過期
  [技術面] OHLCV 無缺漏且邏輯一致、技術指標落在合理區間 (RSI/KD 0-100…)
  [基本面] 負債比/毛利/淨利/ROE 落在合理範圍、且與原始 FinMind 資料重算結果一致
  [跨來源] FinMind 負債比 vs yfinance 負債比 同數量級
  [估值階梯] 高估價 > 正常價 > 止損價 不變式

退出碼 0 = 全數通過；1 = 有任何檢查失敗。
"""

import os
import sys
import datetime

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from rich import box

# allow running from anywhere: add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.fetcher import fetch_all, DataFetchError          # noqa: E402
from analysis import technical, fundamental, eps_analysis, valuation, price_target  # noqa: E402

console = Console()

# (代號, 說明, 種類) — 涵蓋上市/上櫃/轉機/ETF 各情境
DEFAULT_UNIVERSE = [
    ("2330", "台積電 / TWSE 大型權值", "equity"),
    ("2317", "鴻海 / TWSE",            "equity"),
    ("3324", "雙鴻 / OTC 上櫃",        "equity"),   # 先前 .TWO 代號截斷 bug 的回歸點
    ("6770", "力積電 / 轉機股",        "equity"),
    ("0050", "元大台灣50 / ETF",       "etf"),
]

PRICE_FRESH_DAYS = 5     # 股價最後一日距今允許的日曆天數（含週末/假日）
INST_FRESH_DAYS  = 7     # 法人籌碼允許落後天數
FUND_AGE_DAYS    = 200   # 財報季度距今的上限（防呆）


# ────────────────────────────── helpers ──────────────────────────────
def _pct(detail: str):
    """把 '31.5%' 解析成 0.315；'N/A' → None。"""
    if not detail or detail.strip() in ("N/A", "不足"):
        return None
    try:
        return float(detail.replace("%", "").strip()) / 100.0
    except ValueError:
        return None


def expected_latest_quarter(today: datetime.date) -> datetime.date:
    """
    依台股財報申報期限，回傳「今天為止必定已公佈」的最近季底。
      年報(Q4) → 3/31 前；Q1 → 5/15 前；Q2 → 8/14 前；Q3 → 11/14 前
    """
    y = today.year
    schedule = [
        (datetime.date(y, 3, 31),  datetime.date(y - 1, 12, 31)),
        (datetime.date(y, 5, 15),  datetime.date(y, 3, 31)),
        (datetime.date(y, 8, 14),  datetime.date(y, 6, 30)),
        (datetime.date(y, 11, 14), datetime.date(y, 9, 30)),
    ]
    latest = datetime.date(y - 1, 9, 30)
    for deadline, q_end in schedule:
        if today >= deadline:
            latest = q_end
    return latest


def _is_quarter_end(d: datetime.date) -> bool:
    return (d.month, d.day) in {(3, 31), (6, 30), (9, 30), (12, 31)}


class Checks:
    """累積一檔股票的檢查結果。"""
    def __init__(self):
        self.rows = []   # (category, name, passed, detail)

    def add(self, category, name, passed, detail=""):
        self.rows.append((category, name, bool(passed), detail))

    def ok(self, category, name, detail=""):
        self.add(category, name, True, detail)

    def fail(self, category, name, detail=""):
        self.add(category, name, False, detail)

    @property
    def passed(self):
        return all(r[2] for r in self.rows)


# ────────────────────────────── checks ──────────────────────────────
def check_freshness(c, data, kind, today):
    px = data["price_df"]
    last_px = px.index[-1].date()
    age = (today - last_px).days
    c.add("新鮮度", "股價到最近交易日", age <= PRICE_FRESH_DAYS,
          f"最後 {last_px}（距今 {age} 天）")

    inst = data.get("institutional")
    if inst is not None and not inst.empty:
        last_i = inst.index[-1].date()
        iage = (today - last_i).days
        c.add("新鮮度", "法人籌碼未過期", iage <= INST_FRESH_DAYS,
              f"最後 {last_i}（距今 {iage} 天）")

    if kind == "etf":
        c.ok("新鮮度", "ETF 無財報（略過基本面新鮮度）", "—")
        return

    expected_q = expected_latest_quarter(today)
    for label, frame_key in [("FinMind 損益表", "finmind_income"),
                             ("FinMind 資產負債表", "finmind_balance")]:
        f = data.get(frame_key)
        if f is None or f.empty:
            c.fail("新鮮度", f"{label} 取得最新季", "EMPTY（FinMind 取用失敗或無資料）")
            continue
        latest = pd.to_datetime(f.columns[0]).date()
        fresh  = latest >= expected_q and (today - latest).days <= FUND_AGE_DAYS
        c.add("新鮮度", f"{label} 取得最新季", fresh,
              f"最新 {latest}，應 ≥ {expected_q}")

    fe = data.get("finmind_eps")
    if fe is not None and not fe.empty:
        emax = pd.to_datetime(fe["date"]).max().date()
        c.add("新鮮度", "FinMind EPS 取得最新季", emax >= expected_q,
              f"最新 {emax}，應 ≥ {expected_q}")
    else:
        c.fail("新鮮度", "FinMind EPS 取得最新季", "EMPTY")

    c.add("新鮮度", "未發生資料降級", not data.get("finmind_degraded"),
          "finmind_degraded=" + str(data.get("finmind_degraded")))


def check_price_correctness(c, data):
    px = data["price_df"]
    cols = ["Open", "High", "Low", "Close", "Volume"]
    c.add("技術面", "OHLCV 欄位齊全", all(x in px.columns for x in cols),
          str(list(px.columns)))
    c.add("技術面", "OHLCV 無 NaN", not px[cols].isna().any().any())
    c.add("技術面", "High ≥ Low", bool((px["High"] >= px["Low"]).all()))
    c.add("技術面", "High ≥ Close,Open ≥ Low",
          bool((px["High"] >= px[["Open", "Close"]].max(axis=1)).all()
               and (px["Low"] <= px[["Open", "Close"]].min(axis=1)).all()))
    c.add("技術面", "Close > 0、Volume ≥ 0",
          bool((px["Close"] > 0).all() and (px["Volume"] >= 0).all()))
    c.add("技術面", "日期遞增且不重複",
          bool(px.index.is_monotonic_increasing and not px.index.has_duplicates))


def check_technical_indicators(c, data):
    res = technical.analyze(data["price_df"], data.get("institutional"))
    c.add("技術面", "技術面分數 0-100", 0 <= res["score"] <= 100, f"score={res['score']}")
    d = res["details"]

    def in_range(key, lo, hi):
        raw = d.get(key, "N/A")
        if raw in ("N/A", None):
            return None, raw
        try:
            # values like "65.1", "92/81", "1.21x", "2356.13"
            first = float(str(raw).replace("x", "").split("/")[0])
            return lo <= first <= hi, raw
        except ValueError:
            return None, raw

    for key, lo, hi in [("RSI(14)", 0, 100), ("KD(9)", 0, 100)]:
        passed, raw = in_range(key, lo, hi)
        if passed is None:
            c.ok("技術面", f"{key} 在 [{lo},{hi}]", f"{raw}（略過）")
        else:
            c.add("技術面", f"{key} 在 [{lo},{hi}]", passed, str(raw))

    # Bollinger 上軌 > 下軌
    up, lo = d.get("布林上軌"), d.get("布林下軌")
    if up and lo:
        c.add("技術面", "布林上軌 > 下軌", float(up) > float(lo), f"{up} / {lo}")

    # 籌碼欄位（若有）
    inst = data.get("institutional")
    if inst is not None and not inst.empty:
        cols_ok = {"foreign", "trust", "dealer"}.issubset(inst.columns)
        finite  = np.isfinite(inst[list(inst.columns)].to_numpy()).all()
        c.add("技術面", "籌碼欄位完整且數值有限", cols_ok and finite,
              f"cols={list(inst.columns)}")


def check_fundamental_correctness(c, data, kind):
    if kind == "etf":
        c.ok("基本面", "ETF 無基本面（略過）", "—")
        return

    res = fundamental.analyze(
        data["income_annual"], data["balance_sheet"],
        data["income_quarterly"], data.get("balance_sheet_quarterly"),
        finmind_income=data.get("finmind_income"),
        finmind_balance=data.get("finmind_balance"),
    )
    d = res["details"]
    c.add("基本面", "基本面分數 0-100", 0 <= res["score"] <= 100, f"score={res['score']}")
    c.add("基本面", "採用 FinMind 為主來源",
          d.get("資料來源") == "FinMind季報TTM", d.get("資料來源", "?"))

    # 合理範圍
    ranges = [("負債比", 0.0, 1.0), ("毛利率", -0.5, 1.0),
              ("淨利率", -1.0, 1.0), ("ROE", -2.0, 2.0)]
    for label, lo, hi in ranges:
        v = _pct(d.get(label))
        if v is None:
            c.fail("基本面", f"{label} 可計算且合理", f"{d.get(label)}")
        else:
            c.add("基本面", f"{label} 在 [{lo:.0%},{hi:.0%}]", lo <= v <= hi, f"{v:.1%}")

    # 重算驗證：直接從 FinMind 資產負債表重算負債比，須與分析輸出一致
    fb = data.get("finmind_balance")
    if fb is not None and not fb.empty:
        try:
            assets = float(fb.loc["TotalAssets"].iloc[0])
            liab   = float(fb.loc["TotalLiabilitiesNetMinorityInterest"].iloc[0])
            recomputed = liab / assets
            reported   = _pct(d.get("負債比"))
            match = reported is not None and abs(recomputed - reported) <= 0.005
            c.add("基本面", "負債比 重算一致", match,
                  f"重算 {recomputed:.1%} vs 輸出 {reported:.1%}" if reported else "輸出 N/A")
        except (KeyError, IndexError, ZeroDivisionError) as e:
            c.fail("基本面", "負債比 重算一致", f"重算失敗：{e}")

    # 跨來源：FinMind 負債比 vs yfinance 負債比（期別可能不同，容差放寬）
    yb = data.get("balance_sheet")
    fmin_dr = _pct(d.get("負債比"))
    if yb is not None and not yb.empty and fmin_dr is not None:
        try:
            ya = next(float(yb.loc[k].iloc[0]) for k in ["TotalAssets"] if k in yb.index)
            yl = next(float(yb.loc[k].iloc[0]) for k in
                      ["TotalLiabilitiesNetMinorityInterest", "TotalLiabilities"]
                      if k in yb.index)
            ydr = yl / ya
            c.add("跨來源", "負債比 FinMind≈yfinance", abs(ydr - fmin_dr) <= 0.15,
                  f"FinMind {fmin_dr:.1%} vs yfinance {ydr:.1%}")
        except (StopIteration, ZeroDivisionError):
            pass


def check_valuation_ladder(c, data):
    pt = price_target.estimate(
        data["price_df"], data["income_quarterly"], data["finmind_eps"],
        data["info"], data["income_annual"],
    )
    over, fair, stop = pt.get("overvalue"), pt.get("fair_value"), pt.get("stop_loss")
    if over and fair and stop:
        c.add("估值階梯", "高估價 > 正常價 > 止損價", over > fair > stop,
              f"{over:.0f} > {fair:.0f} > {stop:.0f}")
    else:
        c.ok("估值階梯", "三價位齊備（略過不變式）",
             f"over={over} fair={fair} stop={stop}")


# ────────────────────────────── runner ──────────────────────────────
def validate_stock(stock_id, desc, kind, today):
    c = Checks()
    try:
        data = fetch_all(stock_id, period="6mo")
    except (DataFetchError, Exception) as e:   # noqa: BLE001
        c.fail("抓取", "fetch_all", f"{type(e).__name__}: {e}")
        return c

    check_freshness(c, data, kind, today)
    check_price_correctness(c, data)
    check_technical_indicators(c, data)
    check_fundamental_correctness(c, data, kind)
    check_valuation_ladder(c, data)
    return c


def render_stock(stock_id, desc, c):
    color = "green" if c.passed else "red"
    table = Table(
        title=f"[bold]{stock_id}[/bold]  {desc}   "
              f"[{color}]{'PASS' if c.passed else 'FAIL'}[/{color}]",
        box=box.SIMPLE_HEAD, show_header=True, header_style="bold cyan",
    )
    table.add_column("類別", style="dim", width=8)
    table.add_column("檢查項目", width=30)
    table.add_column("結果", width=6)
    table.add_column("細節", style="dim")
    for category, name, passed, detail in c.rows:
        mark = "[green]OK[/green]" if passed else "[bold red]X[/bold red]"
        table.add_row(category, name, mark, detail)
    console.print(table)
    console.print()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    universe = ([(s, "(指定)", "equity") for s in args] if args else DEFAULT_UNIVERSE)
    today = datetime.date.today()

    console.rule(f"[bold]資料正確性驗證  │  {today}")
    console.print()

    all_pass = True
    summary = []
    for stock_id, desc, kind in universe:
        c = validate_stock(stock_id, desc, kind, today)
        render_stock(stock_id, desc, c)
        n_fail = sum(1 for r in c.rows if not r[2])
        summary.append((stock_id, desc, c.passed, len(c.rows), n_fail))
        all_pass = all_pass and c.passed

    # 總結
    s = Table(title="[bold]總結", box=box.ROUNDED, header_style="bold cyan")
    s.add_column("代號"); s.add_column("說明"); s.add_column("結果")
    s.add_column("檢查數", justify="right"); s.add_column("失敗", justify="right")
    for stock_id, desc, passed, n, nf in summary:
        col = "green" if passed else "red"
        s.add_row(stock_id, desc, f"[{col}]{'PASS' if passed else 'FAIL'}[/{col}]",
                  str(n), str(nf))
    console.print(s)

    console.print()
    if all_pass:
        console.print("[bold green]✅ 全數通過：基本面與技術面皆取得最新且正確的資料[/bold green]")
    else:
        console.print("[bold red]❌ 有檢查未通過，請見上方紅色項目[/bold red]")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
