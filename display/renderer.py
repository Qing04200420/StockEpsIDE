from datetime import datetime
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from rich import box

console = Console(legacy_windows=False)

CATEGORY_NAMES = {
    "technical":   "技術面",
    "fundamental": "基本面",
    "eps":         "每股盈餘(EPS)",
    "valuation":   "本益比/估值",
}


def _bar(score: float, width: int = 10) -> str:
    filled = round(score / 100 * width)
    filled = max(0, min(width, filled))
    return "█" * filled + "░" * (width - filled)


def _score_color(score: float) -> str:
    if score >= 75:
        return "bold green"
    if score >= 60:
        return "green"
    if score >= 45:
        return "yellow"
    if score >= 30:
        return "red"
    return "bold red"


def _category_table(name: str, result: dict) -> Table:
    score = result["score"]
    color = _score_color(score)

    table = Table(
        title=f"[bold]{name}[/bold]  [{color}]{score:.0f}/100[/{color}]",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold cyan",
        min_width=36,
        expand=False,
    )
    table.add_column("指標", style="dim", width=18)
    table.add_column("數值", justify="right", width=14)

    for k, v in result.get("details", {}).items():
        table.add_row(k, str(v))

    return table


def _signals_panel(result: dict, name: str) -> str | None:
    sigs = result.get("signals", [])
    if not sigs:
        return None
    lines = "\n".join(f"  • {s}" for s in sigs)
    return f"[bold]{name}訊號：[/bold]\n{lines}"


def _price_target_panel(pt: dict, last_close: float) -> None:
    """Render the 預估價位 panel."""
    def fmt(v) -> str:
        return f"NT${v:,.0f}" if v is not None else "N/A"

    fair       = pt.get("fair_value")
    over       = pt.get("overvalue")
    stop       = pt.get("stop_loss")
    status     = pt.get("price_status", "")
    color      = pt.get("price_status_color", "white")
    eps        = pt.get("annual_eps")
    f_pe       = pt.get("fair_pe")
    f_src      = pt.get("fair_pe_source", "")
    eps_src    = pt.get("eps_source", "")
    basis      = pt.get("stop_loss_basis", "")
    is_etf     = pt.get("is_etf", False)
    fair_lbl   = pt.get("fair_value_label", "正常價")
    over_lbl   = pt.get("overvalue_label", "高估價")
    fwd_eps    = pt.get("forward_eps")
    fwd_fair   = pt.get("forward_fair")
    used_fwd   = pt.get("used_forward", False)
    ttm_eps    = pt.get("ttm_eps")
    blend_eps  = pt.get("blend_eps")           # (ttm, forward) when blended
    val_warn   = pt.get("valuation_warning", "")

    def arrow(target) -> str:
        if target is None or target == 0:
            return ""
        diff = last_close - target
        pct  = diff / target * 100
        sign = "▲" if diff >= 0 else "▼"
        return f"  ({sign}{abs(pct):.1f}%)"

    lines = []

    data_as_of = pt.get("data_as_of", "")
    as_of_tag  = f"  [dim]資料截至 {data_as_of}[/dim]" if data_as_of else ""

    # Header info line
    if is_etf and eps is None and not f_src.startswith("EPS"):
        lines.append("  [dim]ETF 無 EPS，以 52 週價格區間估算[/dim]")
    elif f_src.startswith("EPS"):
        lines.append(f"  [dim]{f_src}[/dim]")
        if as_of_tag:
            lines.append(as_of_tag)
    elif eps is not None and f_pe is not None:
        src_tag = f"[dim]({eps_src})[/dim]" if eps_src else ""
        lines.append(
            f"  年化EPS [bold]{eps:.2f}[/bold] {src_tag}  ×  公允P/E [bold]{f_pe:.1f}[/bold]"
            f" [dim]({f_src})[/dim]"
        )
        if as_of_tag:
            lines.append(as_of_tag)

    # Forward-EPS line: explain the blend, the turnaround switch, or offer a reference.
    if blend_eps is not None:
        b_ttm, b_fwd = blend_eps
        lines.append(
            f"  [dim]（正常價採 TTM {b_ttm:.2f} 與 前瞻 {b_fwd:.2f} 混合，反映成長性）[/dim]"
        )
    elif used_fwd and ttm_eps is not None:
        lines.append(
            f"  [dim]（TTM EPS {ttm_eps:.2f} 含近期虧損季，不具代表性，已改採前瞻EPS估值）[/dim]"
        )
    elif not used_fwd and fwd_eps is not None and fwd_fair is not None:
        lines.append(
            f"  [dim]前瞻參考：forwardEps [bold]{fwd_eps:.2f}[/bold] → 前瞻正常價 "
            f"NT${fwd_fair:,.0f}[/dim]"
        )
    lines.append("")

    # Three price levels — ALWAYS render in fixed semantic order: 高估價 > 正常價 > 止損價.
    # Do NOT sort by value: for a stock trading far above its fundamental value the
    # MA60 technical stop can exceed the fundamental targets, but the rows must keep
    # their meaning (top = take-profit ceiling, bottom = exit floor).
    levels = [
        (over, f"[bold red]{over_lbl:<4}[/bold red]",   "← 超過此價位宜考慮獲利了結"),
        (fair, f"[bold yellow]{fair_lbl:<4}[/bold yellow]", "← 合理估值區間基準"),
        (stop, "[bold cyan]止損價[/bold cyan]",          f"← {basis}；跌破建議出場"),
    ]
    for price, label, note in levels:
        lines.append(f"  {label}  {fmt(price):<14}  {note}")
    lines.append("")

    # Current price vs targets
    lines.append(
        f"  目前收盤  [bold yellow]NT${last_close:,.0f}[/bold yellow]"
        + (arrow(fair) if fair else "")
        + f"   狀態：[{color}][bold]{status}[/bold][/{color}]"
    )
    if val_warn:
        lines.append(f"  [bold yellow]⚠ {val_warn}[/bold yellow]")

    console.print(Panel(
        "\n".join(lines),
        title="[bold white]預估價位[/bold white]",
        box=box.ROUNDED,
        expand=False,
    ))


def render(data: dict, result: dict, pt: dict | None = None) -> None:
    """
    data   — from fetcher.fetch_all()
    result — from scoring.engine.aggregate()
    pt     — from price_target.estimate() (optional)
    """
    info = data.get("info", {})
    symbol = data["symbol"]
    name_tw = info.get("longName") or info.get("shortName") or symbol
    price_df = data["price_df"]
    last_close = price_df["Close"].iloc[-1] if not price_df.empty else 0
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    # --- Header ---
    header = Text()
    header.append(f"台灣股票分析  │  ", style="bold white")
    header.append(f"{symbol} — {name_tw}", style="bold cyan")
    header.append(f"\n分析時間: {now_str}  │  最新收盤: ", style="dim")
    header.append(f"NT${last_close:,.2f}", style="bold yellow")
    console.print(Panel(header, box=box.DOUBLE, expand=False))
    console.print()

    # --- Data-source degradation notice ---
    if data.get("finmind_degraded"):
        console.print(
            "[bold yellow]⚠ 資料來源已降級：FinMind 取用失敗（逾時或流量上限），"
            "基本面 / EPS 改用 yfinance，財報日期可能非最新季[/bold yellow]"
        )
        console.print()

    cats = result["categories"]

    # --- Four category tables (2x2 layout) ---
    keys = ["technical", "fundamental", "eps", "valuation"]
    tables = [_category_table(CATEGORY_NAMES[k], cats[k]) for k in keys]
    console.print(Columns(tables[:2], equal=True, expand=False))
    console.print(Columns(tables[2:], equal=True, expand=False))
    console.print()

    # --- Signals summary ---
    all_signals = []
    for k in keys:
        sigs = cats[k].get("signals", [])
        if sigs:
            all_signals.append(f"[bold cyan]{CATEGORY_NAMES[k]}：[/bold cyan]")
            for s in sigs:
                all_signals.append(f"  • {s}")
    if all_signals:
        console.print(Panel("\n".join(all_signals), title="[bold]關鍵訊號[/bold]", box=box.ROUNDED))
        console.print()

    # --- Final score panel ---
    final = result["final"]
    label = result["label"]
    color = result["color"]

    lines = []
    for k in keys:
        c = cats[k]
        sc  = c["score"]
        w   = c["weight"]
        wsc = c["weighted"]
        bar = _bar(sc)
        sc_color = _score_color(sc)
        lines.append(
            f"  {CATEGORY_NAMES[k]:<14}  [{sc_color}]{bar}[/{sc_color}]  "
            f"[{sc_color}]{sc:5.1f}/100[/{sc_color}]  × {w*100:.0f}%  = [bold]{wsc:.1f}[/bold]"
        )

    lines.append("")
    lines.append("  " + "─" * 56)
    lines.append(
        f"  綜合評分:  [{color}][bold]{final:.1f} / 100[/bold][/{color}]   "
        f"[{color}]★ {label}[/{color}]"
    )

    console.print(Panel(
        "\n".join(lines),
        title="[bold white]綜合評分 / Composite Score[/bold white]",
        box=box.HEAVY,
        expand=False,
    ))

    # --- Price target panel ---
    if pt is not None:
        console.print()
        _price_target_panel(pt, last_close)
