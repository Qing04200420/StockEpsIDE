import sys
import argparse
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

console = Console()


def parse_args():
    parser = argparse.ArgumentParser(
        description="台灣股票綜合評分分析工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
範例:
  python main.py 2330           # 台積電
  python main.py 2317           # 鴻海
  python main.py 2330 --period 1y
  python main.py 2330 --token YOUR_FINMIND_TOKEN
  python main.py 2330 --eps 40 --pe 25   # 手動指定 EPS 與本益比
        """,
    )
    parser.add_argument("stock_id", help="台灣股票代號，例如 2330")
    parser.add_argument("--period", default="2y", help="歷史價格區間 (預設: 2y)")
    parser.add_argument("--token", default=None, help="FinMind API token（選填）")
    parser.add_argument(
        "--eps", type=float, default=None,
        metavar="EPS",
        help="手動指定年化EPS（當 yfinance 資料延遲時使用，例如 --eps 3.36）",
    )
    parser.add_argument(
        "--pe", type=float, default=None,
        metavar="PE",
        help="手動指定公允本益比（覆寫歷史中位數/產業均值，例如 --pe 25）",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # inject FinMind token into env if provided via CLI
    if args.token:
        import os
        os.environ["FINMIND_TOKEN"] = args.token

    # preserve zero-padded codes verbatim (e.g. "0050") — do not strip leading zeros
    stock_id = args.stock_id.strip()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
    ) as progress:
        task = progress.add_task(f"正在取得 {stock_id} 的資料...", total=None)

        try:
            from data.fetcher import fetch_all, DataFetchError
        except ImportError as e:
            console.print(f"[red]套件未安裝：{e}[/red]")
            console.print("請執行：[bold]pip install -r requirements.txt[/bold]")
            sys.exit(1)

        try:
            data = fetch_all(stock_id, period=args.period)
        except DataFetchError as e:
            console.print(f"[red]資料錯誤：{e}[/red]")
            sys.exit(1)
        except Exception as e:
            console.print(f"[red]未預期錯誤：{e}[/red]")
            sys.exit(1)

        progress.update(task, description="分析技術面...")
        from analysis import technical, fundamental, eps_analysis, valuation

        tech_result  = technical.analyze(data["price_df"], data.get("institutional"))
        progress.update(task, description="分析基本面...")
        fund_result  = fundamental.analyze(
            data["income_annual"], data["balance_sheet"],
            data["income_quarterly"], data.get("balance_sheet_quarterly"),
            finmind_income=data.get("finmind_income"),
            finmind_balance=data.get("finmind_balance"),
        )
        progress.update(task, description="分析EPS...")
        eps_result   = eps_analysis.analyze(data["income_quarterly"], data["finmind_eps"])
        progress.update(task, description="分析估值...")
        val_result   = valuation.analyze(data["price_df"], data["income_quarterly"], data["info"],
                                         data["finmind_eps"])
        progress.update(task, description="計算預估價位...")
        from analysis import price_target
        pt_result = price_target.estimate(
            data["price_df"], data["income_quarterly"], data["finmind_eps"],
            data["info"], data["income_annual"],
            override_eps=args.eps,
            override_pe=args.pe,
        )

    from scoring.engine import aggregate
    result = aggregate(tech_result, fund_result, eps_result, val_result)

    from display.renderer import render
    render(data, result, pt_result)


if __name__ == "__main__":
    main()
