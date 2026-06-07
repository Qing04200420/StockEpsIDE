"""FastAPI web backend for StockEPSIDE."""
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="StockEPSIDE")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

_executor = ThreadPoolExecutor(max_workers=4)


class _NotFound(Exception):
    pass


def _to_python(obj):
    """Recursively convert numpy/pandas types to JSON-serializable Python primitives."""
    if isinstance(obj, dict):
        return {k: _to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_python(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        f = float(obj)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 4)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_to_python(v) for v in obj.tolist()]
    return obj


def _run_analysis(stock_id: str, period: str, override_eps, override_pe, token):
    if token:
        os.environ["FINMIND_TOKEN"] = token

    from data.fetcher import fetch_all, DataFetchError

    try:
        data = fetch_all(stock_id.strip(), period=period)
    except DataFetchError as exc:
        raise _NotFound(str(exc))

    from analysis import technical, fundamental, eps_analysis, valuation, price_target
    from scoring.engine import aggregate

    tech_r = technical.analyze(data["price_df"], data.get("institutional"))
    fund_r = fundamental.analyze(
        data["income_annual"], data["balance_sheet"],
        data["income_quarterly"], data.get("balance_sheet_quarterly"),
        finmind_income=data.get("finmind_income"),
        finmind_balance=data.get("finmind_balance"),
    )
    eps_r = eps_analysis.analyze(data["income_quarterly"], data["finmind_eps"])
    val_r = valuation.analyze(
        data["price_df"], data["income_quarterly"], data["info"], data["finmind_eps"]
    )
    pt_r = price_target.estimate(
        data["price_df"], data["income_quarterly"], data["finmind_eps"],
        data["info"], data["income_annual"],
        override_eps=override_eps,
        override_pe=override_pe,
    )
    result = aggregate(tech_r, fund_r, eps_r, val_r)
    return data, result, pt_r


@app.get("/api/analyze/{stock_id}")
async def analyze(
    stock_id: str,
    period: str = "2y",
    eps: Optional[float] = None,
    pe: Optional[float] = None,
    token: Optional[str] = None,
):
    loop = asyncio.get_event_loop()
    try:
        data, result, pt = await loop.run_in_executor(
            _executor,
            lambda: _run_analysis(stock_id, period, eps, pe, token),
        )
    except _NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    price_df = data["price_df"]
    info = data.get("info", {})

    price_history = [
        {
            "date": d.strftime("%Y-%m-%d"),
            "close": round(float(r["Close"]), 2),
            "volume": int(r["Volume"]),
        }
        for d, r in price_df.iloc[-252:].iterrows()
    ]

    return _to_python({
        "stock_id":         stock_id,
        "symbol":           data["symbol"],
        "name":             info.get("longName") or info.get("shortName") or data["symbol"],
        "exchange":         data["exchange"],
        "last_close":       round(float(price_df["Close"].iloc[-1]), 2),
        "analysis_time":    datetime.now().strftime("%Y-%m-%d %H:%M"),
        "finmind_degraded": data.get("finmind_degraded", False),
        "categories":       result["categories"],
        "final_score":      result["final"],
        "label":            result["label"],
        "color":            result["color"],
        "price_target":     pt,
        "price_history":    price_history,
    })


@app.get("/healthz")
async def health():
    return {"status": "ok"}


@app.get("/api/market")
async def market_overview():
    loop = asyncio.get_event_loop()
    try:
        from data.market_data import fetch_market_overview
        result = await loop.run_in_executor(_executor, fetch_market_overview)
        return _to_python(result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
