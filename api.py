"""Transport-independent API handlers.

main.py wraps these with FastAPI + pydantic validation; web_api.py calls them from the in-browser (Pyodide) build.
Plain dicts in, plain dicts out; failures are ApiError(status, message).
"""
from __future__ import annotations

from . import pipeline, providers, robustness, signals, storage
from .models import MODEL_LABELS

PARAM_FIELDS = set(pipeline.Params.__dataclass_fields__) - {"csv_bytes", "fast"}


class ApiError(Exception):
    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status = status


def config() -> dict:
    return {
        "sources": [
            {"id": "simulated", "label": "Simulated (offline demo)", "kind": "simulated",
             "presets": ["DEMO-A", "DEMO-B"]},
            {"id": "simulated_edge", "label": "Simulated + planted edge (validator test)", "kind": "simulated",
             "presets": ["EDGE-A", "EDGE-B"]},
            {"id": "binance", "label": "Binance (crypto, live REST)", "kind": "live",
             "presets": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]},
            {"id": "yahoo", "label": "Yahoo Finance (delayed)", "kind": "delayed",
             "presets": ["SPY", "AAPL", "MSFT", "NVDA", "^GSPC", "EURUSD=X", "BTC-USD", "GC=F"]},
            {"id": "csv", "label": "Your CSV upload", "kind": "historical", "presets": []},
        ],
        "timeframes": list(providers.TF_SECONDS),
        "models": MODEL_LABELS,
        "calibration": robustness.load_calibration(),
        "tradingview_note": "TradingView exposes no public data API; QuantLab uses exchange/vendor REST data or "
                            "your CSV, and can display TradingView widgets only for visual reference.",
    }


def _params(d: dict, **extra) -> pipeline.Params:
    return pipeline.Params(**{k: v for k, v in d.items() if k in PARAM_FIELDS}, **extra)


def analyze(d: dict) -> dict:
    p = _params(d)
    if p.tf not in providers.TF_SECONDS:
        raise ApiError(400, f"Unknown timeframe {p.tf}")
    return {"job_id": pipeline.start_job(p)}


def analyze_csv(raw: bytes, name: str, tf: str, horizon: int, market: str, fee_bps: float, spread_bps: float,
                slip_bps: float) -> dict:
    if len(raw) > 30_000_000:
        raise ApiError(413, "CSV too large (30 MB max).")
    p = pipeline.Params(source="csv", symbol=name, tf=tf, days=3650, horizon=horizon, market=market,
                        fee_bps=fee_bps, spread_bps=spread_bps, slip_bps=slip_bps, csv_bytes=raw)
    try:  # fail fast with a readable message, and keep the upload for later sessions
        s = providers.parse_csv(raw, name, tf)
        clean, _ = providers.clean_ohlcv(s.df)
        storage.upsert_candles("csv", name, tf, clean, "user upload")
    except providers.DataError as e:
        raise ApiError(400, str(e))
    return {"job_id": pipeline.start_job(p)}


def robust(d: dict) -> dict:
    base = {k: v for k, v in d.items() if k in PARAM_FIELDS - {"source", "symbol", "tf"}}
    try:
        return {"job_id": robustness.start(d.get("source", "simulated"), d.get("symbols", []), d.get("tfs", ["1h"]), base)}
    except pipeline.AnalysisError as e:
        raise ApiError(400, str(e))


def job(job_id: str) -> dict:
    j = pipeline.JOBS.get(job_id)
    if not j:
        raise ApiError(404, "Unknown job")
    return j


def _analysis(aid: str, status: int = 404):
    try:
        return pipeline.get_analysis(aid)
    except pipeline.AnalysisError as e:
        raise ApiError(status, str(e))


def analysis(aid: str) -> dict:
    return _analysis(aid).payload


def lab(d: dict) -> dict:
    an = _analysis(d["analysis_id"], 400)
    prm = {k: v for k, v in d.items() if k not in ("analysis_id", "model", "segment", "extras")}
    try:
        out = pipeline.lab_backtest(an, d.get("model", "primary"), d.get("segment", "validation"), prm,
                                    d.get("extras", True))
    except pipeline.AnalysisError as e:
        raise ApiError(400, str(e))
    out["chart"] = pipeline.lab_chart(an, d.get("segment", "validation"))
    return out


def log_signal(d: dict) -> dict:
    an = _analysis(d["analysis_id"])
    sid, created = signals.log_signal(an.series.source, an.series.symbol, an.params.tf, an.signal, an.primary)
    return {"id": sid, "created": created,
            "message": "Signal logged." if created else "This bar's signal was already logged; the original "
                                                        "record is unchanged."}


def list_signals() -> dict:
    return {"signals": storage.list_signals(300)}


def refresh_signals(d: dict) -> dict:
    """Replay bars of the analysed series against logged signals and append lifecycle events."""
    an = _analysis(d["analysis_id"])
    return {"new_events": signals.refresh_statuses({(an.series.source, an.series.symbol, an.params.tf): an.df})}
