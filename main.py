"""FastAPI application: JSON API + static front-end."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import api, pipeline

WEB = Path(__file__).resolve().parent.parent / "web"
app = FastAPI(title="QuantLab", docs_url="/api/docs", redoc_url=None)


class AnalyzeReq(BaseModel):
    source: str = "simulated"
    symbol: str = "BTCUSDT"
    tf: str = "1h"
    days: int = Field(365, ge=5, le=3650)
    horizon: int = Field(12, ge=1, le=200)
    market: str = "auto"
    window: Optional[int] = Field(None, ge=300)
    fee_bps: float = Field(5.0, ge=0, le=100)
    spread_bps: float = Field(4.0, ge=0, le=200)
    slip_bps: float = Field(2.0, ge=0, le=200)
    ref_symbol: Optional[str] = None
    label: str = Field("fixed", pattern="^(fixed|barrier)$")


class RobustReq(BaseModel):
    source: str = "simulated"
    symbols: list[str] = Field(default_factory=list, max_length=24)
    tfs: list[str] = Field(default_factory=lambda: ["1h"], max_length=7)
    days: int = Field(300, ge=5, le=3650)
    horizon: int = Field(12, ge=1, le=200)
    fee_bps: float = Field(5.0, ge=0, le=100)
    spread_bps: float = Field(4.0, ge=0, le=200)
    slip_bps: float = Field(2.0, ge=0, le=200)
    label: str = Field("fixed", pattern="^(fixed|barrier)$")


class LabReq(BaseModel):
    analysis_id: str
    model: str = "primary"
    segment: str = "validation"
    thr: Optional[float] = Field(None, ge=0.5, le=0.95)
    hold: Optional[int] = Field(None, ge=1, le=500)
    sl_atr: Optional[float] = Field(None, ge=0, le=20)
    tp_atr: Optional[float] = Field(None, ge=0, le=40)
    fee_bps: Optional[float] = Field(None, ge=0, le=100)
    spread_bps: Optional[float] = Field(None, ge=0, le=200)
    slip_bps: Optional[float] = Field(None, ge=0, le=200)
    risk_pct: Optional[float] = Field(None, gt=0, le=0.2)
    max_leverage: Optional[float] = Field(None, gt=0, le=10)
    allow_short: Optional[bool] = None
    sizing: Optional[str] = Field(None, pattern="^(risk|kelly)$")
    kelly_frac: Optional[float] = Field(None, gt=0, le=1)
    extras: bool = True


class IdReq(BaseModel):
    analysis_id: str


def J(obj, status: int = 200):
    return JSONResponse(pipeline.jsonable(obj), status_code=status)


def call(fn, *a):
    """Run a shared handler and translate its ApiError into an HTTP error."""
    try:
        return J(fn(*a))
    except api.ApiError as e:
        raise HTTPException(e.status, str(e))


@app.get("/api/config")
def config():
    return call(api.config)


@app.post("/api/analyze")
def analyze(req: AnalyzeReq):
    return call(api.analyze, req.model_dump())


@app.post("/api/analyze/csv")
async def analyze_csv(file: UploadFile = File(...), name: str = Form("MYDATA"), tf: str = Form("1d"),
                      horizon: int = Form(5), market: str = Form("equity"), fee_bps: float = Form(5.0),
                      spread_bps: float = Form(4.0), slip_bps: float = Form(2.0)):
    return call(api.analyze_csv, await file.read(), name, tf, horizon, market, fee_bps, spread_bps, slip_bps)


@app.post("/api/robustness")
def robust(req: RobustReq):
    return call(api.robust, req.model_dump())


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    return call(api.job, job_id)


@app.get("/api/analysis/{aid}")
def analysis(aid: str):
    return call(api.analysis, aid)


@app.post("/api/lab/backtest")
def lab(req: LabReq):
    return call(api.lab, req.model_dump())


@app.post("/api/signals/log")
def log_signal(req: IdReq):
    return call(api.log_signal, req.model_dump())


@app.get("/api/signals")
def list_signals():
    return call(api.list_signals)


@app.post("/api/signals/refresh")
def refresh_signals(req: IdReq):
    return call(api.refresh_signals, req.model_dump())


@app.get("/api/health")
def health():
    return {"ok": True}


app.mount("/assets", StaticFiles(directory=str(WEB)), name="assets")


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")
