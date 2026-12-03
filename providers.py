"""Market-data ingestion.

Every provider returns a ``Series`` that states exactly what kind of data it is:
``live`` / ``delayed`` / ``historical`` / ``simulated`` / ``cached``. Nothing here invents
prices except the explicitly labelled SIMULATED generator.

TradingView note: TradingView does not offer a public data API, so its data cannot feed a
model. The front-end embeds nothing from it by default; the data comes from exchange/vendor
REST endpoints below (or your own CSV).
"""
from __future__ import annotations

import io
import json
import sys
import zlib
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from . import storage

TF_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400}
UA = "Mozilla/5.0 (QuantLab research tool)"
_last_call: dict[str, float] = {}


class DataError(Exception):
    """A data source failed in a way the user should be told about."""


@dataclass
class Series:
    df: pd.DataFrame
    source: str
    symbol: str
    tf: str
    kind: str                      # live | delayed | historical | simulated | cached
    notes: list[str] = field(default_factory=list)
    fetched_at: float = field(default_factory=time.time)
    forming_bar: Optional[dict] = None   # last, still-open bar (excluded from modelling)
    quality: dict = field(default_factory=dict)

    def meta(self) -> dict:
        last = self.df.index[-1] if len(self.df) else None
        return {
            "source": self.source, "symbol": self.symbol, "tf": self.tf, "kind": self.kind,
            "notes": self.notes, "rows": int(len(self.df)),
            "first_bar": self.df.index[0].isoformat() if len(self.df) else None,
            "last_bar": last.isoformat() if last is not None else None,
            "fetched_at": pd.Timestamp(self.fetched_at, unit="s", tz="UTC").isoformat(),
            "age_seconds": (time.time() - last.timestamp()) if last is not None else None,
            "quality": self.quality,
        }


# --------------------------------------------------------------------- http
def _get_json(url: str):
    if sys.platform == "emscripten":  # in-browser build: urllib has no sockets, but a worker may use synchronous XHR
        from js import XMLHttpRequest
        x = XMLHttpRequest.new()
        x.open("GET", url, False)
        try:
            x.send()
        except Exception as e:  # CORS refusal or network block both surface here
            raise urllib.error.URLError(f"blocked by the browser (CORS/network): {e}") from e
        if x.status >= 400:
            raise urllib.error.HTTPError(url, x.status, x.statusText or "", {}, None)
        return json.loads(x.responseText)
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_json(url: str, host_key: str, min_interval: float = 0.35, retries: int = 3) -> dict | list:
    """GET JSON with simple throttling, 429/5xx backoff and honest errors."""
    delay = 1.0
    last_err: Exception | None = None
    for attempt in range(retries):
        wait = _last_call.get(host_key, 0) + min_interval - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_call[host_key] = time.time()
        try:
            return _get_json(url)
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 429 or e.code >= 500:
                retry_after = e.headers.get("Retry-After")
                time.sleep(float(retry_after) if retry_after and retry_after.isdigit() else delay)
                delay *= 2
                continue
            raise DataError(f"{host_key}: HTTP {e.code} {e.reason}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            time.sleep(delay)
            delay *= 2
    raise DataError(f"{host_key}: unreachable after {retries} attempts ({last_err})")


# ----------------------------------------------------------------- cleaning
def clean_ohlcv(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Sort, de-duplicate, and drop bars that are impossible. Reports what it removed."""
    q: dict = {"rows_in": int(len(df))}
    df = df.copy()
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_index()
    dup = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated(keep="last")]
    nan_rows = int(df[["open", "high", "low", "close"]].isna().any(axis=1).sum())
    df = df.dropna(subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0.0)
    bad = (
        (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
        | (df["high"] < df[["open", "close", "low"]].max(axis=1) - 1e-12)
        | (df["low"] > df[["open", "close", "high"]].min(axis=1) + 1e-12)
    )
    n_bad = int(bad.sum())
    df = df[~bad]
    q.update({"duplicates_removed": dup, "missing_value_rows_removed": nan_rows,
              "invalid_ohlc_rows_removed": n_bad, "rows_out": int(len(df))})
    if len(df) > 2:
        diffs = df.index.to_series().diff().dt.total_seconds().dropna()
        med = float(diffs.median())
        q["median_bar_seconds"] = med
        q["gaps_over_3x"] = int((diffs > 3 * med).sum())
    q["zero_volume_share"] = float((df["volume"] == 0).mean()) if len(df) else 1.0
    return df, q


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    out = df.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["open", "close"])
    return out


def drop_forming(df: pd.DataFrame, tf: str, kind: str) -> tuple[pd.DataFrame, Optional[dict]]:
    """Remove the last bar if it has not closed yet. Never model on an unfinished bar."""
    if kind in ("simulated",) or df.empty:
        return df, None
    last_ts = df.index[-1].timestamp()
    if last_ts + TF_SECONDS[tf] > time.time():
        r = df.iloc[-1]
        forming = {"t": int(last_ts), "open": float(r.open), "high": float(r.high),
                   "low": float(r.low), "close": float(r.close), "volume": float(r.volume)}
        return df.iloc[:-1], forming
    return df, None


# ------------------------------------------------------------------ Binance
BINANCE_HOSTS = ["https://api.binance.com", "https://data-api.binance.vision"]
BINANCE_INTERVAL = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "4h": "4h", "1d": "1d"}


def fetch_binance(symbol: str, tf: str, days: int) -> Series:
    if tf not in BINANCE_INTERVAL:
        raise DataError(f"Binance: unsupported timeframe {tf}")
    sym = symbol.upper().replace("/", "").replace("-", "")
    step = TF_SECONDS[tf]
    start_ms = int((time.time() - days * 86400) * 1000)
    rows: list = []
    last_err = None
    for host in BINANCE_HOSTS:
        try:
            rows, cursor = [], start_ms
            for _ in range(40):  # up to 40k bars
                qs = urllib.parse.urlencode(
                    {"symbol": sym, "interval": BINANCE_INTERVAL[tf], "startTime": cursor, "limit": 1000})
                data = _http_json(f"{host}/api/v3/klines?{qs}", host)
                if not isinstance(data, list) or not data:
                    break
                rows.extend(data)
                nxt = int(data[-1][0]) + step * 1000
                if len(data) < 1000 or nxt <= cursor:
                    break
                cursor = nxt
            if rows:
                break
        except DataError as e:
            last_err = e
            continue
    if not rows:
        raise DataError(f"Binance returned no data for {sym} ({last_err})")
    df = pd.DataFrame([r[:6] for r in rows], columns=["ts", "open", "high", "low", "close", "volume"])
    df.index = pd.to_datetime(df.pop("ts").astype("int64"), unit="ms", utc=True)
    return Series(df, "binance", sym, tf, "live",
                  ["Exchange REST data. Last bar is excluded from modelling until it closes."])


# -------------------------------------------------------------------- Yahoo
YAHOO_INTERVAL = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "60m", "4h": "60m", "1d": "1d"}
YAHOO_MAX_DAYS = {"1m": 7, "5m": 59, "15m": 59, "30m": 59, "1h": 729, "4h": 729, "1d": 365 * 25}


def fetch_yahoo(symbol: str, tf: str, days: int) -> Series:
    if tf not in YAHOO_INTERVAL:
        raise DataError(f"Yahoo: unsupported timeframe {tf}")
    notes = ["Unofficial Yahoo Finance endpoint; equities/FX are typically delayed ~15 min. "
             "Prices are not adjusted for splits/dividends."]
    cap = YAHOO_MAX_DAYS[tf]
    if days > cap:
        notes.append(f"History limited by Yahoo for {tf} bars: requested {days}d, using {cap}d.")
        days = cap
    now = int(time.time())
    qs = urllib.parse.urlencode({"period1": now - days * 86400, "period2": now,
                                 "interval": YAHOO_INTERVAL[tf], "includePrePost": "false"})
    sym = urllib.parse.quote(symbol)
    last_err = None
    data = None
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        try:
            data = _http_json(f"https://{host}/v8/finance/chart/{sym}?{qs}", host, min_interval=0.6)
            break
        except DataError as e:
            last_err = e
    if data is None:
        raise DataError(f"Yahoo unavailable ({last_err})")
    chart = data.get("chart", {})
    if chart.get("error") or not chart.get("result"):
        raise DataError(f"Yahoo: {chart.get('error', {}).get('description', 'no result for ' + symbol)}")
    res = chart["result"][0]
    ts = res.get("timestamp") or []
    q = (res.get("indicators", {}).get("quote") or [{}])[0]
    if not ts or "close" not in q:
        raise DataError(f"Yahoo: no bars for {symbol} at {tf}")
    df = pd.DataFrame({k: q.get(k) for k in ["open", "high", "low", "close", "volume"]})
    df.index = pd.to_datetime(ts, unit="s", utc=True)
    if tf == "4h":
        df = resample(df.dropna(subset=["close"]), "4h")
        notes.append("4h bars are resampled from 1h bars.")
    kind = "delayed" if (res.get("meta", {}).get("instrumentType") in ("EQUITY", "ETF", "INDEX", None)) else "live"
    return Series(df, "yahoo", symbol, tf, kind, notes)


# ---------------------------------------------------------------------- CSV
def parse_csv(raw: bytes, name: str, tf: str) -> Series:
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:  # noqa: BLE001
        raise DataError(f"CSV could not be parsed: {e}") from e
    cols = {c.lower().strip(): c for c in df.columns}

    def pick(*names):
        for n in names:
            if n in cols:
                return cols[n]
        return None

    tcol = pick("time", "timestamp", "date", "datetime", "open time", "open_time")
    needed = {k: pick(k) for k in ["open", "high", "low", "close"]}
    if tcol is None or any(v is None for v in needed.values()):
        raise DataError("CSV needs columns: time/date, open, high, low, close (volume optional).")
    vcol = pick("volume", "vol")
    t = df[tcol]
    if pd.api.types.is_numeric_dtype(t):
        unit = "ms" if float(t.iloc[0]) > 1e11 else "s"
        idx = pd.to_datetime(t, unit=unit, utc=True)
    else:
        idx = pd.to_datetime(t, utc=True, errors="coerce")
    out = pd.DataFrame({k: df[v] for k, v in needed.items()})
    out["volume"] = df[vcol] if vcol else 0.0
    out.index = idx
    out = out[~out.index.isna()]
    return Series(out, "csv", name, tf, "historical",
                  ["User-supplied file. Data integrity is the uploader's responsibility."])


# ---------------------------------------------------------------- Simulated
def simulated(symbol: str, tf: str, days: int, seed: Optional[int] = None, edge: float = 0.0) -> Series:
    """Regime-switching random walk. ALWAYS labelled SIMULATED. Used for offline demos/tests.

    There is no deliberately planted predictability beyond mild regime persistence, so an honest
    model should mostly conclude 'no edge' on it.
    """
    step = TF_SECONDS[tf]
    n = int(min(max(days * 86400 / step, 400), 12000))
    s = seed if seed is not None else zlib.crc32(f'{symbol}|{tf}'.encode()) % (2 ** 31)
    rng = np.random.default_rng(s)
    per_year = 365 * 86400 / step
    states = np.zeros(n, dtype=int)
    P = np.array([[0.985, 0.005, 0.010], [0.010, 0.985, 0.005], [0.020, 0.020, 0.960]])
    drift = np.array([0.35, -0.30, 0.0]) / per_year
    vol_mult = np.array([0.8, 1.3, 0.7])
    for i in range(1, n):
        states[i] = rng.choice(3, p=P[states[i - 1]])
    base_vol = 0.55 / np.sqrt(per_year)
    h = base_vol ** 2
    rets = np.zeros(n)
    # optional PLANTED edge: a persistent hidden drift mu_t (AR(1), phi=0.97) with stationary sd = edge * base_vol.
    # Trailing returns are a noisy proxy for mu_t, so a leak-free model *can* learn a small amount from it.
    phi = 0.97
    mu = 0.0
    mu_sd_innov = edge * base_vol * np.sqrt(1 - phi ** 2)
    for i in range(n):
        sigma = np.sqrt(h) * vol_mult[states[i]]
        z = rng.standard_t(6) / np.sqrt(6 / 4)
        if edge:
            mu = phi * mu + mu_sd_innov * rng.standard_normal()
        rets[i] = drift[states[i]] + mu + sigma * z
        h = 0.05 * base_vol ** 2 + 0.90 * h + 0.05 * (rets[i] - drift[states[i]]) ** 2
    close = 100 * np.exp(np.cumsum(rets))
    openp = np.concatenate([[100.0], close[:-1]]) * np.exp(rng.normal(0, base_vol * 0.15, n))
    rng_span = np.abs(rets) + base_vol * np.abs(rng.normal(0.6, 0.3, n))
    high = np.maximum(openp, close) * np.exp(rng_span * rng.uniform(0.2, 0.7, n))
    low = np.minimum(openp, close) * np.exp(-rng_span * rng.uniform(0.2, 0.7, n))
    vol = 1000 * np.exp(rng.normal(0, 0.3, n)) * (1 + 40 * np.abs(rets) / base_vol / 10)
    end = pd.Timestamp.now(tz="UTC").floor(f"{step}s")
    idx = pd.date_range(end=end, periods=n, freq=f"{step}s")
    df = pd.DataFrame({"open": openp, "high": high, "low": low, "close": close, "volume": vol}, index=idx)
    note = ("SIMULATED DATA with a PLANTED predictable drift. It exists only to test whether the validation machinery "
            "can detect a real edge. Never use these results as evidence about real markets."
            if edge else
            "SIMULATED DATA. Generated by a random process, not a market. Never use these results "
            "as evidence of real performance.")
    return Series(df, "simulated_edge" if edge else "simulated", f"SIM-{symbol}", tf, "simulated", [note])


# ----------------------------------------------------------------- dispatch
def fetch(source: str, symbol: str, tf: str, days: int, csv_bytes: Optional[bytes] = None) -> Series:
    if tf not in TF_SECONDS:
        raise DataError(f"Unknown timeframe {tf}")
    source = source.lower()
    notes: list[str] = []
    try:
        if source == "binance":
            s = fetch_binance(symbol, tf, days)
        elif source == "yahoo":
            s = fetch_yahoo(symbol, tf, days)
        elif source == "simulated":
            s = simulated(symbol, tf, days)
        elif source.startswith("simulated_edge"):
            try:
                strength = float(source.split(":", 1)[1]) if ":" in source else 0.12
            except ValueError:
                raise DataError("simulated_edge strength must be a number, e.g. simulated_edge:0.25")
            s = simulated(symbol, tf, days, edge=min(max(strength, 0.01), 2.0))
        elif source == "csv":
            if csv_bytes is not None:
                s = parse_csv(csv_bytes, symbol, tf)
            else:
                cached = storage.load_candles("csv", symbol, tf)
                if cached.empty:
                    raise DataError("No uploaded CSV found for that name/timeframe. Upload one first.")
                s = Series(cached, "csv", symbol, tf, "historical", ["Loaded from stored upload."])
        else:
            raise DataError(f"Unknown source {source}")
    except DataError as e:
        if source in ("binance", "yahoo"):
            cached = storage.load_candles(source, symbol.upper() if source == "binance" else symbol, tf)
            if len(cached) > 200:
                s = Series(cached, source, symbol, tf, "cached",
                           [f"LIVE SOURCE FAILED ({e}). Showing stored candles; they may be stale."])
            else:
                raise
        else:
            raise

    s.df, s.quality = clean_ohlcv(s.df)
    if s.kind not in ("cached", "simulated", "historical"):
        s.df, s.forming_bar = drop_forming(s.df, tf, s.kind)
    if s.source in ("binance", "yahoo") and s.kind != "cached":
        storage.upsert_candles(s.source, s.symbol, tf, s.df)
    if len(s.df) < 300:
        raise DataError(f"Only {len(s.df)} usable bars for {symbol} {tf}; at least 300 are needed for "
                        "a train/validation/test split. Increase history or use a longer timeframe.")
    return s
