"""Feature engineering, regime classification, support/resistance and targets.

Leakage rules enforced here (and checked in tests/test_leakage.py):
  * every feature at row t is a function of rows <= t only (trailing windows, no centring, no shift(-k));
  * targets are the only place the future is used, and they are returned separately;
  * regime labels use trailing statistics only;
  * support/resistance pivots are only "confirmed" ``PIVOT_LAG`` bars after they occur.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PIVOT_LAG = 3

FEATURE_GROUPS = {
    "r1": "Momentum", "r3": "Momentum", "r5": "Momentum", "r10": "Momentum", "r20": "Momentum",
    "r50": "Momentum", "rsi14": "Momentum", "macd_hist": "Momentum",
    "atr_pct": "Volatility", "rv10": "Volatility", "rv20": "Volatility", "rv60": "Volatility",
    "vol_ratio": "Volatility", "bb_pctb": "Volatility", "bb_width": "Volatility",
    "dist_sma20": "Trend", "dist_sma50": "Trend", "dist_sma100": "Trend", "adx14": "Trend",
    "sma_slope20": "Trend", "struct20": "Market structure", "dist_hi50": "Market structure",
    "dist_lo50": "Market structure", "dist_support": "Market structure", "dist_resist": "Market structure",
    "vol_z20": "Volume", "obv_slope": "Volume",
    "gk_vol20": "Volatility", "autocorr40": "Momentum", "skew30": "Volatility", "eff_ratio20": "Trend",
    "body": "Candle", "upper_wick": "Candle", "lower_wick": "Candle",
    "hour_sin": "Time", "hour_cos": "Time", "dow_sin": "Time", "dow_cos": "Time",
    "ref_r1": "Correlation", "ref_r5": "Correlation", "ref_corr30": "Correlation",
}


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def _true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return _true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def _adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = _true_range(df)
    a = tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    pdi = 100 * pd.Series(plus, index=df.index).ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / a
    mdi = 100 * pd.Series(minus, index=df.index).ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def pivots(df: pd.DataFrame, k: int = PIVOT_LAG) -> tuple[pd.Series, pd.Series]:
    """Swing highs/lows, each *dated at the bar where it became knowable* (k bars after the pivot).

    Returns (pivot_high_price_known_at_t, pivot_low_price_known_at_t); NaN where nothing new is confirmed.
    """
    hi, lo = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(df)
    ph = np.full(n, np.nan)
    pl = np.full(n, np.nan)
    for i in range(k, n - 0):
        j = i - k  # candidate pivot bar; confirmed once k later bars exist (all <= i)
        if j - k < 0:
            continue
        win_h = hi[j - k: i + 1]
        win_l = lo[j - k: i + 1]
        if hi[j] == win_h.max() and (win_h == hi[j]).sum() == 1:
            ph[i] = hi[j]
        if lo[j] == win_l.min() and (win_l == lo[j]).sum() == 1:
            pl[i] = lo[j]
    return pd.Series(ph, index=df.index), pd.Series(pl, index=df.index)


def sr_levels_at(df: pd.DataFrame, atr_s: pd.Series, max_pivots: int = 40) -> pd.DataFrame:
    """Per-bar nearest confirmed support below / resistance above the close (past pivots only)."""
    ph, pl = (x.to_numpy() for x in pivots(df))
    close = df["close"].to_numpy()
    sup = np.full(len(df), np.nan)
    res = np.full(len(df), np.nan)
    highs: list[float] = []
    lows: list[float] = []
    for i in range(len(df)):
        if not np.isnan(ph[i]):
            highs.append(float(ph[i]))
            highs = highs[-max_pivots:]
        if not np.isnan(pl[i]):
            lows.append(float(pl[i]))
            lows = lows[-max_pivots:]
        levels = highs + lows
        if levels:
            arr = np.asarray(levels)
            below = arr[arr <= close[i]]
            above = arr[arr >= close[i]]
            if below.size:
                sup[i] = below.max()
            if above.size:
                res[i] = above.min()
    return pd.DataFrame({"support": sup, "resistance": res}, index=df.index)


def sr_zones(df: pd.DataFrame, atr_last: float, max_zones: int = 6) -> list[dict]:
    """Cluster recent confirmed pivots into display zones (for the chart only)."""
    ph, pl = pivots(df)
    pts = [(float(v), "R") for v in ph.dropna().tail(30)] + [(float(v), "S") for v in pl.dropna().tail(30)]
    if not pts or not np.isfinite(atr_last) or atr_last <= 0:
        return []
    pts.sort()
    zones: list[list[tuple[float, str]]] = []
    for p in pts:
        if zones and p[0] - zones[-1][-1][0] <= 0.6 * atr_last:
            zones[-1].append(p)
        else:
            zones.append([p])
    close = float(df["close"].iloc[-1])
    out = []
    for z in zones:
        if len(z) < 2:
            continue
        prices = [x[0] for x in z]
        out.append({"low": min(prices), "high": max(prices), "touches": len(z),
                    "kind": "support" if np.mean(prices) < close else "resistance"})
    out.sort(key=lambda d: -d["touches"])
    return out[:max_zones]


def build_features(df: pd.DataFrame, tf_seconds: int, ref: pd.DataFrame | None = None) -> pd.DataFrame:
    c, o, h, l, v = df["close"], df["open"], df["high"], df["low"], df["volume"]
    lc = np.log(c)
    r1 = lc.diff()
    a = atr(df)
    f = pd.DataFrame(index=df.index)
    f["r1"] = r1
    for k in (3, 5, 10, 20, 50):
        f[f"r{k}"] = lc.diff(k)
    f["rsi14"] = _rsi(c)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / a

    f["atr_pct"] = a / c
    # Garman-Klass range-based vol (uses OHLC, ~5x more efficient than close-to-close)
    gk = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    f["gk_vol20"] = np.sqrt(gk.clip(lower=0).rolling(20).mean())
    f["autocorr40"] = r1.rolling(40).corr(r1.shift(1))          # serial correlation: momentum vs mean-reversion regime
    f["skew30"] = r1.rolling(30).skew()
    f["eff_ratio20"] = lc.diff(20).abs() / r1.abs().rolling(20).sum().replace(0, np.nan)   # Kaufman efficiency ratio
    f["rv10"] = r1.rolling(10).std()
    f["rv20"] = r1.rolling(20).std()
    f["rv60"] = r1.rolling(60).std()
    f["vol_ratio"] = f["rv10"] / f["rv60"]
    sma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pctb"] = (c - (sma20 - 2 * sd20)) / (4 * sd20)
    f["bb_width"] = 4 * sd20 / sma20

    sma50, sma100 = c.rolling(50).mean(), c.rolling(100).mean()
    f["dist_sma20"] = (c - sma20) / a
    f["dist_sma50"] = (c - sma50) / a
    f["dist_sma100"] = (c - sma100) / a
    f["adx14"] = _adx(df)
    f["sma_slope20"] = (sma20 - sma20.shift(5)) / a

    f["struct20"] = (h > h.shift(1)).astype(float).rolling(20).mean() - (l < l.shift(1)).astype(float).rolling(20).mean()
    f["dist_hi50"] = (c - h.rolling(50).max()) / a
    f["dist_lo50"] = (c - l.rolling(50).min()) / a
    sr = sr_levels_at(df, a)
    f["dist_support"] = ((c - sr["support"]) / a).clip(upper=15)
    f["dist_resist"] = ((sr["resistance"] - c) / a).clip(upper=15)
    f[["dist_support", "dist_resist"]] = f[["dist_support", "dist_resist"]].fillna(15.0)

    vm, vs = v.rolling(20).mean(), v.rolling(20).std()
    f["vol_z20"] = ((v - vm) / vs.replace(0, np.nan)).clip(-5, 5).fillna(0.0)
    obv = (np.sign(r1.fillna(0)) * v).cumsum()
    f["obv_slope"] = ((obv - obv.rolling(20).mean()) / (v.rolling(20).sum() + 1e-9)).fillna(0.0)

    f["body"] = (c - o) / a
    f["upper_wick"] = (h - np.maximum(o, c)) / a
    f["lower_wick"] = (np.minimum(o, c) - l) / a

    if tf_seconds < 86400:
        hr = df.index.hour + df.index.minute / 60
        f["hour_sin"] = np.sin(2 * np.pi * hr / 24)
        f["hour_cos"] = np.cos(2 * np.pi * hr / 24)
    dow = df.index.dayofweek
    f["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    f["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    if ref is not None and len(ref) > 100:
        rr = np.log(ref["close"]).diff()
        # bar at-or-before t only (backward as-of) -> no future reference information
        left = pd.DataFrame({"t": df.index.as_unit("ns")})
        right = pd.DataFrame({"t": ref.index.as_unit("ns"), "rr": rr.values, "rc": np.log(ref["close"]).values})
        al = pd.merge_asof(left, right,
                           on="t", direction="backward", tolerance=pd.Timedelta(seconds=tf_seconds * 2))
        al.index = df.index
        ref_r1 = al["rr"]
        f["ref_r1"] = ref_r1
        f["ref_r5"] = al["rc"].diff(5)
        f["ref_corr30"] = r1.rolling(30).corr(ref_r1)
    return f.replace([np.inf, -np.inf], np.nan)


def classify_regime(df: pd.DataFrame, feats: pd.DataFrame) -> pd.Series:
    """Trailing-only regime labels: high-vol / uptrend / downtrend / range."""
    rv = feats["rv20"]
    hi = rv > rv.rolling(250, min_periods=60).quantile(0.80)
    sma20, sma50 = df["close"].rolling(20).mean(), df["close"].rolling(50).mean()
    adx = feats["adx14"]
    reg = pd.Series("range", index=df.index, dtype="object")
    reg[(adx > 22) & (sma20 > sma50)] = "uptrend"
    reg[(adx > 22) & (sma20 < sma50)] = "downtrend"
    reg[hi.fillna(False)] = "high-vol"
    reg[feats[["rv20", "adx14"]].isna().any(axis=1) | sma50.isna()] = "warm-up"
    return reg


def build_targets(df: pd.DataFrame, horizon: int, barrier_atr: float | None = None,
                  atr_s: np.ndarray | None = None) -> pd.DataFrame:
    """Tradable forward return: enter next bar's open, exit at the close ``horizon`` bars after the signal bar.

    This is the ONLY function that looks forward. Its output is used strictly as a label and
    is purged from training sets until it would have been known (see validation.walk_forward).
    """
    fwd = np.log(df["close"].shift(-horizon) / df["open"].shift(-1))
    y = (fwd > 0).astype(float).where(fwd.notna())
    if barrier_atr is not None and atr_s is not None:
        y = _barrier_labels(df, horizon, barrier_atr, atr_s, fwd)
    return pd.DataFrame({"fwd_ret": fwd, "y": y}, index=df.index)


def _barrier_labels(df: pd.DataFrame, horizon: int, k: float, atr_s: np.ndarray, fwd: pd.Series) -> pd.Series:
    """Two-sided triple-barrier label: which of +/- k*ATR is touched first within ``horizon`` bars after entry.

    Aligns the training objective with how trades are actually exited (stop/target/time) instead of
    asking the model to predict the sign of an arbitrary fixed-horizon return. If neither barrier is hit the
    sign of the terminal return decides. If both are hit inside one bar the bar's direction decides.
    Resolution time is <= horizon, so the walk-forward purge (horizon bars) remains conservative.
    """
    o, hi, lo, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    n = len(df)
    entry = np.concatenate([o[1:], [np.nan]])
    up, dn = entry + k * atr_s, entry - k * atr_s
    first = np.zeros(n, dtype=int)
    idx = np.arange(n)
    for lag in range(1, horizon + 1):
        j = idx + lag
        valid = j < n
        jj = np.minimum(j, n - 1)
        hit_u = valid & (hi[jj] >= up)
        hit_d = valid & (lo[jj] <= dn)
        both = hit_u & hit_d
        bar_up = c[jj] >= o[jj]
        pend = first == 0
        first[pend & hit_u & (~both | bar_up)] = 1
        first[pend & hit_d & (~both | ~bar_up)] = -1
    y = np.where(first == 1, 1.0, np.where(first == -1, 0.0, (fwd.to_numpy() > 0).astype(float)))
    y = np.where(np.isfinite(fwd.to_numpy()) & np.isfinite(atr_s), y, np.nan)
    return pd.Series(y, index=df.index)


def bars_per_year(tf_seconds: int, market: str) -> float:
    if market in ("crypto", "simulated"):
        return 365 * 86400 / tf_seconds
    if tf_seconds >= 86400:
        return 252.0
    return 252 * (6.5 * 3600 / tf_seconds) if market == "equity" else 252 * 86400 / tf_seconds
