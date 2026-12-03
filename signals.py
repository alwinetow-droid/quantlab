"""Signal generation (with explicit NO TRADE gating) and append-only lifecycle tracking."""
from __future__ import annotations

import hashlib
import time
from typing import Any, Optional

import numpy as np
import pandas as pd

from . import storage


# ------------------------------------------------------- path probabilities
def path_probabilities(std_ret: np.ndarray, rv_now: float, drift_bar: float, horizon: int, entry: float,
                       stop: float, tp1: float, tp2: float, side: int, n: int = 4000, seed: int = 5) -> dict:
    """Monte-Carlo estimate by bootstrapping historical vol-standardised bar returns.

    Paths are built from bar closes (intrabar excursions are ignored, so touch probabilities are
    slightly conservative). It is a simulation conditioned on today's volatility and the model's
    expected drift, not an observed frequency.
    """
    z = std_ret[np.isfinite(std_ret)]
    if len(z) < 200 or not np.isfinite(rv_now) or rv_now <= 0:
        return {"available": False}
    rng = np.random.default_rng(seed)
    r = drift_bar + rv_now * rng.choice(z, size=(n, horizon))
    path = entry * np.exp(np.cumsum(r, axis=1))
    out = np.zeros(n)
    risk = abs(entry - stop)
    p_tp1 = p_tp2 = p_sl = 0
    first = np.zeros(n, dtype=int)  # 0 none, 1 tp1, -1 stop
    for k in range(horizon):
        px = path[:, k]
        undecided = first == 0
        hit_stop = undecided & ((px <= stop) if side == 1 else (px >= stop))
        hit_tp = undecided & ~hit_stop & ((px >= tp1) if side == 1 else (px <= tp1))
        first[hit_stop] = -1
        first[hit_tp] = 1
    term_r = side * (path[:, -1] - entry) / risk
    out = np.where(first == 1, abs(tp1 - entry) / risk, np.where(first == -1, -1.0, term_r))
    reach_tp2 = ((path.max(axis=1) >= tp2) if side == 1 else (path.min(axis=1) <= tp2)).mean()
    return {"available": True, "paths": n, "p_tp1_before_stop": float((first == 1).mean()),
            "p_stop_before_tp1": float((first == -1).mean()), "p_neither": float((first == 0).mean()),
            "p_touch_tp2": float(reach_tp2), "ev_r_gross": float(out.mean()),
            "terminal_r_p10": float(np.percentile(term_r, 10)), "terminal_r_p90": float(np.percentile(term_r, 90))}


# --------------------------------------------------------------- decision
def decide(*, live: dict, assess: dict, thr: float, regime_now: str, regime_stats: dict, close: float, atr_v: float,
           rv_now: float, std_ret: np.ndarray, horizon: int, tf_seconds: int, last_bar_ts: int, sl_atr: float,
           tp_atr: float, cost_bps_round_trip: float, data_fresh: bool, data_kind: str,
           similar: dict, risk_pct: float = 0.01, max_leverage: float = 1.0) -> dict:
    p_up = live["p_up"]
    side = 1 if p_up >= 0.5 else -1
    p_dir = p_up if side == 1 else 1 - p_up
    votes = [m for m, p in live["model_probs"].items() if (p >= 0.5) == (side == 1)]
    agree = len(votes)
    total_models = len(live["model_probs"])
    exp_ret = live.get("exp_ret")
    ret_agrees = exp_ret is not None and np.sign(exp_ret) == side

    reasons_block: list[str] = []
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str, blocking: bool = True):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if blocking and not ok:
            reasons_block.append(detail)

    check("Validated edge", assess["edge"] in ("demonstrated",),
          f"No statistically demonstrated out-of-sample edge ({assess['verdict']}).")
    check("Probability threshold", p_dir >= thr,
          f"Calibrated probability {p_dir:.1%} is below the {thr:.0%} entry threshold.")
    check("Model agreement", agree >= total_models // 2 + 1,
          f"Only {agree} of {total_models} models agree on direction (need a majority).")
    check("Return model agrees", bool(ret_agrees), "Expected-return model disagrees with the classifier direction.")
    rs = regime_stats.get(regime_now)
    check("Regime history", not (rs and rs["n"] >= 10 and rs["avg_return"] < 0),
          f"Out-of-sample trades in the '{regime_now}' regime had negative average return.")
    check("Data freshness", data_fresh, f"Latest bar is stale for a {data_kind} source.")
    check("Volatility usable", np.isfinite(atr_v) and atr_v > 0, "ATR unavailable.")

    entry_lo = close - side * 0.35 * atr_v if side == 1 else close - 0.10 * atr_v
    entry_hi = close + 0.10 * atr_v if side == 1 else close + 0.35 * atr_v
    entry_mid = (entry_lo + entry_hi) / 2
    stop = entry_mid - side * sl_atr * atr_v
    tp1 = entry_mid + side * tp_atr * atr_v
    tp2 = entry_mid + side * tp_atr * 1.6 * atr_v
    risk = abs(entry_mid - stop)
    rr1 = abs(tp1 - entry_mid) / risk if risk else None
    mc = path_probabilities(std_ret, rv_now, (exp_ret or 0.0) / horizon, horizon, entry_mid, stop, tp1, tp2, side)
    cost_r = (cost_bps_round_trip / 1e4 * entry_mid) / risk if risk else None
    ev_net = (mc["ev_r_gross"] - cost_r) if mc.get("available") and cost_r is not None else None
    check("Positive expected value after costs", ev_net is not None and ev_net > 0,
          f"Simulated expected value after costs is {'unavailable' if ev_net is None else f'{ev_net:+.2f}R'}.")

    direction = "NO TRADE" if reasons_block else ("LONG" if side == 1 else "SHORT")
    lean = "LONG" if side == 1 else "SHORT"
    dist_frac = risk / entry_mid if entry_mid else None
    size_pct = min(max_leverage, risk_pct / dist_frac) if dist_frac else None
    created = last_bar_ts + tf_seconds
    expires = created + horizon * tf_seconds
    conf_grade = {"demonstrated": "Validated", "predictive": "Predictive, not tradable", "weak": "Weak evidence",
                  "none": "Unvalidated"}[assess["edge"]]
    sig = {
        "signal": direction,
        "model_lean": lean,
        "created_ts": int(created),
        "bar_ts": int(last_bar_ts),
        "expires_ts": int(expires),
        "horizon_bars": int(horizon),
        "p_up": float(p_up),
        "probability_of_success": float(p_dir) if direction != "NO TRADE" else None,
        "model_confidence": {"calibrated_probability": float(p_dir), "evidence_grade": conf_grade,
                             "agreement": f"{agree}/{total_models}", "calibration_ece": assess.get("ece"),
                             "note": "Probability comes from Platt-calibrated models; grade reflects measured "
                                     "out-of-sample results, not the probability itself."},
        "entry_zone": [float(entry_lo), float(entry_hi)] if direction != "NO TRADE" else None,
        "stop_loss": float(stop) if direction != "NO TRADE" else None,
        "take_profit": [float(tp1), float(tp2)] if direction != "NO TRADE" else None,
        "risk_reward": float(rr1) if rr1 and direction != "NO TRADE" else None,
        "expected_move_pct": float(np.expm1(exp_ret)) if exp_ret is not None else None,
        "suggested_size_pct_equity": float(size_pct) if size_pct and direction != "NO TRADE" else None,
        "mc": mc,
        "ev_r_net_of_costs": float(ev_net) if ev_net is not None else None,
        "checks": checks,
        "blocking_reasons": reasons_block,
        "market_conditions": {"regime": regime_now, "atr": float(atr_v), "close": float(close)},
        "similar_conditions": similar,
        "validity": (
            "Valid while price trades inside the entry zone before expiry. Not valid if a bar closes beyond the "
            "stop first, if the signal expires, or if the regime changes materially."
            if direction != "NO TRADE" else "No position."),
        "invalidation": [
            f"Bar closes {'below' if side == 1 else 'above'} {stop:.6g}" if direction != "NO TRADE" else None,
            f"Expires after {horizon} bars without entry",
            "Regime flips out of '" + regime_now + "'",
            "Volatility more than doubles versus the signal bar",
        ],
        "data_kind": data_kind,
    }
    sig["invalidation"] = [x for x in sig["invalidation"] if x]
    return sig


def make_signal_id(source: str, symbol: str, tf: str, bar_ts: int, horizon: int, model_tag: str) -> str:
    return hashlib.sha1(f"{source}|{symbol}|{tf}|{bar_ts}|{horizon}|{model_tag}".encode()).hexdigest()[:16]


def log_signal(source: str, symbol: str, tf: str, sig: dict, model_tag: str) -> tuple[str, bool]:
    """Persist once. Re-running the same bar returns the ORIGINAL record untouched (no repainting)."""
    sid = make_signal_id(source, symbol, tf, sig["bar_ts"], sig["horizon_bars"], model_tag)
    created = storage.insert_signal(sid, sig["created_ts"], source, symbol, tf, sig["signal"], sig)
    return sid, created


# -------------------------------------------------------------- lifecycle
def evaluate_signal(sig_row: dict, df: pd.DataFrame, tf_seconds: int) -> list[tuple[int, str, str]]:
    """Replay bars after creation and return NEW lifecycle events (never edits the original signal)."""
    sig = sig_row["payload"]
    if sig["signal"] == "NO TRADE":
        return []
    done = {e["status"] for e in sig_row["events"]}
    if done & {"TP_HIT", "STOPPED", "EXPIRED", "TIMED_OUT", "INVALIDATED"}:
        return []
    side = 1 if sig["signal"] == "LONG" else -1
    lo, hi = sig["entry_zone"]
    stop, tp1 = sig["stop_loss"], sig["take_profit"][0]
    created, expires = sig["created_ts"], sig["expires_ts"]
    bars = df[df.index.map(lambda t: t.timestamp()) >= created]
    events: list[tuple[int, str, str]] = []
    active = "ACTIVE" in done
    entry_px, entry_ts = None, None
    for ts, r in bars.iterrows():
        t = int(ts.timestamp())
        if not active:
            if t >= expires:
                events.append((t, "EXPIRED", "Entry zone never traded before expiry"))
                return events
            if (side == 1 and r.close < stop) or (side == -1 and r.close > stop):
                events.append((t, "INVALIDATED", "Closed beyond the stop before entry"))
                return events
            if r.low <= hi and r.high >= lo:
                entry_px = float(min(max(r.open, lo), hi))
                entry_ts = t
                active = True
                events.append((t, "ACTIVE", f"Entry zone traded; assumed fill {entry_px:.6g}"))
                continue  # management starts next bar (conservative)
        else:
            if entry_ts is None:
                entry_ts = created
                entry_px = (lo + hi) / 2
            if (side == 1 and r.low <= stop) or (side == -1 and r.high >= stop):
                events.append((t, "STOPPED", f"Stop {stop:.6g} touched (assumed first if both levels hit)"))
                return events
            if (side == 1 and r.high >= tp1) or (side == -1 and r.low <= tp1):
                events.append((t, "TP_HIT", f"Target {tp1:.6g} touched"))
                return events
            if t >= entry_ts + (expires - created):
                events.append((t, "TIMED_OUT", f"Horizon elapsed; close {r.close:.6g}"))
                return events
    return events


def refresh_statuses(df_by_key: dict[tuple[str, str, str], pd.DataFrame]) -> int:
    n = 0
    from .providers import TF_SECONDS
    for row in storage.list_signals(500):
        key = (row["source"], row["symbol"], row["tf"])
        df = df_by_key.get(key)
        if df is None or row["payload"]["signal"] == "NO TRADE":
            continue
        for ts, status, note in evaluate_signal(row, df, TF_SECONDS[row["tf"]]):
            storage.add_event(row["id"], ts, status, note)
            n += 1
    return n
