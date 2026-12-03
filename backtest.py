"""Realistic, reproducible bar-based backtester with costs, Monte Carlo and sensitivity analysis.

Execution model (no look-ahead):
  * the decision is made at the CLOSE of bar i using only information available then;
  * entry is at the OPEN of bar i+1, worsened by half-spread + slippage;
  * exits: stop / target (checked on bar highs/lows from bar i+1; if both are touched in one bar the
    STOP is assumed to fill first), or the close of bar i+hold; worsened by half-spread + slippage;
  * a fee (bps of notional) is paid on each side; one position at a time; equity compounds.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class BTParams:
    thr: float = 0.55
    hold: int = 12
    sl_atr: Optional[float] = 1.5
    tp_atr: Optional[float] = 2.5
    fee_bps: float = 5.0          # per side
    spread_bps: float = 4.0       # full spread; half paid per side
    slip_bps: float = 2.0         # per side
    risk_pct: float = 0.01        # equity fraction risked at the stop
    max_leverage: float = 1.0
    allow_short: bool = True
    baseline_mode: bool = False   # baselines vote every bar regardless of threshold
    initial: float = 10_000.0
    sizing: str = "risk"          # "risk" = fixed fraction at the stop; "kelly" = shrunk fractional Kelly on calibrated p
    kelly_frac: float = 0.25      # fraction of full Kelly actually used
    kelly_shrink: float = 0.5     # shrink (p - 0.5) toward 0 by this factor: estimated edges are over-estimated


def run_backtest(df: pd.DataFrame, atr_s: np.ndarray, p: np.ndarray, start: int, end: int, prm: BTParams,
                 regimes: Optional[np.ndarray] = None, bpy: float = 365.0, light: bool = False) -> dict:
    """``light=True`` skips curve/summary construction and returns just trade statistics (used by permutation tests)."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    n = len(df)
    end = min(end, n - 2)
    cost_side = (prm.spread_bps / 2 + prm.slip_bps) / 1e4   # adverse fill; fees charged separately
    thr = 0.5 + 1e-9 if prm.baseline_mode else prm.thr
    eq = prm.initial
    equity = np.full(n, np.nan)
    trades: list[dict] = []
    i = start
    last_marked = start
    equity[start] = eq
    while i < end:
        pi = p[i]
        side = 0
        if np.isfinite(pi) and np.isfinite(atr_s[i]) and atr_s[i] > 0:
            if pi >= thr:
                side = 1
            elif pi <= 1 - thr and prm.allow_short:
                side = -1
        if side == 0:
            equity[i + 1] = eq
            i += 1
            continue
        entry_i = i + 1
        entry = o[entry_i] * (1 + side * cost_side)
        a = atr_s[i]
        stop = tp = None
        if prm.sl_atr:
            stop = entry - side * prm.sl_atr * a
        if prm.tp_atr:
            tp = entry + side * prm.tp_atr * a
        lev = prm.max_leverage
        if stop is not None:
            dist = abs(entry - stop) / entry
            lev = min(prm.max_leverage, prm.risk_pct / dist) if dist > 0 else prm.max_leverage
        if prm.sizing == "kelly" and stop is not None and tp is not None and not prm.baseline_mode:
            # Kelly on the probability of hitting TARGET before STOP, not of being up at the horizon.
            # A driftless walk hits +tp before -sl with probability sl/(sl+tp) (gambler's ruin) = 37.5% for 1.5/2.5 ATR,
            # so the model's calibrated edge (p_dir - 0.5) is applied as a shrunk TILT on that baseline. Round-trip costs
            # are subtracted in risk units. Using p_dir directly would systematically oversize trades.
            dist = abs(entry - stop) / entry
            b = prm.tp_atr / prm.sl_atr
            p_dir = pi if side == 1 else 1 - pi
            p_eff = prm.sl_atr / (prm.sl_atr + prm.tp_atr) + prm.kelly_shrink * (p_dir - 0.5)
            cost_r = (2 * prm.fee_bps + prm.spread_bps + 2 * prm.slip_bps) / 1e4 / dist if dist > 0 else 0.0
            f = prm.kelly_frac * (p_eff * b - (1 - p_eff) - cost_r) / b
            if f <= 0:                                               # no positive net expectancy after shrinkage: skip
                equity[i + 1] = eq
                i += 1
                continue
            lev = min(prm.max_leverage, f / dist) if dist > 0 else prm.max_leverage
        eq_before = eq
        exit_px, reason, exit_i = None, "time", min(i + prm.hold, n - 1)
        for j in range(entry_i, min(i + prm.hold, n - 1) + 1):
            # stop first (conservative), including gap-through fills at the open
            if stop is not None and ((side == 1 and l[j] <= stop) or (side == -1 and h[j] >= stop)):
                px = o[j] if (side == 1 and o[j] < stop) or (side == -1 and o[j] > stop) else stop
                exit_px, reason, exit_i = px, "stop", j
                break
            if tp is not None and ((side == 1 and h[j] >= tp) or (side == -1 and l[j] <= tp)):
                exit_px, reason, exit_i = tp, "target", j
                break
            # mark-to-market on close for drawdown accuracy
            equity[j] = eq_before * (1 + lev * side * (c[j] / entry - 1))
        if exit_px is None:
            exit_px = c[exit_i]
        # adverse fill on exit
        exit_fill = exit_px * (1 - side * cost_side)  # long sells lower, short buys back higher
        gross = side * (exit_px / o[entry_i] - 1)
        net_ret = side * (exit_fill / entry - 1) * lev - lev * prm.fee_bps / 1e4 * 2
        eq = eq_before * (1 + net_ret)
        equity[exit_i] = eq
        trades.append({
            "signal_i": int(i), "entry_i": int(entry_i), "exit_i": int(exit_i),
            "entry_time": df.index[entry_i].isoformat(), "exit_time": df.index[exit_i].isoformat(),
            "side": "LONG" if side == 1 else "SHORT", "entry": float(entry), "exit": float(exit_fill),
            "reason": reason, "p": float(pi), "leverage": float(lev),
            "gross_ret": float(gross * lev), "net_ret": float(net_ret),
            "regime": str(regimes[i]) if regimes is not None else None,
            "bars": int(exit_i - entry_i + 1),
        })
        last_marked = exit_i
        i = exit_i  # decide again at the close of the exit bar
        if i >= end:
            break
    if light:
        nets = np.array([t["net_ret"] for t in trades]) if trades else np.array([])
        return {"total_return": float(eq / prm.initial - 1), "n_trades": len(trades),
                "mean": float(nets.mean()) if len(nets) else 0.0}
    # forward-fill equity into a per-bar curve
    ser = pd.Series(equity[start:end + 1], index=df.index[start:end + 1]).ffill().fillna(prm.initial)
    return _summarise(ser, trades, df, start, end, prm, bpy)


def _summarise(eq: pd.Series, trades: list[dict], df: pd.DataFrame, start: int, end: int,
               prm: BTParams, bpy: float) -> dict:
    rets = eq.pct_change().fillna(0.0)
    mu, sd = rets.mean(), rets.std()
    dn = rets[rets < 0]
    dsd = np.sqrt((dn ** 2).sum() / max(len(rets), 1)) if len(dn) else 0.0
    peak = eq.cummax()
    dd = eq / peak - 1
    nets = np.array([t["net_ret"] for t in trades]) if trades else np.array([])
    gains, losses = nets[nets > 0].sum(), -nets[nets < 0].sum()
    bars_in = sum(t["bars"] for t in trades)
    total = float(eq.iloc[-1] / eq.iloc[0] - 1)
    gross_total = float(np.prod([1 + t["gross_ret"] for t in trades]) - 1) if trades else 0.0
    bh = df["close"].iloc[start + 1: end + 1]
    bh_eq = (bh / bh.iloc[0]) * prm.initial if len(bh) else pd.Series([prm.initial])
    bh_rets = bh_eq.pct_change().fillna(0)
    out = {
        "n_trades": int(len(trades)),
        "total_return": total,
        "gross_return_before_costs": gross_total,
        "cost_drag": gross_total - total if trades else 0.0,
        "sharpe": float(mu / sd * np.sqrt(bpy)) if sd > 0 else 0.0,
        "sortino": float(mu / dsd * np.sqrt(bpy)) if dsd > 0 else 0.0,
        "max_drawdown": float(dd.min()),
        "win_rate": float((nets > 0).mean()) if len(nets) else None,
        "profit_factor": float(gains / losses) if losses > 0 else (None if gains == 0 else float("inf")),
        "avg_return_per_trade": float(nets.mean()) if len(nets) else None,
        "median_return_per_trade": float(np.median(nets)) if len(nets) else None,
        "exposure": float(bars_in / max(end - start, 1)),
        "calmar": float(total / abs(dd.min())) if dd.min() < 0 else None,
        "buyhold_return": float(bh_eq.iloc[-1] / bh_eq.iloc[0] - 1),
        "buyhold_sharpe": float(bh_rets.mean() / bh_rets.std() * np.sqrt(bpy)) if bh_rets.std() > 0 else 0.0,
        "buyhold_max_drawdown": float((bh_eq / bh_eq.cummax() - 1).min()),
    }
    step = max(1, len(eq) // 400)
    # --- edge vs cost per trade, in unlevered basis points (what a quant checks first) ---
    if trades:
        lev_a = np.array([t["leverage"] for t in trades])
        gross_u = np.array([t["gross_ret"] for t in trades]) / lev_a
        net_u = nets / lev_a
        out["gross_bps_per_trade"] = float(gross_u.mean() * 1e4)
        out["net_bps_per_trade"] = float(net_u.mean() * 1e4)
        out["cost_bps_per_trade"] = float((gross_u - net_u).mean() * 1e4)
        out["breakeven_cost_multiple"] = (float(gross_u.mean() / (gross_u - net_u).mean())
                                           if (gross_u - net_u).mean() > 0 else None)
        out["per_trade_sharpe"] = float(nets.mean() / nets.std(ddof=1)) if len(nets) > 2 and nets.std(ddof=1) > 0 else None
    else:
        out.update(gross_bps_per_trade=None, net_bps_per_trade=None, cost_bps_per_trade=None,
                   breakeven_cost_multiple=None, per_trade_sharpe=None)
    out["equity"] = [[int(t.timestamp()), float(v)] for t, v in eq.iloc[::step].items()]
    out["drawdown"] = [[int(t.timestamp()), float(v)] for t, v in dd.iloc[::step].items()]
    out["buyhold_equity"] = [[int(t.timestamp()), float(v)] for t, v in bh_eq.iloc[::max(1, len(bh_eq) // 400)].items()]
    out["trades"] = trades
    out["params"] = asdict(prm)
    return out


# ------------------------------------------------------------- robustness
def monte_carlo(trades: list[dict], sims: int = 2000, seed: int = 3) -> dict:
    """Bootstrap the realised trade returns to show how much of the result could be luck of ordering/sampling."""
    if len(trades) < 10:
        return {"available": False, "reason": f"Only {len(trades)} trades; need at least 10 for a meaningful bootstrap."}
    r = np.array([t["net_ret"] for t in trades])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(r), size=(sims, len(r)))
    paths = np.cumprod(1 + r[idx], axis=1)
    final = paths[:, -1] - 1
    peak = np.maximum.accumulate(paths, axis=1)
    mdd = (paths / peak - 1).min(axis=1)
    q = lambda a, p: float(np.percentile(a, p))
    return {"available": True, "sims": sims, "prob_loss": float((final < 0).mean()),
            "final_return": {"p5": q(final, 5), "p25": q(final, 25), "p50": q(final, 50), "p75": q(final, 75), "p95": q(final, 95)},
            "max_drawdown": {"p5": q(mdd, 5), "p50": q(mdd, 50), "p95": q(mdd, 95)},
            "hist": np.histogram(final, bins=24)[0].tolist(),
            "hist_edges": np.histogram(final, bins=24)[1].tolist()}


def sensitivity(df, atr_s, p, start, end, base: BTParams, regimes, bpy,
                thrs=(0.50, 0.52, 0.55, 0.58, 0.62), cost_scales=(0.0, 1.0, 2.0, 3.0)) -> dict:
    grid = []
    for t in thrs:
        row = []
        for cs in cost_scales:
            prm = BTParams(**{**asdict(base), "thr": t, "fee_bps": base.fee_bps * cs,
                              "spread_bps": base.spread_bps * cs, "slip_bps": base.slip_bps * cs})
            r = run_backtest(df, atr_s, p, start, end, prm, regimes, bpy)
            row.append({"net": r["total_return"], "sharpe": r["sharpe"], "n": r["n_trades"]})
        grid.append(row)
    return {"thresholds": list(thrs), "cost_scales": list(cost_scales), "grid": grid}


def by_regime(trades: list[dict]) -> list[dict]:
    out = []
    for reg in sorted({t["regime"] for t in trades if t["regime"]}):
        r = np.array([t["net_ret"] for t in trades if t["regime"] == reg])
        out.append({"regime": reg, "n": int(len(r)), "win_rate": float((r > 0).mean()),
                    "avg_return": float(r.mean()), "total": float(np.prod(1 + r) - 1)})
    return out
