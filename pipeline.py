"""Orchestration: data -> features -> tuning -> walk-forward -> metrics -> backtests -> live prediction -> signal."""
from __future__ import annotations

import math
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from . import providers, signals, storage
from .backtest import BTParams, by_regime, monte_carlo, run_backtest, sensitivity
from .stats import bootstrap_ci, circular_shift_test, dsr, ic_permutation, psr
from .features import (FEATURE_GROUPS, atr, bars_per_year, build_features, build_targets, classify_regime, sr_zones)
from .models import (ALL_PROB_MODELS, BASELINES, ML_MODELS, MODEL_LABELS, CalibratedModel, ReturnModel, baseline_prob, tune)
from .validation import (calibration_table, classification_metrics, insample_probs, split_oos, walk_forward)

MAX_BARS = 6000
# Verdict gates. Calibrated against simulated null / planted-edge markets by scripts/power_study.py (see README).
GATES = {"perm_p": 0.10, "psr": 0.90, "dsr_val": 0.50, "min_trades": 15, "weak_min_pass": 4, "ic_p": 0.05}
EXECUTOR = ThreadPoolExecutor(max_workers=2)
ANALYSES: "OrderedDict[str, Analysis]" = OrderedDict()
JOBS: dict[str, dict] = {}
_lock = threading.Lock()


class AnalysisError(Exception):
    pass


def jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (math.isnan(o) or math.isinf(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return o


@dataclass
class Params:
    source: str = "simulated"
    symbol: str = "BTCUSDT"
    tf: str = "1h"
    days: int = 365
    horizon: int = 12
    market: str = "auto"
    window: Optional[int] = None          # None = expanding, int = rolling window in bars
    fee_bps: float = 5.0
    spread_bps: float = 4.0
    slip_bps: float = 2.0
    ref_symbol: Optional[str] = None
    label: str = "fixed"                  # "fixed" horizon sign, or "barrier" (two-sided triple barrier, +/-2 ATR)
    fast: bool = False                    # fewer folds / permutations, no importance: used by batch robustness runs
    csv_bytes: Optional[bytes] = field(default=None, repr=False)


@dataclass
class Analysis:
    id: str
    params: Params
    series: providers.Series
    df: pd.DataFrame
    feats: pd.DataFrame
    atr: np.ndarray
    regimes: np.ndarray
    probs: dict[str, np.ndarray]           # global-aligned
    bpy: float
    seg: dict[str, tuple[int, int]]         # validation/test/oos -> (start, end) global indices
    primary: str
    default_bt: BTParams
    payload: dict = field(default_factory=dict)
    live: dict = field(default_factory=dict)
    signal: dict = field(default_factory=dict)
    std_ret: np.ndarray = field(default_factory=lambda: np.array([]))


def infer_market(p: Params) -> str:
    if p.market != "auto":
        return p.market
    if p.source == "binance":
        return "crypto"
    if p.source.startswith("simulated"):
        return "simulated"
    s = p.symbol.upper()
    if s.endswith("=X"):
        return "fx"
    if s.endswith("-USD") or s.endswith("USDT"):
        return "crypto"
    return "equity"


def _default_ref(p: Params, market: str) -> Optional[tuple[str, str]]:
    if p.ref_symbol:
        return (p.source if not p.source.startswith("simulated") else "simulated", p.ref_symbol)
    if p.source.startswith("simulated"):
        return ("simulated", "REF")
    if p.source == "binance" and not p.symbol.upper().startswith("BTC"):
        return ("binance", "BTCUSDT")
    if p.source == "yahoo" and p.symbol.upper() not in ("SPY",) and market == "equity":
        return ("yahoo", "SPY")
    if p.source == "yahoo" and market == "crypto" and not p.symbol.upper().startswith("BTC"):
        return ("yahoo", "BTC-USD")
    return None


def _inference(df, atr_s, p_all, seg, prm0: BTParams, regimes, bpy, r_val, r_test, trial_srs, h, fast) -> dict:
    """Trade-level inference for the primary model. See stats.py for what each number means."""
    nets_t = np.array([t["net_ret"] for t in r_test["trades"]])
    nets_v = np.array([t["net_ret"] for t in r_val["trades"]])
    s, e = seg["test"]
    prm = BTParams(**{**prm0.__dict__, "baseline_mode": False})

    def stat(pseg: np.ndarray) -> float:
        pp = p_all.copy()
        pp[s:e + 1] = pseg
        return run_backtest(df, atr_s, pp, s, e, prm, regimes, bpy, light=True)["total_return"]

    perm = circular_shift_test(stat, p_all[s:e + 1].copy(), r_test["total_return"], min_shift=max(3 * h, 20),
                               n_perm=120 if fast else 300)
    ci = bootstrap_ci(nets_t * 1e4, 0.90, n_boot=800 if fast else 2000)
    d = dsr(nets_v, trial_srs, len(trial_srs)) if len(nets_v) >= 8 and len(trial_srs) >= 2 else None
    return {
        "test": {"n_trades": int(len(nets_t)), "mean_bps": ci["mean"], "ci90_bps": [ci["lo"], ci["hi"]],
                 "prob_mean_positive": ci["prob_mean_positive"], "psr": psr(nets_t), "permutation": perm},
        "validation": {"n_trades": int(len(nets_v)), "psr": psr(nets_v), "dsr": d, "n_trials": int(len(trial_srs))},
        "notes": ["Bootstrap is a stationary block bootstrap of per-trade net returns (bps); it under-covers slightly at "
                  "small n. PSR/DSR adjust for skew and kurtosis. The permutation null circularly shifts the model's "
                  "signals in time, keeping their autocorrelation and trade frequency but breaking alignment with price."],
    }


def _ens(probs: dict[str, np.ndarray]) -> np.ndarray:
    return np.mean(np.vstack([probs[m] for m in ML_MODELS]), axis=0)  # NaN wherever any model is outside OOS


def run_analysis(p: Params, progress=lambda f, s: None) -> Analysis:
    market = infer_market(p)
    tfsec = providers.TF_SECONDS[p.tf]
    h = int(p.horizon)
    if not 1 <= h <= 200:
        raise AnalysisError("Prediction horizon must be between 1 and 200 bars.")

    progress(0.02, "Fetching market data")
    series = providers.fetch(p.source, p.symbol, p.tf, p.days, p.csv_bytes)
    df = series.df.iloc[-MAX_BARS:].copy()
    notes = list(series.notes)
    if len(series.df) > MAX_BARS:
        notes.append(f"Using the most recent {MAX_BARS} bars to bound computation.")

    ref_df = None
    rd = _default_ref(p, market)
    if rd and rd[1].upper() != p.symbol.upper():
        try:
            progress(0.06, f"Fetching reference asset {rd[1]}")
            if rd[0] == "simulated":
                rs = providers.simulated("REF-" + p.symbol, p.tf, p.days, seed=99)
                # reference must be on the same grid; simulated grid is aligned by construction
            else:
                rs = providers.fetch(rd[0], rd[1], p.tf, p.days)
            ref_df = rs.df
            notes.append(f"Correlation features use reference asset {rd[1]} ({rd[0]}).")
        except providers.DataError as e:
            notes.append(f"Reference asset unavailable ({e}); correlation features disabled.")
    elif rd is None or rd[1].upper() == p.symbol.upper():
        notes.append("No separate reference asset; correlation features disabled.")
    notes.append("Macro / economic-calendar events: not integrated (no free, reliable feed). Not used by the model.")

    progress(0.10, "Engineering features")
    feats = build_features(df, tfsec, ref_df)
    regimes = classify_regime(df, feats).to_numpy()
    atr_s = atr(df).to_numpy()
    ref_cols = [c for c in feats.columns if c.startswith("ref_")]
    if ref_cols:
        feats[ref_cols] = feats[ref_cols].fillna(0.0)
    core = feats.dropna(how="any")
    if core.empty:
        raise AnalysisError("Not enough history to compute indicators. Increase the history window.")
    off = df.index.get_loc(core.index[0])
    feats = feats.ffill().fillna(0.0)

    if p.label not in ("fixed", "barrier"):
        raise AnalysisError("label must be 'fixed' or 'barrier'")
    tg = build_targets(df, h, 2.0 if p.label == "barrier" else None, atr_s)
    n = len(df)
    n_lab = int(tg["fwd_ret"].notna().to_numpy().nonzero()[0].max()) + 1 - off
    if n_lab < 500:
        raise AnalysisError(
            f"Only {n_lab} labelled bars after warm-up. Need >= 500. Use more history or a longer timeframe.")
    cols = list(feats.columns)
    Xall = feats.iloc[off:].to_numpy()
    X = Xall[:n_lab]
    y = tg["y"].to_numpy()[off:off + n_lab]
    fwd = tg["fwd_ret"].to_numpy()[off:off + n_lab]
    scale = (feats["rv20"].to_numpy()[off:off + n_lab] * np.sqrt(h))

    init_train = max(300, int(0.4 * n_lab))
    step = max(20, (n_lab - init_train) // 20)
    if n_lab - init_train < 100:
        raise AnalysisError("Too little data left for out-of-sample testing after the training window.")

    progress(0.14, "Hyper-parameter search (purged time-series CV on the first training window)")
    hi0 = init_train - h + 1
    best_params, tune_report = tune(X[:hi0], y[:hi0], h, cols=cols)

    def wf_prog(frac, msg):
        progress(0.18 + 0.52 * frac, msg)

    wf = walk_forward(X, y, fwd, scale, cols, h, init_train, step, best_params, p.window, progress=wf_prog,
                      importance=not p.fast)
    if not wf.folds:
        raise AnalysisError("Walk-forward produced no folds; widen the history window.")

    progress(0.72, "Scoring models: in-sample / validation / held-out test")
    probs_g: dict[str, np.ndarray] = {}
    for m in ML_MODELS:
        a = np.full(n, np.nan)
        a[off:off + n_lab] = wf.probs[m]
        probs_g[m] = a
    probs_g["ensemble"] = _ens(probs_g)
    pb_g = np.full(n, np.nan)
    pb_g[off:off + n_lab] = wf.p_base
    exp_g = np.full(n, np.nan)
    exp_g[off:off + n_lab] = wf.exp_ret
    fwd_g = np.full(n, np.nan)
    fwd_g[off:off + n_lab] = fwd
    y_g = np.full(n, np.nan)
    y_g[off:off + n_lab] = y

    oos_g = np.where(np.isfinite(probs_g["ensemble"]))[0]
    val_g, test_g = split_oos(oos_g, 0.6)
    seg = {"validation": (int(val_g[0]), int(val_g[-1])), "test": (int(test_g[0]), int(test_g[-1])),
           "oos": (int(oos_g[0]), int(oos_g[-1]))}

    ins = insample_probs(X, y, fwd, scale, h, init_train, best_params, cols=cols)
    ins_y = y[:hi0]
    metrics: dict[str, dict] = {}
    for m in ALL_PROB_MODELS:
        metrics[m] = {
            "in_sample": classification_metrics(ins_y, ins[m], float(ins_y.mean()), h),
            "validation": classification_metrics(y_g[val_g], probs_g[m][val_g], pb_g[val_g], h),
            "test": classification_metrics(y_g[test_g], probs_g[m][test_g], pb_g[test_g], h),
        }
    for m in BASELINES:
        bp = baseline_prob(m, feats, seed=11)
        probs_g[m] = bp
        metrics[m] = {
            "validation": classification_metrics(y_g[val_g], bp[val_g], 0.5, h),
            "test": classification_metrics(y_g[test_g], bp[test_g], 0.5, h),
            "note": "Rule-based votes, not calibrated probabilities; Brier/log-loss are for reference only.",
        }
    # regression diagnostics (information coefficient)
    from scipy import stats as sps

    def ic(idx):
        a, b = exp_g[idx], fwd_g[idx]
        k = np.isfinite(a) & np.isfinite(b)
        return float(sps.spearmanr(a[k], b[k])[0]) if k.sum() > 20 else None

    reg_metrics = {"ic_validation": ic(val_g), "ic_test": ic(test_g)}

    # primary model: lowest validation log-loss among the probabilistic models
    cand = {m: metrics[m]["validation"].get("logloss", 9.9) for m in ALL_PROB_MODELS}
    primary = min(cand, key=cand.get)

    bpy = bars_per_year(tfsec, market)
    base_bt = BTParams(hold=h, fee_bps=p.fee_bps, spread_bps=p.spread_bps, slip_bps=p.slip_bps)
    progress(0.76, "Backtesting strategies")

    def bt(model: str, segname: str, prm: BTParams):
        s, e = seg[segname]
        prm = BTParams(**{**prm.__dict__, "baseline_mode": model in BASELINES})
        return run_backtest(df, atr_s, probs_g[model], s, e, prm, regimes, bpy)

    # Entry threshold chosen on VALIDATION only, from a tiny grid, by the t-statistic of net return per trade
    # (>= 20 trades required). A raw Sharpe from a handful of trades is how thresholds get over-fitted.
    # Every (model, threshold) pair looked at is also recorded as a 'trial' so the validation Sharpe can be deflated.
    best_thr, best_t, thr_defaulted = 0.55, -9.0, True
    grid_rows, trial_srs = [], []
    for m_ in ALL_PROB_MODELS:
        for thr in (0.52, 0.55, 0.58, 0.62):
            r = bt(m_, "validation", BTParams(**{**base_bt.__dict__, "thr": thr}))
            tstat = (r["per_trade_sharpe"] or 0.0) * math.sqrt(max(r["n_trades"], 1))
            if r["n_trades"] >= 5 and r["per_trade_sharpe"] is not None:
                trial_srs.append(r["per_trade_sharpe"])
            if m_ == primary:
                grid_rows.append({"thr": thr, "sharpe": r["sharpe"], "n": r["n_trades"], "net": r["total_return"],
                                  "t": tstat})
                if r["n_trades"] >= 20 and tstat > best_t:
                    best_thr, best_t, thr_defaulted = thr, tstat, False
    base_bt.thr = best_thr

    strategies: dict[str, dict] = {}
    for m in [*ALL_PROB_MODELS, *BASELINES]:
        strategies[m] = {}
        for segname in ("validation", "test"):
            r = bt(m, segname, base_bt)
            keep = {k: v for k, v in r.items() if k not in ("trades",)}
            if m not in (primary,):
                keep["equity"] = r["equity"]
            strategies[m][segname] = keep
    r_val, r_test = bt(primary, "validation", base_bt), bt(primary, "test", base_bt)

    # ---- trade-level inference on the primary model --------------------------------------------------
    progress(0.80, "Statistical tests: bootstrap, deflated Sharpe, permutation null")
    inf = _inference(df, atr_s, probs_g[primary], seg, base_bt, regimes, bpy, r_val, r_test, trial_srs, h, p.fast)
    s_, e_ = seg["test"]
    inf["test"]["ic"] = ic_permutation(probs_g[primary][s_:e_ + 1], fwd_g[s_:e_ + 1], min_shift=max(3 * h, 20))

    # ---- edge assessment (test numbers were never used to choose anything above) ----------------------
    vm, tm = metrics[primary]["validation"], metrics[primary]["test"]
    perm = inf["test"]["permutation"]
    t_psr = inf["test"]["psr"]
    v_dsr = inf["validation"]["dsr"]["dsr"] if inf["validation"]["dsr"] else None
    base_sharpes = [strategies[b]["test"]["sharpe"] for b in BASELINES]
    ok = lambda v: bool(v)
    c_t1 = ok((tm.get("brier_skill") or -1) > 0)
    c_t2 = ok(r_test["n_trades"] >= GATES["min_trades"] and r_test["total_return"] > 0)
    c_t3 = ok(perm.get("available") and perm["p_value"] <= GATES["perm_p"])
    c_t4 = ok(t_psr is not None and np.isfinite(t_psr) and t_psr >= GATES["psr"])
    c_t5 = ok(r_test["sharpe"] > max(base_sharpes))
    ic = inf["test"]["ic"]
    c_ic = ok(ic.get("available") and ic["p_value"] <= GATES["ic_p"] and ic["ic"] > 0)
    c_v1 = ok((vm.get("brier_skill") or -1) > 0)
    c_v2 = ok(v_dsr is not None and np.isfinite(v_dsr) and v_dsr >= GATES["dsr_val"])
    edge_checks = [
        {"name": "Test: calibrated probabilities beat the base rate (Brier skill > 0)", "ok": c_t1, "value": tm.get("brier_skill")},
        {"name": f"Test: predictions carry information (rank IC permutation p <= {GATES['ic_p']})", "ok": c_ic,
         "value": ic.get("p_value") if ic.get("available") else None, "group": "information"},
        {"name": f"Test: net return > 0 after costs (>= {GATES['min_trades']} trades)", "ok": c_t2, "value": r_test["total_return"]},
        {"name": f"Test: signal timing beats shifted-signal null (permutation p <= {GATES['perm_p']})", "ok": c_t3,
         "value": perm.get("p_value") if perm.get("available") else None},
        {"name": f"Test: probabilistic Sharpe of per-trade returns >= {GATES['psr']}", "ok": c_t4, "value": t_psr},
        {"name": "Test: Sharpe beats momentum / mean-reversion / random baselines", "ok": c_t5, "value": r_test["sharpe"]},
        {"name": "Validation: Brier skill > 0", "ok": c_v1, "value": vm.get("brier_skill")},
        {"name": f"Validation: Sharpe survives deflation for {inf['validation']['n_trials']} configurations tried "
                 f"(DSR >= {GATES['dsr_val']})", "ok": c_v2, "value": v_dsr},
    ]
    n_pass = sum(c["ok"] for c in edge_checks)
    info_ok = c_t1 and c_ic and c_v1          # the signal predicts out of sample (necessary, not sufficient)
    if n_pass == len(edge_checks):
        edge = "demonstrated"
        verdict = ("The selected model passed every out-of-sample check, including a shifted-signal permutation test and a "
                   "Sharpe deflated for the configurations tried, on data it never trained or tuned on. That is evidence, "
                   "not proof: markets change and results can decay.")
    elif info_ok:
        edge = "predictive"
        failed = "; ".join(c["name"] for c in edge_checks if not c["ok"])
        ic_txt = f"rank IC {ic['ic']:.3f}, p={ic['p_value']:.3f}" if ic.get("available") else "IC unavailable"
        verdict = (f"The predictions carry statistically detectable information out of sample ({ic_txt}) but the strategy "
                   f"does not clear the tradability bar after costs. Not failed: {n_pass}/{len(edge_checks)}. Still failing: "
                   f"{failed}. Signals stay at NO TRADE; a cheaper venue, lower turnover or a longer horizon could change this.")
    elif n_pass >= GATES["weak_min_pass"]:
        edge = "weak"
        failed = "; ".join(c["name"] for c in edge_checks if not c["ok"])
        verdict = f"Mixed evidence ({n_pass}/{len(edge_checks)} checks). Failed: {failed}. Signals stay at NO TRADE."
    else:
        edge = "none"
        verdict = (f"Only {n_pass}/{len(edge_checks)} checks passed. The model does not demonstrate an out-of-sample edge "
                   "that survives costs, so signals default to NO TRADE.")
    t3, t4 = c_t5, c_t5   # (kept for payload keys below)
    assess = {"edge": edge, "verdict": verdict, "checks": edge_checks, "primary": primary,
              "beats_baselines_test": bool(c_t5), "ece": None, "n_pass": n_pass}

    # calibration for the primary model on pooled out-of-sample rows
    pooled = np.concatenate([val_g, test_g])
    calib = calibration_table(y_g[pooled], probs_g[primary][pooled])
    assess["ece"] = calib["ece"]

    # regime diagnostics
    regime_acc = []
    for reg in sorted(set(regimes[pooled])):
        ix = pooled[regimes[pooled] == reg]
        mm = classification_metrics(y_g[ix], probs_g[primary][ix], pb_g[ix], h)
        if mm.get("n", 0) >= 10:
            regime_acc.append({"regime": reg, "n": mm["n"], "accuracy": mm.get("accuracy"),
                               "brier_skill": mm.get("brier_skill"), "share": float(len(ix) / len(pooled))})
    reg_trade_stats = {d["regime"]: d for d in by_regime(r_val["trades"])}

    # ---- decay monitor: rolling out-of-sample Brier skill, per-fold stability, most recent window -----------
    yy, pp_, pb_ = y_g[pooled], probs_g[primary][pooled], pb_g[pooled]
    se_m, se_b = pd.Series((pp_ - yy) ** 2), pd.Series((pb_ - yy) ** 2)
    w_roll = int(min(200, max(60, len(pooled) // 6)))
    skill_roll = (1 - se_m.rolling(w_roll).mean() / se_b.rolling(w_roll).mean()).to_numpy()
    sel = np.arange(w_roll - 1, len(pooled), max(1, len(pooled) // 300))
    rolling = {"window": w_roll, "t": [int(df.index[pooled[i]].timestamp()) for i in sel],
               "skill": [None if not np.isfinite(skill_roll[i]) else float(skill_roll[i]) for i in sel]}
    fold_skill = []
    for fo in wf.folds:
        ix = np.arange(off + fo["test_from"], off + fo["test_to"] + 1)
        yk, pk, bk = y_g[ix], probs_g[primary][ix], pb_g[ix]
        mk = np.isfinite(pk) & np.isfinite(yk)
        if mk.sum() < 10:
            continue
        bs_m, bs_b = float(np.mean((pk[mk] - yk[mk]) ** 2)), float(np.mean((bk[mk] - yk[mk]) ** 2))
        fold_skill.append({"fold": fo["fold"], "t": int(df.index[ix[0]].timestamp()), "n": int(mk.sum()),
                           "brier_skill": 1 - bs_m / bs_b if bs_b > 0 else None,
                           "accuracy": float(((pk[mk] >= 0.5) == (yk[mk] == 1)).mean())})
    pos_share = float(np.mean([f["brier_skill"] > 0 for f in fold_skill])) if fold_skill else None
    last_ix = pooled[-w_roll:]
    recent = classification_metrics(y_g[last_ix], probs_g[primary][last_ix], pb_g[last_ix], h)
    recent["window"] = w_roll

    # ---------- live prediction: final models fit on all labelled rows, predict last COMPLETE bar
    progress(0.84, "Fitting final models and predicting the latest bar")
    hi = n_lab - h + 1
    lo = 0 if p.window is None else max(0, hi - p.window)
    x_now = Xall[-1:].copy()
    finals = {m: CalibratedModel(m, best_params.get(m, {}), gap=h, cols=cols).fit(X[lo:hi], y[lo:hi]) for m in ML_MODELS}
    model_probs = {m: float(finals[m].predict(x_now)[0]) for m in ML_MODELS}
    p_up = float(np.mean(list(model_probs.values())))
    rm = ReturnModel().fit(X[lo:hi], fwd[lo:hi], scale[lo:hi])
    rv_now = float(feats["rv20"].iloc[-1])
    exp_ret = float(rm.predict(x_now, np.array([rv_now * math.sqrt(h)]))[0])
    resid = wf.residuals[np.isfinite(wf.residuals)]
    q10, q90 = (float(np.percentile(resid, 10)), float(np.percentile(resid, 90))) if len(resid) > 50 else (None, None)
    close = float(df["close"].iloc[-1])

    # local explanation: signed contribution of each feature to the logistic model's log-odds
    pipe = finals["logit"].model
    zs = pipe[0].transform(x_now)[0]
    contrib = pipe[-1].coef_[0] * zs
    local = sorted(({"feature": cols[i], "group": FEATURE_GROUPS.get(cols[i], "Other"), "value": float(x_now[0, i]),
                     "z": float(zs[i]), "contribution": float(contrib[i])} for i in range(len(cols))),
                   key=lambda d: -abs(d["contribution"]))[:8]
    imp = sorted(({"feature": k, "group": FEATURE_GROUPS.get(k, "Other"), "importance": v}
                  for k, v in wf.importance.items()), key=lambda d: -d["importance"])[:12]

    # historical reliability in similar conditions (out-of-sample only)
    reg_now = str(regimes[-1])
    pp = probs_g[primary]
    side_up = p_up >= 0.5
    sim_mask = np.isfinite(pp[pooled]) & (np.abs(pp[pooled] - p_up) <= 0.04)
    ix_all = pooled[sim_mask]
    ix_reg = ix_all[regimes[ix_all] == reg_now]
    use = ix_reg if len(ix_reg) >= 20 else ix_all
    similar = {"n": int(len(use)), "same_regime": bool(use is ix_reg),
               "hit_rate": float((y_g[use] == (1 if side_up else 0)).mean()) if len(use) else None,
               "note": "Out-of-sample bars with a similar predicted probability"
                       + (f" in the '{reg_now}' regime." if use is ix_reg else ".")}

    last_ts = int(df.index[-1].timestamp())
    age = time.time() - last_ts
    if series.kind in ("live", "delayed"):
        fresh = age < max(3 * tfsec, 4 * 86400 if market in ("equity", "fx") else 0)
    else:
        fresh = True
    r1 = np.log(df["close"]).diff()
    std_ret = (r1 / r1.rolling(20).std().shift(1)).to_numpy()
    atr_now = float(atr_s[-1])
    live = {"p_up": p_up, "model_probs": model_probs, "exp_ret": exp_ret, "range_log": [q10, q90],
            "close": close, "atr": atr_now, "rv20": rv_now}
    cost_rt = 2 * (p.fee_bps + p.spread_bps / 2 + p.slip_bps)
    sig = signals.decide(live=live, assess=assess, thr=best_thr, regime_now=reg_now, regime_stats=reg_trade_stats,
                         close=close, atr_v=atr_now, rv_now=rv_now, std_ret=std_ret[np.isfinite(std_ret)], horizon=h,
                         tf_seconds=tfsec, last_bar_ts=last_ts, sl_atr=base_bt.sl_atr, tp_atr=base_bt.tp_atr,
                         cost_bps_round_trip=cost_rt, data_fresh=fresh, data_kind=series.kind, similar=similar)
    sig["contributions"] = local
    sig["model_probs"] = model_probs
    sig["primary_model"] = primary

    progress(0.92, "Assembling results")
    n_show = min(600, n)
    cdf = df.iloc[-n_show:]
    sma20, sma50 = df["close"].rolling(20).mean(), df["close"].rolling(50).mean()
    sd20 = df["close"].rolling(20).std()
    delta = df["close"].diff()
    up_ = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn_ = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up_ / dn_.replace(0, np.nan))

    def tail(s):
        return [None if not np.isfinite(v) else float(v) for v in s.iloc[-n_show:]]

    markers = []
    first_shown = int(cdf.index[0].timestamp())
    oos_all = run_backtest(df, atr_s, probs_g[primary], seg["validation"][0], seg["test"][1], base_bt, regimes, bpy)
    for t in oos_all["trades"]:
        et = int(pd.Timestamp(t["entry_time"]).timestamp())
        if et >= first_shown:
            markers.append({"t": et, "x": int(pd.Timestamp(t["exit_time"]).timestamp()), "side": t["side"],
                            "ret": t["net_ret"], "entry": t["entry"], "exit": t["exit"], "reason": t["reason"],
                            "set": "test" if t["signal_i"] >= seg["test"][0] else "validation"})
    cone = []
    if q10 is not None:
        for k in range(0, h + 1):
            f = k / h
            mid = exp_ret * f
            cone.append({"t": last_ts + k * tfsec, "mid": close * math.exp(mid),
                         "lo": close * math.exp(mid + q10 * math.sqrt(f)),
                         "hi": close * math.exp(mid + q90 * math.sqrt(f))})

    price = series.forming_bar["close"] if series.forming_bar else close
    day_bars = max(1, round(86400 / tfsec))
    prev_day = float(df["close"].iloc[-1 - day_bars]) if len(df) > day_bars else close
    vol_z = float(feats["vol_z20"].iloc[-1])
    overview = {
        "price": price, "last_closed": close,
        "chg_bar": float(close / df["close"].iloc[-2] - 1), "chg_period": float(close / prev_day - 1),
        "period_label": "24h" if tfsec < 86400 else "1 bar",
        "volume": float(df["volume"].iloc[-1]), "volume_z": vol_z,
        "volatility_ann": float(rv_now * math.sqrt(bpy)), "atr": atr_now, "atr_pct": atr_now / close,
        "regime": reg_now, "forming_bar": series.forming_bar,
        "freshness": {"kind": series.kind, "age_seconds": age, "last_bar": df.index[-1].isoformat(), "fresh": fresh},
    }

    strategy_labels = {m: MODEL_LABELS[m] for m in [*ALL_PROB_MODELS, *BASELINES]}
    folds_summary = {"n_folds": len(wf.folds), "init_train": init_train, "step": step,
                     "window": "expanding" if p.window is None else f"rolling {p.window} bars",
                     "purge_bars": h, "first_oos_bar": df.index[seg["oos"][0]].isoformat(),
                     "validation": [df.index[seg["validation"][0]].isoformat(), df.index[seg["validation"][1]].isoformat()],
                     "test": [df.index[seg["test"][0]].isoformat(), df.index[seg["test"][1]].isoformat()],
                     "n_validation": int(len(val_g)), "n_test": int(len(test_g)),
                     "folds": wf.folds[:60]}
    aid = uuid.uuid4().hex[:12]
    payload = {
        "id": aid,
        "params": {"source": p.source, "symbol": series.symbol, "tf": p.tf, "days": p.days, "horizon": h,
                   "label": p.label, "market": market, "window": p.window, "fee_bps": p.fee_bps, "spread_bps": p.spread_bps,
                   "slip_bps": p.slip_bps},
        "meta": {**series.meta(), "notes": notes, "bars_used": int(n), "features": len(cols)},
        "overview": overview,
        "chart": {
            "candles": [[int(t.timestamp()), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume)]
                        for t, r in cdf.iterrows()],
            "sma20": tail(sma20), "sma50": tail(sma50),
            "bb_up": tail(sma20 + 2 * sd20), "bb_lo": tail(sma20 - 2 * sd20), "rsi": tail(rsi),
            "markers": markers, "cone": cone, "zones": sr_zones(df.iloc[-300:], atr_now),
            "forming": series.forming_bar, "tf_seconds": tfsec,
        },
        "signal": sig,
        "live": {"p_up": p_up, "model_probs": model_probs, "exp_ret": exp_ret, "range_log": [q10, q90],
                 "rv20": rv_now},
        "explain": {"global_importance": imp, "local": local,
                    "importance_note": "Increase in out-of-sample log loss when a feature is shuffled "
                                       "(logit+gradient boosting, sampled folds). Higher = model relies on it more."},
        "validation": {
            "primary": primary, "labels": strategy_labels, "metrics": metrics, "regression": reg_metrics,
            "assessment": assess, "calibration": calib, "regime_accuracy": regime_acc, "folds": folds_summary,
            "tuning": tune_report, "chosen_params": best_params, "threshold_grid": grid_rows,
            "chosen_threshold": best_thr, "threshold_defaulted": thr_defaulted,
            "inference": inf, "rolling": rolling, "fold_skill": fold_skill, "fold_positive_share": pos_share,
            "recent": recent, "gates": GATES, "label": p.label,
            "protocol": [
                f"Labels = net forward return from next open to the close {h} bars after the signal bar.",
                f"Training rows are purged so every label was fully resolved before the first prediction it "
                f"influences ({h}-bar embargo).",
                "Hyper-parameters chosen by purged time-series CV on the first training window only.",
                "Validation (first 60% of out-of-sample) picked the primary model (log loss) and the entry threshold "
                "(t-statistic of net return per trade, >= 20 trades).",
                "The held-out test (last 40%) was used for nothing except reporting and the final edge verdict.",
                "Verdict uses trade-level inference: shifted-signal permutation test, probabilistic Sharpe, and a "
                "validation Sharpe deflated for every model x threshold configuration examined.",
                ("Labels are two-sided triple-barrier (first touch of +/-2 ATR within the horizon), matching how trades exit."
                 if p.label == "barrier" else
                 "Labels are fixed-horizon return signs; try the triple-barrier label to match stop/target exits."),
                "In-sample numbers are shown only to expose overfitting; ignore them as evidence.",
            ],
        },
        "strategies": {"validation": {m: strategies[m]["validation"] for m in strategies},
                       "test": {m: strategies[m]["test"] for m in strategies},
                       "primary": {"validation": {k: v for k, v in r_val.items() if k != "trades"},
                                   "test": {k: v for k, v in r_test.items() if k != "trades"}},
                       "defaults": base_bt.__dict__},
        "segments": {k: [int(df.index[a].timestamp()), int(df.index[b].timestamp())] for k, (a, b) in seg.items()},
    }
    an = Analysis(aid, p, series, df, feats, atr_s, regimes, probs_g, bpy, seg, primary, base_bt, payload, live, sig,
                  std_ret)
    with _lock:
        ANALYSES[aid] = an
        while len(ANALYSES) > 8:
            ANALYSES.popitem(last=False)
    progress(1.0, "Done")
    return an


# ------------------------------------------------------------------- jobs
def start_job(p: Params) -> str:
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = {"status": "running", "progress": 0.0, "stage": "Queued", "started": time.time()}

    def work():
        def prog(f, s):
            JOBS[jid].update(progress=float(f), stage=s)
        try:
            an = run_analysis(p, prog)
            JOBS[jid].update(status="done", progress=1.0, stage="Done", analysis_id=an.id)
        except (providers.DataError, AnalysisError) as e:
            JOBS[jid].update(status="error", error=str(e), kind="user")
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            JOBS[jid].update(status="error", error=f"Internal error: {e}", kind="internal")

    EXECUTOR.submit(work)
    return jid


# ---------------------------------------------------------------- strategy lab
def lab_backtest(an: Analysis, model: str, segment: str, prm: dict, extras: bool = True) -> dict:
    if segment not in an.seg:
        raise AnalysisError("segment must be validation, test or oos")
    if model == "primary":
        model = an.primary
    if model not in an.probs:
        raise AnalysisError(f"Unknown model {model}")
    allowed = set(BTParams.__dataclass_fields__)
    clean = {k: v for k, v in prm.items() if k in allowed and v is not None}
    for k in ("sl_atr", "tp_atr"):
        if k in prm and prm[k] in (0, None, ""):
            clean[k] = None
    base = BTParams(**{**an.default_bt.__dict__, **clean, "baseline_mode": model in BASELINES})
    s, e = an.seg[segment]
    r = run_backtest(an.df, an.atr, an.probs[model], s, e, base, an.regimes, an.bpy)
    out = {"model": model, "label": MODEL_LABELS.get(model, model), "segment": segment, "result": r,
           "by_regime": by_regime(r["trades"]),
           "warning": ("Validation was used to choose the model and threshold; treat as optimistic."
                       if segment in ("validation", "oos") else
                       "Held-out test segment. Do not tune against it: every re-run you tune on it spends its "
                       "out-of-sample value.")}
    nets = np.array([t["net_ret"] for t in r["trades"]])
    ci = bootstrap_ci(nets * 1e4, 0.90, n_boot=1000)
    inf = {"n_trades": int(len(nets)), "mean_bps": ci["mean"], "ci90_bps": [ci["lo"], ci["hi"]], "psr": psr(nets),
           "permutation": None,
           "note": ("p-values here are NOT corrected for how many parameter settings you have tried in this lab. "
                    "Every re-run is another look; the more you tune, the less these numbers mean.")}
    if extras and model not in BASELINES:
        inf["permutation"] = circular_shift_test(
            lambda pseg: run_backtest(an.df, an.atr, np.concatenate([an.probs[model][:s], pseg, an.probs[model][e + 1:]]),
                                      s, e, base, an.regimes, an.bpy, light=True)["total_return"],
            an.probs[model][s:e + 1].copy(), r["total_return"], min_shift=max(3 * base.hold, 20), n_perm=150)
    out["inference"] = inf
    if extras:
        out["monte_carlo"] = monte_carlo(r["trades"])
        out["sensitivity"] = sensitivity(an.df, an.atr, an.probs[model], s, e, base, an.regimes, an.bpy)
    # price index for drawing trades
    out["trade_markers"] = [{"t": int(pd.Timestamp(t["entry_time"]).timestamp()), "x": int(pd.Timestamp(t["exit_time"]).timestamp()),
                             "side": t["side"], "ret": t["net_ret"], "entry": t["entry"], "exit": t["exit"],
                             "reason": t["reason"]} for t in r["trades"]]
    return out


def lab_chart(an: Analysis, segment: str) -> dict:
    s, e = an.seg[segment]
    d = an.df.iloc[max(0, s - 30): e + 1]
    step = max(1, len(d) // 1500)
    d = d.iloc[::step] if step > 1 else d
    return {"candles": [[int(t.timestamp()), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume)]
                        for t, r in d.iterrows()], "tf_seconds": providers.TF_SECONDS[an.params.tf],
            "downsampled": step > 1}


def get_analysis(aid: str) -> Analysis:
    with _lock:
        an = ANALYSES.get(aid)
    if an is None:
        raise AnalysisError("Analysis expired or not found. Run it again.")
    return an
