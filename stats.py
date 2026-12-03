"""Trade-level statistical inference.

Why this exists: accuracy p-values say little about whether a *strategy* makes money after costs, and
every choice made on the validation set (model, threshold) inflates how good validation looks. These
tools answer the questions a skeptical allocator asks:

  * What is the plausible range of the per-trade edge?            -> stationary block bootstrap
  * Is the Sharpe distinguishable from zero given skew/kurtosis?  -> probabilistic Sharpe ratio (PSR)
  * Is it still impressive after trying N configurations?          -> deflated Sharpe ratio (DSR)
  * Does the SIGNAL TIMING carry information, or would the same
    signals earn this at a random alignment with the market?       -> circular-shift permutation test

References: Bailey & Lopez de Prado (2012, 2014); Politis & Romano (1994).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats as sps

EULER_GAMMA = 0.5772156649015329


def _clean(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def sharpe_per_obs(x) -> float:
    x = _clean(x)
    if len(x) < 3 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / x.std(ddof=1))


def psr(x, sr_benchmark: float = 0.0) -> float:
    """Probability that the true (per-observation) Sharpe exceeds ``sr_benchmark``.

    Adjusts the standard error for skewness and kurtosis of the observed returns.
    Returns NaN when there are fewer than 8 observations (the estimate would be meaningless).
    """
    x = _clean(x)
    n = len(x)
    if n < 8:
        return float("nan")
    sr = sharpe_per_obs(x)
    if not np.isfinite(sr):
        return float("nan")
    g3 = float(sps.skew(x))
    g4 = float(sps.kurtosis(x, fisher=False))
    denom = 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2
    if denom <= 0:
        return float("nan")
    z = (sr - sr_benchmark) * np.sqrt(n - 1) / np.sqrt(denom)
    return float(sps.norm.cdf(z))


def expected_max_sharpe(trial_srs, n_trials: int | None = None) -> float:
    """Expected maximum per-observation Sharpe among N skill-less trials, given the dispersion of trial Sharpes."""
    t = _clean(trial_srs)
    n = int(n_trials if n_trials is not None else len(t))
    if n < 2 or len(t) < 2:
        return 0.0
    v = float(np.var(t, ddof=1))
    if v <= 0:
        return 0.0
    return float(np.sqrt(v) * ((1 - EULER_GAMMA) * sps.norm.ppf(1 - 1.0 / n)
                               + EULER_GAMMA * sps.norm.ppf(1 - 1.0 / (n * np.e))))


def dsr(x, trial_srs, n_trials: int | None = None) -> dict:
    """Deflated Sharpe ratio: PSR against the Sharpe you would expect from the best of N luck-only trials."""
    sr0 = expected_max_sharpe(trial_srs, n_trials)
    return {"dsr": psr(x, sr0), "sr0_per_obs": sr0,
            "n_trials": int(n_trials if n_trials is not None else len(_clean(trial_srs)))}


def stationary_bootstrap_means(x, n_boot: int = 2000, mean_block: float | None = None, seed: int = 1) -> np.ndarray:
    """Politis-Romano stationary bootstrap of the mean (handles serial dependence in trade results)."""
    x = _clean(x)
    n = len(x)
    if n < 5:
        return np.array([])
    L = mean_block or max(2.0, n ** (1 / 3))
    rng = np.random.default_rng(seed)
    restart = rng.random((n_boot, n)) < 1.0 / L
    restart[:, 0] = True
    starts = rng.integers(0, n, size=(n_boot, n))
    pos = np.arange(n)
    last = np.maximum.accumulate(np.where(restart, pos, 0), axis=1)
    base = np.take_along_axis(starts, last, axis=1)
    idx = (base + (pos - last)) % n
    return x[idx].mean(axis=1)


def bootstrap_ci(x, level: float = 0.90, n_boot: int = 2000, seed: int = 1) -> dict:
    x = _clean(x)
    if len(x) < 8:
        return {"n": int(len(x)), "mean": float(x.mean()) if len(x) else None, "lo": None, "hi": None, "level": level,
                "prob_mean_positive": None}
    m = stationary_bootstrap_means(x, n_boot=n_boot, seed=seed)
    a = (1 - level) / 2
    return {"n": int(len(x)), "mean": float(x.mean()), "lo": float(np.quantile(m, a)), "hi": float(np.quantile(m, 1 - a)),
            "level": level, "prob_mean_positive": float((m > 0).mean())}


def circular_shift_test(run_stat: Callable[[np.ndarray], float], p_seg: np.ndarray, observed: float,
                        min_shift: int, n_perm: int = 300, seed: int = 2) -> dict:
    """Null distribution of a strategy statistic when the model's signals are circularly shifted in time.

    A circular shift preserves the signal's own autocorrelation, trade frequency and long/short mix, but
    destroys its alignment with subsequent price moves. If the observed statistic is not unusual versus this
    null, the signal timing carries no demonstrable information (a mostly-long strategy in a rising market
    would still look 'profitable' - and would also score high under the shifted null, so it is not rewarded).
    """
    n = len(p_seg)
    if n < 4 * max(min_shift, 1) + 10:
        return {"available": False, "reason": "segment too short for a shift test"}
    rng = np.random.default_rng(seed)
    shifts = rng.integers(min_shift, n - min_shift, size=n_perm)
    null = np.array([run_stat(np.roll(p_seg, int(s))) for s in shifts], dtype=float)
    null = null[np.isfinite(null)]
    if len(null) < 20:
        return {"available": False, "reason": "too few valid permutations"}
    pval = float((1 + (null >= observed).sum()) / (1 + len(null)))
    hist, edges = np.histogram(null, bins=24)
    return {"available": True, "p_value": pval, "n_perm": int(len(null)), "observed": float(observed),
            "null_mean": float(null.mean()), "null_p95": float(np.quantile(null, 0.95)),
            "hist": hist.tolist(), "edges": edges.tolist()}


def ic_permutation(p, fwd, min_shift: int, n_perm: int = 2000, seed: int = 4) -> dict:
    """Information coefficient (rank correlation of predicted probability with the realised forward return) and its
    circular-shift permutation p-value.

    Much more powerful than a thresholded trade rule for asking "does the model carry ANY predictive information?":
    it uses every bar and discards nothing. Shifting the probability series in time keeps its autocorrelation and
    the overlap structure of the forward returns intact, so serial dependence does not inflate significance.
    Predictive information is necessary but not sufficient for a tradable edge (costs, sizing, turnover).
    """
    p = np.asarray(p, float)
    f = np.asarray(fwd, float)
    m = np.isfinite(p) & np.isfinite(f)
    p, f = p[m], f[m]
    n = len(p)
    if n < 4 * max(min_shift, 1) + 30:
        return {"available": False, "n": int(n)}
    rp, rf = sps.rankdata(p), sps.rankdata(f)
    rf = (rf - rf.mean()) / rf.std()
    rp = (rp - rp.mean()) / rp.std()
    ic = float((rp * rf).mean())
    rng = np.random.default_rng(seed)
    shifts = rng.integers(min_shift, n - min_shift, size=n_perm)
    null = np.array([(np.roll(rp, int(s)) * rf).mean() for s in shifts])
    return {"available": True, "n": int(n), "ic": ic, "p_value": float((1 + (null >= ic).sum()) / (1 + n_perm)),
            "null_sd": float(null.std())}
