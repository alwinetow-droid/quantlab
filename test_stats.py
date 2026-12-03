"""Statistical machinery: these must hold or every verdict built on them is meaningless."""
import numpy as np
import pytest

from server import stats
from server.backtest import BTParams, run_backtest
from server.features import atr, build_targets
from server import providers


def test_psr_is_uniform_under_null_and_high_under_edge():
    rng = np.random.default_rng(0)
    ps = np.array([stats.psr(rng.normal(0, 1, 100)) for _ in range(1500)])
    assert 0.45 < ps.mean() < 0.55
    assert 0.06 < (ps > 0.9).mean() < 0.14                      # ~10% false positives at the 0.9 level
    assert np.mean([stats.psr(rng.normal(0.35, 1, 100)) for _ in range(200)]) > 0.95


def test_psr_refuses_tiny_samples():
    assert np.isnan(stats.psr([0.1, 0.2, 0.3]))


def test_expected_max_sharpe_grows_with_trials_and_dispersion():
    rng = np.random.default_rng(1)
    t = rng.normal(0, 0.1, 50)
    assert stats.expected_max_sharpe(t, 50) > stats.expected_max_sharpe(t, 5) > 0
    assert stats.expected_max_sharpe(t * 2, 50) > stats.expected_max_sharpe(t, 50)


def test_deflation_lowers_the_score():
    rng = np.random.default_rng(2)
    x = rng.normal(0.12, 1, 150)
    trials = rng.normal(0, 0.12, 20)
    assert stats.dsr(x, trials)["dsr"] < stats.psr(x)


def test_bootstrap_ci_contains_true_mean_most_of_the_time():
    rng = np.random.default_rng(3)
    hit = 0
    for s in range(200):
        x = rng.normal(5, 20, 80)
        ci = stats.bootstrap_ci(x, 0.90, n_boot=500, seed=s)
        hit += ci["lo"] <= 5 <= ci["hi"]
    assert hit / 200 > 0.82


def test_ic_permutation_detects_real_signal_and_not_noise():
    rng = np.random.default_rng(4)
    n = 1200
    sig = np.convolve(rng.normal(size=n + 30), np.ones(30) / 30, "valid")[:n]      # autocorrelated predictor
    fwd_real = 0.2 * sig + rng.normal(0, 0.1, n)
    fwd_noise = rng.normal(0, 0.1, n)
    real = stats.ic_permutation(sig, fwd_real, min_shift=40)
    noise = stats.ic_permutation(sig, fwd_noise, min_shift=40)
    assert real["p_value"] < 0.02 and real["ic"] > 0.2
    assert noise["p_value"] > 0.05


def test_ic_permutation_is_not_fooled_by_autocorrelation():
    """Smooth predictor vs smooth outcome, truly independent: naive tests over-reject, the shifted null must not."""
    rejects = 0
    for s in range(60):
        rng = np.random.default_rng(100 + s)
        a = np.convolve(rng.normal(size=330), np.ones(30) / 30, "valid")[:300]
        b = np.convolve(rng.normal(size=330), np.ones(30) / 30, "valid")[:300]
        rejects += stats.ic_permutation(a, b, min_shift=40, n_perm=400)["p_value"] < 0.05
    assert rejects / 60 < 0.15


def test_circular_shift_does_not_reward_always_long_in_a_rising_market():
    idx = __import__("pandas").date_range("2024-01-01", periods=600, freq="1h", tz="UTC")
    c = 100 * np.exp(np.cumsum(np.full(600, 0.0008) + np.random.default_rng(5).normal(0, 0.002, 600)))
    import pandas as pd
    d = pd.DataFrame({"open": np.r_[c[0], c[:-1]], "high": c * 1.001, "low": c * 0.999, "close": c, "volume": 1.0}, index=idx)
    a = np.full(600, 1.0)
    p = np.full(600, 0.9)                                         # always long
    prm = BTParams(thr=0.6, hold=5, sl_atr=None, tp_atr=None, fee_bps=0, spread_bps=0, slip_bps=0)
    obs = run_backtest(d, a, p, 50, 550, prm)["total_return"]
    assert obs > 0.1
    res = stats.circular_shift_test(lambda ps: run_backtest(d, a, np.concatenate([p[:50], ps, p[551:]]), 50, 550, prm, light=True)["total_return"],
                                    p[50:551], obs, min_shift=20, n_perm=60)
    assert res["p_value"] > 0.3        # a constant signal has no timing skill, whatever the market did


def test_barrier_labels_match_a_simple_reference():
    d = providers.simulated("BARR", "1h", 60, seed=9).df.iloc[:400]
    a = atr(d).to_numpy()
    t = build_targets(d, 6, 2.0, a)
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    for i in range(30, 380, 7):
        if not np.isfinite(a[i]):
            continue
        entry = o[i + 1]; up, dn = entry + 2 * a[i], entry - 2 * a[i]
        lab = None
        for j in range(i + 1, i + 7):
            hu, hd = h[j] >= up, l[j] <= dn
            if hu and hd:
                lab = 1.0 if c[j] >= o[j] else 0.0; break
            if hu: lab = 1.0; break
            if hd: lab = 0.0; break
        if lab is None:
            lab = float(np.log(c[i + 6] / entry) > 0)
        assert t["y"].iloc[i] == lab, i


def test_kelly_sizing_skips_trades_without_positive_shrunk_edge():
    d = providers.simulated("KEL", "1h", 40, seed=2).df.iloc[:600]
    a = atr(d).to_numpy()
    p = np.where(np.arange(600) % 9 == 0, 0.52, 0.5)               # barely-above-coin-flip conviction
    risk = run_backtest(d, a, p, 100, 550, BTParams(thr=0.51, hold=5, sizing="risk"))
    kelly = run_backtest(d, a, p, 100, 550, BTParams(thr=0.51, hold=5, sizing="kelly"))
    assert kelly["n_trades"] < risk["n_trades"]                    # shrinkage + payoff ratio leave no Kelly edge at p=0.52


def test_planted_edge_is_actually_present_in_the_simulator():
    r = lambda s: np.log(s.df.close)
    corr = []
    for seed in range(4):
        s = providers.simulated("PE", "1h", 200, seed=seed, edge=0.25)
        lc = r(s); past = lc.diff(20); fut = lc.shift(-12) - lc
        m = past.notna() & fut.notna(); corr.append(np.corrcoef(past[m], fut[m])[0, 1])
    assert np.mean(corr) > 0.05
