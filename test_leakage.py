"""Leakage and correctness tests. These are the tests that matter most for this project."""
import numpy as np
import pandas as pd
import pytest

from server import providers, signals, storage
from server.backtest import BTParams, run_backtest
from server.features import build_features, build_targets, classify_regime, atr, pivots
from server.validation import walk_forward, binom_pvalue
from server.models import tune


@pytest.fixture(scope="module")
def df():
    return providers.simulated("TEST", "1h", 120, seed=1).df.iloc[:1500]


def test_features_use_only_past(df):
    """Changing future bars must not change any feature at an earlier row."""
    full = build_features(df, 3600)
    cut = 900
    mutated = df.copy()
    rng = np.random.default_rng(0)
    for c in ("open", "high", "low", "close"):
        mutated.iloc[cut + 1:, mutated.columns.get_loc(c)] *= rng.uniform(0.5, 2.0, len(mutated) - cut - 1)
    mutated.iloc[cut + 1:, mutated.columns.get_loc("volume")] *= 7
    alt = build_features(mutated, 3600)
    a, b = full.iloc[: cut + 1], alt.iloc[: cut + 1]
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-12)


def test_regime_uses_only_past(df):
    f = build_features(df, 3600)
    r1 = classify_regime(df, f)
    cut = 900
    m = df.copy()
    m.iloc[cut + 1:, m.columns.get_loc("close")] *= 3
    r2 = classify_regime(m, build_features(m, 3600))
    assert (r1.iloc[: cut + 1] == r2.iloc[: cut + 1]).all()


def test_pivots_confirmed_late(df):
    ph, pl = pivots(df, 3)
    # a pivot reported at bar i must equal the high 3 bars earlier
    for i in np.where(ph.notna())[0][:50]:
        assert ph.iloc[i] == df["high"].iloc[i - 3]


def test_targets_are_the_only_forward_looking_thing(df):
    t = build_targets(df, 5)
    exp = np.log(df["close"].iloc[5 + 10] / df["open"].iloc[11])
    assert t["fwd_ret"].iloc[10] == pytest.approx(exp)
    assert t["fwd_ret"].iloc[-5:].isna().all()  # unlabeled tail is never trained on


def test_walk_forward_training_labels_resolved_before_prediction():
    rng = np.random.default_rng(3)
    n, h = 1200, 10
    X = rng.normal(size=(n, 6)); y = (rng.random(n) > 0.5).astype(float); fwd = rng.normal(size=n) * 0.01
    scale = np.full(n, 0.01)
    wf = walk_forward(X, y, fwd, scale, [f"f{i}" for i in range(6)], h, 500, 100,
                      {"logit": {"C": 0.1}, "rf": {"max_depth": 3, "min_samples_leaf": 50}, "gb": {"max_iter": 30}})
    assert wf.folds
    for f in wf.folds:
        assert f["train_to"] + h <= f["test_from"], "training label would not yet be known"
        assert f["train_to"] < f["test_from"]
    # OOS probabilities exist only from the first test fold onwards
    first = wf.folds[0]["test_from"]
    assert np.isnan(wf.probs["logit"][:first]).all()


def test_no_skill_on_pure_noise():
    """Honesty check: on i.i.d. noise accuracy must hover near 50% (no hidden leakage)."""
    rng = np.random.default_rng(11)
    n, h = 2500, 5
    X = rng.normal(size=(n, 8)); y = (rng.random(n) > 0.5).astype(float)
    fwd = np.where(y > 0, 1, -1) * 0.01 * rng.random(n)
    wf = walk_forward(X, y, fwd, np.full(n, 0.01), [f"f{i}" for i in range(8)], h, 800, 200,
                      {"logit": {"C": 0.1}, "rf": {"max_depth": 3, "min_samples_leaf": 50}, "gb": {"max_iter": 30}})
    ens = np.mean(np.vstack(list(wf.probs.values())), axis=0)
    m = np.isfinite(ens)
    acc = ((ens[m] >= 0.5) == (y[m] == 1)).mean()
    assert 0.46 < acc < 0.54, acc


def test_detects_planted_signal():
    """And the pipeline must be able to find a real, leak-free relationship when one exists."""
    rng = np.random.default_rng(5)
    n, h = 2500, 1
    X = rng.normal(size=(n, 6)); logit = 1.6 * X[:, 0]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    wf = walk_forward(X, y, np.where(y > 0, 1, -1) * 0.01, np.full(n, 0.01), [f"f{i}" for i in range(6)], h, 800, 200,
                      {"logit": {"C": 0.5}, "rf": {"max_depth": 4, "min_samples_leaf": 30}, "gb": {"max_iter": 60}})
    p = wf.probs["logit"]; m = np.isfinite(p)
    assert ((p[m] >= 0.5) == (y[m] == 1)).mean() > 0.65


def test_backtest_entry_is_next_open_and_costs_hurt(df):
    f = build_features(df, 3600)
    a = atr(df).to_numpy()
    p = np.where(np.arange(len(df)) % 7 == 0, 0.9, 0.5)
    base = dict(thr=0.6, hold=5, sl_atr=None, tp_atr=None, risk_pct=0.01)
    free = run_backtest(df, a, p, 100, 1000, BTParams(**base, fee_bps=0, spread_bps=0, slip_bps=0))
    paid = run_backtest(df, a, p, 100, 1000, BTParams(**base, fee_bps=10, spread_bps=10, slip_bps=5))
    assert paid["total_return"] < free["total_return"]
    t = free["trades"][0]
    assert t["entry_i"] == t["signal_i"] + 1
    assert t["entry"] == pytest.approx(df["open"].iloc[t["entry_i"]])
    assert t["entry_time"] == df.index[t["entry_i"]].isoformat()


def test_backtest_signal_cannot_see_future(df):
    """Altering bars after the decision bar must not change that trade's entry decision."""
    a = atr(df).to_numpy()
    p = np.where(np.arange(len(df)) % 11 == 0, 0.9, 0.5)
    prm = BTParams(thr=0.6, hold=3, sl_atr=None, tp_atr=None)
    r1 = run_backtest(df, a, p, 100, 600, prm)
    t0 = r1["trades"][0]
    d2 = df.copy(); d2.iloc[t0["entry_i"] + 1:, d2.columns.get_loc("close")] *= 0.5
    d2["high"] = d2[["open", "high", "close"]].max(axis=1); d2["low"] = d2[["open", "low", "close"]].min(axis=1)
    r2 = run_backtest(d2, a, p, 100, 600, prm)
    assert r2["trades"][0]["entry"] == r1["trades"][0]["entry"]
    assert r2["trades"][0]["entry_i"] == r1["trades"][0]["entry_i"]


def test_stop_assumed_first_when_both_touched():
    idx = pd.date_range("2024-01-01", periods=30, freq="1h", tz="UTC")
    o = np.full(30, 100.0); c = np.full(30, 100.0); h = np.full(30, 100.5); l = np.full(30, 99.5)
    h[6] = 110; l[6] = 90  # one wild bar touches both stop and target
    d = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1.0}, index=idx)
    a = np.full(30, 2.0); p = np.full(30, 0.5); p[3] = 0.9
    r = run_backtest(d, a, p, 2, 25, BTParams(thr=0.6, hold=10, sl_atr=1.0, tp_atr=1.0, fee_bps=0, spread_bps=0, slip_bps=0))
    assert r["trades"][0]["reason"] == "stop"


def test_cleaning_removes_bad_bars():
    idx = pd.date_range("2024-01-01", periods=6, freq="1h", tz="UTC")
    d = pd.DataFrame({"open": [1, 1, 1, 1, 1, 1.0], "high": [2, 2, 0.5, 2, 2, 2.0], "low": [.5, .5, .5, .5, .5, .5],
                      "close": [1, 1, 1, np.nan, 1, 1.0], "volume": 1.0}, index=idx)
    d = pd.concat([d, d.iloc[[0]]])
    clean, q = providers.clean_ohlcv(d)
    assert q["duplicates_removed"] == 1 and q["invalid_ohlc_rows_removed"] == 1 and q["missing_value_rows_removed"] == 1
    assert len(clean) == 4


def test_signal_log_is_append_only(tmp_path):
    storage.reset_for_tests(str(tmp_path / "t.sqlite3"))
    sig = {"signal": "LONG", "bar_ts": 1000, "created_ts": 4600, "horizon_bars": 5, "x": 1}
    sid, created = signals.log_signal("simulated", "T", "1h", sig, "ensemble")
    assert created
    sig2 = dict(sig, x=2, signal="SHORT")  # same bar, different content: must NOT overwrite
    sid2, created2 = signals.log_signal("simulated", "T", "1h", sig2, "ensemble")
    assert sid2 == sid and not created2
    row = storage.get_signal(sid)
    assert row["payload"]["x"] == 1 and row["direction"] == "LONG"
    assert len(storage.list_signals()) == 1


def test_signal_lifecycle_events_never_edit_original(tmp_path):
    storage.reset_for_tests(str(tmp_path / "t2.sqlite3"))
    idx = pd.date_range("2024-01-01", periods=40, freq="1h", tz="UTC")
    d = pd.DataFrame({"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 1.0}, index=idx)
    d.iloc[12, d.columns.get_loc("high")] = 104
    created = int(idx[5].timestamp())
    sig = {"signal": "LONG", "bar_ts": created - 3600, "created_ts": created, "expires_ts": created + 20 * 3600,
           "horizon_bars": 20, "entry_zone": [99.5, 100.2], "stop_loss": 97.0, "take_profit": [103.0, 105.0]}
    sid, _ = signals.log_signal("simulated", "T", "1h", sig, "m")
    n = signals.refresh_statuses({("simulated", "T", "1h"): d})
    row = storage.list_signals()[0]
    assert n >= 2 and row["status"] == "TP_HIT"
    assert row["payload"] == sig, "original signal must be unchanged"
    assert signals.refresh_statuses({("simulated", "T", "1h"): d}) == 0  # idempotent once closed


def test_pvalue_accounts_for_overlap():
    assert binom_pvalue(560, 1000, 1) < 0.001
    assert binom_pvalue(560, 1000, 20) > 0.2   # 50 effective samples: not significant


def test_end_to_end_is_deterministic():
    from server.pipeline import Params, run_analysis
    p = Params(source="simulated", symbol="DET", tf="1h", days=200, horizon=8)
    a1 = run_analysis(p).payload; a2 = run_analysis(p).payload
    assert a1["signal"]["p_up"] == pytest.approx(a2["signal"]["p_up"])
    assert a1["validation"]["metrics"]["ensemble"]["test"] == a2["validation"]["metrics"]["ensemble"]["test"]
