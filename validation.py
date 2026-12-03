"""Walk-forward validation, metrics, calibration and significance tests."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, f1_score, log_loss, precision_score, recall_score, roc_auc_score

from .models import ML_MODELS, CalibratedModel, ReturnModel


# ------------------------------------------------------------------ metrics
def binom_pvalue(correct: int, n: int, horizon: int) -> float:
    """One-sided p-value that accuracy > 50%, with n shrunk to n/horizon because forward-return
    labels overlap and are therefore not independent observations."""
    if n < 10:
        return float("nan")
    n_eff = max(int(n // max(horizon, 1)), 1)
    k_eff = int(round(correct / n * n_eff))
    return float(stats.binomtest(k_eff, n_eff, 0.5, alternative="greater").pvalue)


def classification_metrics(y: np.ndarray, p: np.ndarray, p_base: np.ndarray | float = 0.5,
                           horizon: int = 1) -> dict:
    m = np.isfinite(p) & np.isfinite(y)
    y, p = y[m].astype(int), np.clip(p[m], 1e-4, 1 - 1e-4)
    pb = np.clip(p_base[m], 1e-4, 1 - 1e-4) if isinstance(p_base, np.ndarray) else np.full(len(y), p_base)
    n = int(len(y))
    if n < 10 or len(np.unique(y)) < 2:
        return {"n": n, "note": "too few samples"}
    pred = (p >= 0.5).astype(int)
    brier = brier_score_loss(y, p)
    brier_ref = brier_score_loss(y, pb)
    out = {
        "n": n,
        "accuracy": float((pred == y).mean()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier),
        "brier_ref": float(brier_ref),
        "brier_skill": float(1 - brier / brier_ref) if brier_ref > 0 else float("nan"),
        "logloss": float(log_loss(y, p, labels=[0, 1])),
        "logloss_ref": float(log_loss(y, pb, labels=[0, 1])),
        "auc": float(roc_auc_score(y, p)),
        "base_rate": float(y.mean()),
        "p_value_acc_gt_50": binom_pvalue(int((pred == y).sum()), n, horizon),
    }
    return out


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    m = np.isfinite(p) & np.isfinite(y)
    y, p = y[m], p[m]
    if len(y) < 50:
        return {"bins": [], "ece": None}
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        s = idx == b
        if s.sum() == 0:
            continue
        rows.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int(s.sum()),
                     "mean_p": float(p[s].mean()), "observed": float(y[s].mean())})
        ece += s.mean() * abs(p[s].mean() - y[s].mean())
    return {"bins": rows, "ece": float(ece)}


# ------------------------------------------------------------ walk-forward
@dataclass
class WalkForward:
    probs: dict[str, np.ndarray]             # per ML model, NaN outside OOS rows
    exp_ret: np.ndarray                      # regression expected return, NaN outside OOS
    p_base: np.ndarray                       # expanding base rate known at fit time
    fold_id: np.ndarray
    folds: list[dict]
    importance: dict[str, float]
    train_ranges: list[tuple[int, int]]
    insample: dict[str, dict] = field(default_factory=dict)
    residuals: np.ndarray = field(default_factory=lambda: np.array([]))


def walk_forward(X: np.ndarray, y: np.ndarray, fwd: np.ndarray, scale: np.ndarray, feature_names: list[str],
                 horizon: int, init_train: int, step: int, params: dict, window: Optional[int] = None,
                 seed: int = 7, progress: Optional[Callable[[float, str], None]] = None,
                 importance: bool = True) -> WalkForward:
    """Chronological walk-forward with purging.

    ``X, y, fwd`` must contain only labelled rows (label known after bar i+horizon).
    For a test chunk starting at bar ``s`` the model is trained on rows ``i`` with ``i + horizon <= s``:
    every label used was fully observable at the moment of the first prediction.
    ``window`` = None -> expanding window; int -> rolling window of that many bars.
    """
    n = len(X)
    probs = {m: np.full(n, np.nan) for m in ML_MODELS}
    exp_ret = np.full(n, np.nan)
    p_base = np.full(n, np.nan)
    fold_id = np.full(n, -1, dtype=int)
    folds, train_ranges = [], []
    imp_acc = np.zeros(X.shape[1])
    imp_cnt = 0
    rng = np.random.default_rng(seed)

    starts = list(range(init_train, n, step))
    for k, s in enumerate(starts):
        e = min(s + step, n)
        hi = s - horizon + 1                    # exclusive; label of row hi-1 resolves at bar s
        lo = 0 if window is None else max(0, hi - window)
        if hi - lo < 150:
            continue
        Xtr, ytr = X[lo:hi], y[lo:hi]
        assert lo + len(Xtr) - 1 + horizon <= s, "leakage: training label resolves after prediction time"
        if len(np.unique(ytr)) < 2:
            continue
        Xte = X[s:e]
        fold_probs = {}
        for m in ML_MODELS:
            cm = CalibratedModel(m, params.get(m, {}), gap=horizon, seed=seed, cols=feature_names).fit(Xtr, ytr)
            fold_probs[m] = cm.predict(Xte)
            probs[m][s:e] = fold_probs[m]
        rm = ReturnModel().fit(Xtr, fwd[lo:hi], scale[lo:hi])
        exp_ret[s:e] = rm.predict(Xte, scale[s:e])
        p_base[s:e] = float(ytr.mean())
        fold_id[s:e] = k
        ens = np.mean(list(fold_probs.values()), axis=0)
        yte = y[s:e]
        folds.append({"fold": k, "train_from": int(lo), "train_to": int(hi - 1), "test_from": int(s),
                      "test_to": int(e - 1), "n_train": int(hi - lo), "n_test": int(e - s),
                      "ens_accuracy": float(((ens >= 0.5) == yte).mean())})
        train_ranges.append((lo, hi - 1))

        # permutation importance of the ensemble on this genuinely out-of-sample chunk
        if importance and len(yte) >= 30 and k % 2 == 0:
            base_ll = _ens_logloss(fold_probs, yte)
            # re-predict with permuted columns requires models; refit cost is avoided by caching below
            imp_acc += _perm_importance_chunk(Xtr, ytr, Xte, yte, params, horizon, seed, rng, base_ll)
            imp_cnt += 1
        if progress:
            progress((k + 1) / len(starts), f"Walk-forward fold {k + 1}/{len(starts)}")

    importance = {}
    if imp_cnt:
        mean_imp = imp_acc / imp_cnt
        importance = {feature_names[i]: float(mean_imp[i]) for i in range(len(feature_names))}
    resid = (fwd - exp_ret)[np.isfinite(exp_ret)]
    wf = WalkForward(probs, exp_ret, p_base, fold_id, folds, importance, train_ranges, {}, resid)
    return wf


def _ens_logloss(fold_probs: dict, y: np.ndarray) -> float:
    ens = np.clip(np.mean(list(fold_probs.values()), axis=0), 1e-4, 1 - 1e-4)
    return float(log_loss(y, ens, labels=[0, 1]))


def _perm_importance_chunk(Xtr, ytr, Xte, yte, params, horizon, seed, rng, base_ll) -> np.ndarray:
    """Increase in OOS log loss when one feature column is shuffled within the test chunk.
    Uses fast models (logit + gb) trained once on the fold's training window."""
    models = [CalibratedModel("logit", params.get("logit", {}), gap=horizon, seed=seed).fit(Xtr, ytr),
              CalibratedModel("gb", params.get("gb", {}), gap=horizon, seed=seed).fit(Xtr, ytr)]

    def ll(Xs):
        p = np.clip(np.mean([m.predict(Xs) for m in models], axis=0), 1e-4, 1 - 1e-4)
        return float(log_loss(yte, p, labels=[0, 1]))

    base = ll(Xte)
    out = np.zeros(Xte.shape[1])
    for j in range(Xte.shape[1]):
        Xp = Xte.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        out[j] = ll(Xp) - base
    return out


def insample_probs(X, y, fwd, scale, horizon, init_train, params, seed=7, cols=None) -> dict[str, np.ndarray]:
    """Models fit on the first training window and scored on those same rows (optimistic by design)."""
    hi = init_train - horizon + 1
    out = {}
    for m in ML_MODELS:
        cm = CalibratedModel(m, params.get(m, {}), gap=horizon, seed=seed, cols=cols).fit(X[:hi], y[:hi])
        out[m] = cm.predict(X[:hi])
    out["ensemble"] = np.mean([out[m] for m in ML_MODELS], axis=0)
    return out


def split_oos(valid_idx: np.ndarray, val_frac: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    """Split OOS row indices chronologically: first part = validation (used for choices),
    last part = held-out test (never used for any choice)."""
    cut = int(len(valid_idx) * val_frac)
    return valid_idx[:cut], valid_idx[cut:]
