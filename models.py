"""Prediction models: calibrated classifiers, a vol-normalised return regressor, and baselines."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ML_MODELS = ["logit", "rf", "gb", "core"]
# Pre-specified (chosen on finance priors BEFORE looking at any results): time-series momentum, trend distance, RSI.
# With overlapping h-bar labels only ~n/h observations are independent, so a 7-feature model has far lower variance
# than a 41-feature one. Selected/rejected by validation like every other model; never hand-tuned on results.
CORE_FEATURES = ["r10", "r20", "r50", "dist_sma20", "dist_sma50", "rsi14", "macd_hist"]
ALL_PROB_MODELS = ["ensemble", *ML_MODELS]
BASELINES = ["momentum", "meanrev", "random"]
MODEL_LABELS = {
    "ensemble": "Ensemble (mean of 4)", "logit": "Logistic regression (all features)", "rf": "Random forest",
    "gb": "Gradient boosting", "core": "Core logit (7 trend/momentum features)", "momentum": "Baseline: momentum", "meanrev": "Baseline: mean-reversion",
    "random": "Baseline: random", "buyhold": "Buy & hold",
}

DEFAULT_PARAMS = {
    "logit": {"C": 0.05},
    "core": {"C": 0.05},
    "rf": {"max_depth": 4, "min_samples_leaf": 40},
    "gb": {"learning_rate": 0.05, "max_iter": 100, "max_depth": 3},
}
PARAM_GRID = {
    "logit": [{"C": 0.003}, {"C": 0.01}, {"C": 0.1}, {"C": 1.0}],
    "core": [{"C": 0.01}, {"C": 0.1}, {"C": 1.0}],
    "rf": [{"max_depth": 3, "min_samples_leaf": 60}, {"max_depth": 5, "min_samples_leaf": 30}],
    "gb": [{"learning_rate": 0.03, "max_iter": 80, "max_depth": 2},
           {"learning_rate": 0.05, "max_iter": 100, "max_depth": 3}],
}


def make_clf(name: str, params: dict | None = None, seed: int = 7, horizon: int = 1):
    p = {**DEFAULT_PARAMS[name], **(params or {})}
    if name in ("logit", "core"):
        if p.get("l1"):   # sparse: drops the many redundant/noisy features when only ~n/h observations are independent
            return make_pipeline(StandardScaler(), LogisticRegression(C=p["C"], penalty="l1", solver="liblinear", max_iter=400))
        return make_pipeline(StandardScaler(), LogisticRegression(C=p["C"], max_iter=400))
    if name == "rf":
        # labels overlap by `horizon` bars, so only ~n/horizon observations are independent; letting each tree see
        # ~2/horizon of the rows keeps trees decorrelated (Lopez de Prado, AFML ch.4) and regularises the forest.
        ms = float(np.clip(2.0 / max(horizon, 1), 0.15, 0.8))
        return RandomForestClassifier(n_estimators=120, max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                      max_features="sqrt", max_samples=ms, n_jobs=1, random_state=seed)
    if name == "gb":
        return HistGradientBoostingClassifier(learning_rate=p["learning_rate"], max_iter=p["max_iter"],
                                              max_depth=p["max_depth"], min_samples_leaf=40, l2_regularization=1.0,
                                              early_stopping=False, random_state=seed)
    raise ValueError(name)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


@dataclass
class CalibratedModel:
    """Classifier + Platt scaling fitted on a chronologically LATER slice of the training window.

    The fit slice and calibration slice are separated by ``gap`` rows so overlapping forward-return
    labels cannot leak between them.
    """
    name: str
    params: dict = field(default_factory=dict)
    gap: int = 1
    seed: int = 7
    cols: list | None = None          # feature names of the FULL matrix (needed by feature-subset models)
    model: object = None
    platt: LogisticRegression | None = None
    calibrated: bool = False
    _idx: list | None = None

    def _sub(self, X: np.ndarray) -> np.ndarray:
        if self.name != "core":
            return X
        if self._idx is None:
            if not self.cols:
                raise ValueError("core model needs feature names (cols=)")
            self._idx = [self.cols.index(c) for c in CORE_FEATURES if c in self.cols] or list(range(X.shape[1]))
        return X[:, self._idx]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CalibratedModel":
        X = self._sub(X)
        n = len(X)
        n_fit = int(n * 0.8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = make_clf(self.name, self.params, self.seed, self.gap)
            lo_end = max(n_fit - self.gap, 20)
            self.model.fit(X[:lo_end], y[:lo_end])
            Xc, yc = X[n_fit:], y[n_fit:]
            if len(yc) >= 60 and len(np.unique(yc)) == 2:
                raw = self.model.predict_proba(Xc)[:, 1]
                self.platt = LogisticRegression(C=10.0, max_iter=200)
                self.platt.fit(_logit(raw).reshape(-1, 1), yc)
                self.calibrated = True
            else:
                # not enough data to calibrate: refit on everything, stay uncalibrated, say so
                self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = self._sub(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = self.model.predict_proba(X)[:, 1]
            if self.calibrated and self.platt is not None:
                return self.platt.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]
            return raw


@dataclass
class ReturnModel:
    """Ridge regression on vol-normalised forward return -> expected return and residual quantiles."""
    alpha: float = 200.0
    scaler: StandardScaler = field(default_factory=StandardScaler)
    ridge: Ridge | None = None

    def fit(self, X: np.ndarray, fwd_ret: np.ndarray, scale: np.ndarray) -> "ReturnModel":
        z = np.clip(fwd_ret / np.maximum(scale, 1e-9), -4, 4)
        self.ridge = Ridge(alpha=self.alpha).fit(self.scaler.fit_transform(X), z)
        return self

    def predict(self, X: np.ndarray, scale: np.ndarray) -> np.ndarray:
        return self.ridge.predict(self.scaler.transform(X)) * scale


def tune(X: np.ndarray, y: np.ndarray, horizon: int, seed: int = 7, cols: list | None = None) -> tuple[dict, dict]:
    """Choose hyper-parameters with purged, chronological CV on the FIRST training window only.

    The grid is deliberately tiny (<=3 candidates per model) and the selection data never overlaps
    the walk-forward out-of-sample region, which is the safeguard against tuning on the test set.
    """
    best: dict = {}
    report: dict = {}
    n_splits = 4 if len(X) >= 400 else 3
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=horizon)
    for name in ML_MODELS:
        scores = []
        for params in PARAM_GRID[name]:
            fold_ll = []
            for tr, va in tscv.split(X):
                if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
                    continue
                m = CalibratedModel(name, params, gap=horizon, seed=seed, cols=cols).fit(X[tr], y[tr])
                fold_ll.append(log_loss(y[va], np.clip(m.predict(X[va]), 1e-4, 1 - 1e-4), labels=[0, 1]))
            scores.append({"params": params, "cv_logloss": float(np.mean(fold_ll)) if fold_ll else float("nan"),
                           "folds": len(fold_ll)})
        valid = [s for s in scores if np.isfinite(s["cv_logloss"])]
        best[name] = min(valid, key=lambda s: s["cv_logloss"])["params"] if valid else DEFAULT_PARAMS[name]
        report[name] = scores
    return best, report


# ----------------------------------------------------------------- baselines
def baseline_prob(name: str, feats: pd.DataFrame, seed: int = 11) -> np.ndarray:
    """Rule-based direction 'probabilities'. They are hard 0.6/0.4 votes, NOT calibrated probabilities;
    they exist so strategy comparisons use identical execution assumptions."""
    z = (feats["r20"] / (feats["rv20"] * np.sqrt(20))).to_numpy()
    if name == "momentum":
        p = np.where(z > 0, 0.6, 0.4)
    elif name == "meanrev":
        p = np.where(z > 0, 0.4, 0.6)
    elif name == "random":
        p = np.random.default_rng(seed).choice([0.4, 0.6], size=len(feats))
    else:
        raise ValueError(name)
    return np.where(np.isfinite(z), p, np.nan)
