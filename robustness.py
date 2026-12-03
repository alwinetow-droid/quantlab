"""Cross-asset / cross-timeframe robustness batch with false-discovery accounting.

One lucky series proves nothing. This runs the identical pipeline over a basket of (symbol, timeframe) pairs and
reports how many produced a 'demonstrated' edge versus how many would be expected by chance. The chance rate is
the validator's *measured* false-positive rate on simulated null markets (server/calibration.json, produced by
scripts/power_study.py); if that file is missing the page says the rate is unmeasured instead of guessing.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import stats as sps

from . import pipeline, providers
from .pipeline import AnalysisError, JOBS, Params, jsonable

CAL_PATH = Path(__file__).resolve().parent / "calibration.json"
MAX_RUNS = 24


def load_calibration() -> dict:
    try:
        return json.loads(CAL_PATH.read_text())
    except (OSError, ValueError):
        return {"available": False}


def _row(sym: str, tf: str, a: pipeline.Analysis) -> dict:
    v = a.payload["validation"]
    ev = v["assessment"]
    st = a.payload["strategies"]["primary"]["test"]
    inf = v["inference"]["test"]
    return {
        "symbol": a.series.symbol, "tf": tf, "kind": a.series.kind, "edge": ev["edge"], "n_pass": ev["n_pass"],
        "n_checks": len(ev["checks"]), "primary": v["primary"], "n_trades": st["n_trades"],
        "test_return": st["total_return"], "buyhold": st["buyhold_return"], "test_sharpe": st["sharpe"],
        "net_bps": st["net_bps_per_trade"], "gross_bps": st["gross_bps_per_trade"],
        "cost_bps": st["cost_bps_per_trade"],
        "brier_skill": v["metrics"][v["primary"]]["test"].get("brier_skill"),
        "perm_p": (inf["permutation"] or {}).get("p_value"), "psr": inf["psr"],
        "signal": a.signal["signal"], "bars": a.payload["meta"]["bars_used"],
    }


def summarise(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    n = len(ok)
    cal = load_calibration()
    out: dict = {"n_ok": n, "n_failed": len(rows) - n}
    if not n:
        return out
    k = sum(r["edge"] == "demonstrated" for r in ok)
    w = sum(r["edge"] == "weak" for r in ok)
    pr = sum(r["edge"] == "predictive" for r in ok)
    out.update({"demonstrated": k, "predictive": pr, "weak": w, "none": n - k - w - pr,
                "positive_test_return_share": float(np.mean([r["test_return"] > 0 for r in ok])),
                "median_net_bps": float(np.median([r["net_bps"] for r in ok if r["net_bps"] is not None] or [0.0])),
                "median_gross_bps": float(np.median([r["gross_bps"] for r in ok if r["gross_bps"] is not None] or [0.0]))})
    summ = cal.get("summary", {})
    null = summ.get("null")
    if null:
        n_null = null["n"]
        # floor at one-half of a single observed false positive so a measured 0% never reads as 'impossible'
        fpr = max(null["demonstrated"], 0.5 / n_null)
        out["null_fpr"] = null["demonstrated"]
        out["null_fpr_n"] = n_null
        out["null_fpr_floor_used"] = fpr
        out["expected_by_chance"] = n * fpr
        out["p_excess"] = float(1 - sps.binom.cdf(k - 1, n, fpr)) if k > 0 else 1.0
        edge_s = summ.get("e25") or summ.get("edge")
        if edge_s:
            out["power_on_planted_edge"] = edge_s["demonstrated"]
    else:
        out["calibration_missing"] = True
    return out


def start(source: str, symbols: list[str], tfs: list[str], base: dict) -> str:
    pairs = [(s.strip(), t) for s in symbols if s.strip() for t in tfs]
    if not pairs:
        raise AnalysisError("Provide at least one symbol and one timeframe.")
    if len(pairs) > MAX_RUNS:
        raise AnalysisError(f"At most {MAX_RUNS} symbol/timeframe combinations per batch (got {len(pairs)}).")
    for _, t in pairs:
        if t not in providers.TF_SECONDS:
            raise AnalysisError(f"Unknown timeframe {t}")
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = {"status": "running", "progress": 0.0, "stage": "Queued", "started": time.time(), "rows": [],
                 "total": len(pairs), "kind": "robustness"}

    def work():
        rows = JOBS[jid]["rows"]
        for i, (sym, tf) in enumerate(pairs):
            JOBS[jid].update(stage=f"{sym} · {tf}  ({i + 1}/{len(pairs)})", progress=i / len(pairs))
            try:
                p = Params(source=source, symbol=sym, tf=tf, fast=True, **base)
                a = pipeline.run_analysis(p)
                rows.append(jsonable(_row(sym, tf, a)))
            except (providers.DataError, AnalysisError) as e:
                rows.append({"symbol": sym, "tf": tf, "error": str(e)})
            except Exception as e:  # noqa: BLE001
                rows.append({"symbol": sym, "tf": tf, "error": f"Internal error: {e}"})
            JOBS[jid]["summary"] = jsonable(summarise(rows))
        JOBS[jid].update(status="done", progress=1.0, stage="Done")

    pipeline.EXECUTOR.submit(work)
    return jid
