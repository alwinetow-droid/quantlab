"""In-browser adapter: runs inside Pyodide in a Web Worker and replaces the FastAPI transport.

web/worker.js calls handle(method, path, body_json) and gets (status, json_text) back. Pyodide has no threads, so jobs
run synchronously inside the call and push progress to the page through postMessage as they go.
"""
from __future__ import annotations

import json
import re

import js
from pyodide.ffi import to_js

from . import pipeline


class _Sync:
    """Stand-in for ThreadPoolExecutor: run the job now, on the worker's only thread."""
    def submit(self, fn, *a, **k):
        fn(*a, **k)


def _push(jid: str, j: dict) -> None:
    msg = {"type": "job", "id": jid, "data": json.dumps(pipeline.jsonable(j))}
    js.postMessage(to_js(msg, dict_converter=js.Object.fromEntries))


class _Job(dict):
    def __init__(self, jid: str, d: dict):
        super().__init__(d)
        self.jid = jid
        _push(jid, self)

    def __setitem__(self, k, v):
        super().__setitem__(k, v)
        _push(self.jid, self)

    def update(self, *a, **k):
        super().update(*a, **k)
        _push(self.jid, self)


class _Jobs(dict):
    def __setitem__(self, jid, v):
        super().__setitem__(jid, _Job(jid, v))


# Must be patched before `api` imports robustness, which binds JOBS at import time.
pipeline.EXECUTOR = _Sync()
pipeline.JOBS = _Jobs()

from . import api, providers  # noqa: E402


def _csv(d: dict) -> dict:
    return api.analyze_csv(d["csv_text"].encode("utf-8"), d.get("name", "MYDATA"), d.get("tf", "1d"),
                           int(d.get("horizon", 5)), d.get("market", "equity"), float(d.get("fee_bps", 5)),
                           float(d.get("spread_bps", 4)), float(d.get("slip_bps", 2)))


def _config(_d: dict) -> dict:
    c = api.config()
    for s in c["sources"]:
        if s["id"] == "yahoo":
            s["label"] += ", often CORS-blocked"
    return c


ROUTES = {
    ("GET", "/api/config"): _config,
    ("POST", "/api/analyze"): api.analyze,
    ("POST", "/api/analyze/csv"): _csv,
    ("POST", "/api/robustness"): api.robust,
    ("POST", "/api/lab/backtest"): api.lab,
    ("POST", "/api/signals/log"): api.log_signal,
    ("GET", "/api/signals"): lambda _d: api.list_signals(),
    ("POST", "/api/signals/refresh"): api.refresh_signals,
}
PARAM_ROUTES = [("GET", re.compile(r"^/api/jobs/(\w+)$"), lambda m, _d: api.job(m)),
                ("GET", re.compile(r"^/api/analysis/(\w+)$"), lambda m, _d: api.analysis(m))]


def _dispatch(method: str, path: str, d: dict):
    fn = ROUTES.get((method, path))
    if fn:
        return fn(d)
    for meth, rx, f in PARAM_ROUTES:
        m = rx.match(path)
        if meth == method and m:
            return f(m.group(1), d)
    raise api.ApiError(404, f"No such endpoint {method} {path}")


def handle(method: str, path: str, body: str):
    try:
        out = _dispatch(method, path, json.loads(body) if body else {})
        return 200, json.dumps(pipeline.jsonable(out))
    except api.ApiError as e:
        return e.status, json.dumps({"detail": str(e)})
    except (providers.DataError, pipeline.AnalysisError) as e:
        return 400, json.dumps({"detail": str(e)})
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        return 500, json.dumps({"detail": f"Internal error: {e}"})
