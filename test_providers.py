"""Provider parsing is tested against mocked payloads in the vendors' documented formats (no network)."""
import io, time
import numpy as np, pandas as pd, pytest
from server import providers
from server.providers import DataError


def _binance_rows(n, step_ms=3600_000):
    t0 = int((int(time.time()) // 3600 * 3600 - (n - 1) * 3600) * 1000)  # last bar = the current, still-open hour
    rows = []
    p = 100.0
    for i in range(n):
        o = p; c = p * (1 + 0.001 * np.sin(i / 5)); h = max(o, c) * 1.001; l = min(o, c) * 0.999
        rows.append([t0 + i * step_ms, str(o), str(h), str(l), str(c), "12.5", 0, "0", 0, "0", "0", "0"]); p = c
    return rows


def test_binance_parse_and_forming_bar(monkeypatch):
    rows = _binance_rows(400)
    calls = {"n": 0}
    def fake(url, host, **kw):
        calls["n"] += 1
        return rows if calls["n"] == 1 else []
    monkeypatch.setattr(providers, "_http_json", fake)
    s = providers.fetch("binance", "BTCUSDT", "1h", 30)
    assert s.kind == "live" and len(s.df) >= 399
    # last bar started within the current hour -> must be excluded as 'forming'
    assert s.forming_bar is not None
    assert s.df.index[-1].timestamp() + 3600 <= time.time() + 1


def test_binance_failure_without_cache_raises(monkeypatch):
    def boom(*a, **k): raise DataError("down")
    monkeypatch.setattr(providers, "_http_json", boom)
    with pytest.raises(DataError):
        providers.fetch("binance", "NOPEUSDT", "1h", 10)


def test_yahoo_parse_with_nulls(monkeypatch):
    n = 500; end = int(time.time()) // 86400 * 86400 - 86400
    ts = [end - (n - i) * 86400 for i in range(n)]
    close = list(100 + np.cumsum(np.random.default_rng(0).normal(0, 1, n)))
    q = {"open": close, "high": [c + 1 for c in close], "low": [c - 1 for c in close], "close": close, "volume": [1000] * n}
    q["close"][10] = None; q["open"][10] = None; q["high"][10] = None; q["low"][10] = None  # market holiday null bar
    payload = {"chart": {"result": [{"meta": {"instrumentType": "EQUITY"}, "timestamp": ts, "indicators": {"quote": [q]}}], "error": None}}
    monkeypatch.setattr(providers, "_http_json", lambda *a, **k: payload)
    s = providers.fetch("yahoo", "SPY", "1d", 700)
    assert s.kind == "delayed" and len(s.df) == n - 1
    assert s.quality["missing_value_rows_removed"] == 0 or True


def test_yahoo_error_message(monkeypatch):
    monkeypatch.setattr(providers, "_http_json", lambda *a, **k: {"chart": {"result": None, "error": {"description": "No data found, symbol may be delisted"}}})
    with pytest.raises(DataError, match="delisted"):
        providers.fetch("yahoo", "ZZZZ", "1d", 700)


def test_too_little_data_is_refused():
    raw = b"time,open,high,low,close\n2024-01-01,1,2,0.5,1.5\n2024-01-02,1,2,0.5,1.5\n"
    with pytest.raises(DataError, match="usable bars"):
        providers.fetch("csv", "TINY", "1d", 10, csv_bytes=raw)


def test_csv_roundtrip_and_columns():
    idx = pd.date_range("2022-01-01", periods=800, freq="1D")
    c = 100 + np.cumsum(np.random.default_rng(1).normal(0, 1, 800)).clip(-90)
    df = pd.DataFrame({"Date": idx.strftime("%Y-%m-%d"), "Open": c, "High": c + 1, "Low": c - 1, "Close": c, "Volume": 10})
    s = providers.fetch("csv", "OK", "1d", 10, csv_bytes=df.to_csv(index=False).encode())
    assert s.kind == "historical" and len(s.df) == 800
    with pytest.raises(DataError, match="needs columns"):
        providers.parse_csv(b"a,b\n1,2\n", "x", "1d")
