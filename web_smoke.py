"""Smoke test for the static build: serve ./site, run a simulated analysis in headless Chromium, check the result."""
import functools, http.server, sys, threading, time
from pathlib import Path
from playwright.sync_api import sync_playwright

site = Path(__file__).resolve().parent.parent / "site"
H = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
H.func.log_message = lambda *a: None
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8766), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1400, "height": 900}); errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    t0 = time.time()
    pg.goto("http://127.0.0.1:8766/")
    pg.wait_for_function("document.querySelectorAll('#f-source option').length>0 || !document.querySelector('#error').hidden", timeout=240000)
    print("engine ready after %.1fs" % (time.time() - t0), "| error box:", pg.inner_text("#error")[:300] if not pg.eval_on_selector("#error", "e=>e.hidden") else "none")
    t1 = time.time()
    pg.click("#demo")
    pg.wait_for_selector("#banner .banner", timeout=300000)
    print("analysis took %.1fs" % (time.time() - t1))
    banner = pg.inner_text("#banner"); assert "SIMULATED" in banner, banner
    pg.click("nav >> text=Validation"); pg.wait_for_timeout(1000)
    txt = pg.inner_text("#tab-validation").upper()
    assert "EDGE CHECKLIST" in txt, txt[:300]

    # Strategy lab, signal log (persisted in IndexedDB across a reload) and the robustness batch
    pg.click("nav >> text=Strategy lab"); pg.wait_for_timeout(500)
    lab_btn = pg.query_selector("#l-run") or pg.query_selector("text=Run backtest")
    lab_btn.click(); pg.wait_for_selector("#tab-lab .metric, #tab-lab .kpi, #tab-lab table", timeout=240000)
    print("lab ok")
    pg.click("nav >> text=Dashboard")
    log_btn = pg.query_selector("#log-sig")
    if log_btn:
        log_btn.click(); pg.wait_for_timeout(3000)
        pg.reload(); pg.wait_for_function("document.querySelectorAll('#f-source option').length>0", timeout=240000)
        pg.click("nav >> text=Signal log"); pg.wait_for_timeout(2500)
        sig = pg.inner_text("#tab-signals"); print("signal log after reload:", sig[:120].replace("\n", " | "))
    pg.click("nav >> text=Robustness"); pg.fill("#rb-symbols", "S1,S2"); pg.click("#rb-run")
    pg.wait_for_function("document.querySelector('#rb-status').textContent.startsWith('Finished')", timeout=400000)
    print("robustness:", pg.inner_text("#rb-status"))
    pg.screenshot(path="/tmp/web_smoke.png", full_page=True)
    print("OK |", banner[:50].replace("\n", " "), "| page errors:", errs)
    b.close()
sys.exit(1 if errs else 0)
