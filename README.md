# QuantLab — market research terminal

A walk-forward-validated prediction and backtesting platform. It is built to *refuse* to trade when it cannot show an
out-of-sample edge.

## Run
```bash
pip install fastapi "uvicorn[standard]" numpy pandas scikit-learn scipy pytest httpx
python -m uvicorn server.main:app --port 8000      # then open http://localhost:8000
python -m pytest tests -q                          # leakage / backtest / provider tests
```
Click **Run demo** for an offline simulated market, or choose Binance / Yahoo / your own CSV
(`time, open, high, low, close[, volume]`).

## Data sources (and what each one is labelled)
| Source | Label | Notes |
|---|---|---|
| Binance REST | LIVE | open bar shown hollow, never modelled |
| Yahoo Finance (unofficial) | DELAYED | ~15 min delay for equities, unadjusted prices, limited intraday history |
| CSV upload | HISTORICAL | your data, your responsibility |
| Simulated | SIMULATED | random process; for exercising the pipeline only |
| Stored candles after a failed fetch | CACHED / STALE | shown in red |

**TradingView** has no public data API, so it cannot feed a model; QuantLab does not scrape it. Macro/event data is not integrated.

## Run it as a static website (no server, no install)
The same engine also runs entirely in the browser: Python (numpy, pandas, scipy, scikit-learn) executes in a Web Worker through
[Pyodide](https://pyodide.org), so any static host works, including GitHub Pages.

    python scripts/build_site.py --download     # builds ./site (downloads the Pyodide release once; stdlib only)
    python -m http.server -d site 8000          # then open http://localhost:8000  (a file:// URL will not work)
    python scripts/web_smoke.py                 # optional: headless-Chromium end-to-end check of the built site

**GitHub Pages:** push this repo to GitHub, set Settings > Pages > Source to "GitHub Actions"; `.github/workflows/pages.yml`
builds and deploys on every push to `main`. Or upload the prebuilt `site/` folder to any static host.

What differs from the server build, measured in headless Chromium: ~13 s to start the engine (local files, cached afterwards),
~22 s for a full analysis (about 2x slower than native). First visit downloads ~40 MB. The signal log is stored in the browser
(IndexedDB), so it is per browser and is lost if site data is cleared. Jobs run one at a time on a single thread; the page stays
responsive. Exchange data is fetched by the browser itself: Binance public endpoints allow cross-origin requests (not tested from
the build sandbox), Yahoo generally does not, so use a CSV for equities if Yahoo fails. Some company networks block these hosts.

## Themes and accessibility
Six switchable colour themes (header > Appearance; saved in the browser; first visit follows the OS light/dark and high-contrast
setting): **Midnight** (default), **Paper** (light), **Nord**, **Solarized Dark**, **Colour-blind safe** (Okabe-Ito blue/orange in place
of green/red) and **High contrast** (WCAG AAA). Nord, Solarized and Okabe-Ito are established palettes; a few of their colours are
lightened here so every text pair clears WCAG AA (4.5:1; 7:1 in High contrast) and form borders and the focus ring clear 3:1.
`tests/test_themes.py` parses the real stylesheet and enforces this, including status colours on their own tinted chips and
red/green separation under simulated protan/deutan vision, so a palette edit cannot silently regress. All colours (including the
canvas charts) come from CSS variables, so a theme switch repaints everything.
Also: a plain-English **Guide** (glossary) and onboarding steps, a keyboard-reachable Appearance menu (Esc closes), labelled landmarks
and tab panels, a heading outline, keyboard-focusable scrolling tables, live-region progress and a chart summary for screen readers.
Checked with axe-core (WCAG 2.0/2.1/2.2 A/AA + best practice) on the Dashboard and Validation tabs and the Guide in all six themes:
0 violations. Not yet audited: Strategy lab, Robustness and Signal log tabs, and the canvas charts themselves (no per-candle
screen-reader data; the same numbers appear in the panels beside the chart).

## Layout
`server/api.py` transport-independent handlers (FastAPI in `main.py`, Pyodide in `web_api.py`) · `server/providers.py` ingestion · `features.py` features, regimes, S/R · `models.py` models/baselines/calibration ·
`validation.py` walk-forward + metrics · `backtest.py` execution, Monte Carlo, sensitivity · `signals.py` NO TRADE gate +
append-only lifecycle · `stats.py` PSR/DSR/bootstrap/permutation · `robustness.py` batch FDR · `pipeline.py` orchestration · `storage.py` SQLite · `main.py` API · `web/` UI.

## Validation protocol
Labels: fixed-horizon sign (default) or triple-barrier (±2 ATR first touch). Training rows are purged so each label is resolved
before the first prediction it influences. Models: logit, RF, GB, a 7-feature "core" trend/momentum logit (parsimony matters at low
SNR with ~n/h effective samples), mean ensemble, plus baselines. Validation (first 60% of OOS) selects model and entry threshold by
trade t-stat; the held-out test (last 40%) selects nothing. Probabilities are Platt-calibrated on a later, gap-separated slice.

Inference on the held-out test: stationary block-bootstrap CI of per-trade return, Probabilistic Sharpe, **Deflated Sharpe** over every
(model x threshold) trial, a circular-shift permutation test of strategy return, and a rank-IC circular-shift test. Verdict tiers:
`demonstrated` (info present and tradable after costs) / `predictive` (information, but not monetisable after costs) / `weak` / `none`.
Only `demonstrated` can unlock LONG/SHORT; everything else is NO TRADE. The UI also shows edge-vs-cost per trade, breakeven cost
multiple, rolling-skill decay monitor and per-fold skill. Strategy Lab supports risk or fractional-Kelly sizing (Kelly on
P(target before stop), shrunk toward the gambler's-ruin baseline, net of costs) and reports bootstrap/PSR/permutation results
(not corrected for the parameters you tried).

## Validating the validator
`scripts/power_study.py` runs the whole pipeline on simulated nulls and on markets with a planted persistent drift, and
`server/calibration.json` ships the result with provenance. Exploration seeds (n=16/kind) and separate confirmation seeds (offset 100):

| simulated market | demonstrated (explore / confirm) |
|---|---|
| null (no edge) | 0/16 / 0/16 (no demonstrated or predictive) |
| weak planted edge (0.12) | 0% / 0% |
| medium (0.25) | 62% / 44% (+25-31% predictive) |
| strong (0.50) | 94% / 94% |

These are simulated-market rates (n=16, so wide intervals), not claims about real markets. The Robustness tab uses the measured
null rate to say how many "demonstrated" results a basket would produce by chance (binomial excess p-value), floored at half an observation.

## Known limitations
* Bar-based backtests: intrabar order is unknown (stop assumed first), no order-book impact, no funding/borrow costs.
* Walk-forward overlap makes OOS metrics autocorrelated; block bootstrap slightly under-covers on short samples.
* Weak edges (strength ~0.12) are undetectable at these sample sizes and are not tradable after ~22 bps round-trip costs; the system says NO TRADE rather than guess.
* DSR counts only the model x threshold trials the pipeline itself ran, not the researcher's own tweaking.
* Mean per-run bps in the study is outlier-sensitive (one null run had +1162 bps on a few trades); use medians.
* Passing the checklist is evidence, not proof; regimes change. Live exchange fetches could not be tested from the build sandbox (mocked-payload tests only).
* Set `OMP_NUM_THREADS=1` (done by default in `server/__init__.py`) to avoid thread oversubscription.
