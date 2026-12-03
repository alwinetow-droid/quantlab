/* QuantLab front-end. Vanilla JS, no build step. All numbers shown come from the API; nothing is invented here. */
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const S = { cfg: null, a: null, chart: null, tf: "1h", charts: {}, labCount: 0, lastLab: null };
  const NA = "—";
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
 
  const rgba = (n, al) => `rgba(${css(n)},${al})`;
  const modelCols = () => ({ ensemble: css("--text"), logit: css("--m-logit"), core: css("--m-core"), rf: css("--m-rf"), gb: css("--m-gb"), momentum: css("--up"), meanrev: css("--down"), random: css("--text-3") });
  const pct = (v, d = 1) => (v == null || !isFinite(v) ? NA : (v * 100).toFixed(d) + "%");
  const spct = (v, d = 2) => (v == null || !isFinite(v) ? NA : (v >= 0 ? "+" : "") + (v * 100).toFixed(d) + "%");
  const num = (v, d = 2) => (v == null || !isFinite(v) ? NA : Number(v).toFixed(d));
  const cls = (v) => (v == null ? "" : v > 0 ? "pos" : v < 0 ? "neg" : "");
  const price = (v) => (v == null ? NA : QL.fmtPrice(v));
  const when = (t) => QL.fmtTime(t, 60, true) + " UTC";

  function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("on"); clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.remove("on"), 3200); }
  async function api(path, opts) {
    if (window.QLWeb) return QLWeb.api(path, opts);
    let r;
    try { r = await fetch(path, opts); } catch (e) { throw new Error("Cannot reach the QuantLab server. Is it still running?"); }
    let body = null; try { body = await r.json(); } catch (e) { /* non-JSON */ }
    if (!r.ok) throw new Error((body && (body.detail?.[0]?.msg || body.detail)) || `Request failed (${r.status})`);
    return body;
  }
  const post = (p, b) => api(p, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) });

  /* ---------------------------------------------------------------- setup */
  async function init() {
    initAppearance();
    if (window.QLWeb) {
      $("#empty").hidden = true; $("#loading").hidden = false;
      QLWeb.onBoot = (f, m) => { if (f < 0) showError("The in-browser engine could not start", m); else stage(f, m); };
      QLWeb.onJob = (j) => {
        if (j.kind === "robustness") { $("#rb-status").textContent = j.stage; $("#progress i").style.width = Math.round((j.progress || 0) * 100) + "%"; renderRobust(j); }
        else stage(j.progress || 0, j.stage || "Working");
      };
    }
    try { S.cfg = await api("/api/config"); } catch (e) { return showError("Server unavailable", e.message); }
    finally { if (window.QLWeb) { $("#loading").hidden = true; $("#empty").hidden = !!S.a; $("#progress i").style.width = "0"; } }
    const src = $("#f-source"); src.innerHTML = S.cfg.sources.map((s) => `<option value="${s.id}">${esc(s.label)}</option>`).join("");
    $("#f-tf").innerHTML = S.cfg.timeframes.map((t) => `<button type="button" role="radio" data-v="${t}" aria-checked="false">${t}</button>`).join("");
    setTf("1h");
    src.addEventListener("change", onSource); onSource();
    $("#f-tf").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setTf(b.dataset.v); });
    $("#controls").addEventListener("submit", (e) => { e.preventDefault(); run(); });
    $("#demo").addEventListener("click", () => { $("#f-source").value = "simulated"; onSource(); run(); });
    $$(".tabs button").forEach((b) => b.addEventListener("click", () => tab(b.dataset.tab)));
    $$(".tabs button").forEach((b) => b.addEventListener("keydown", (e) => { const bs = $$(".tabs button"), i = bs.indexOf(b); if (e.key === "ArrowRight") bs[(i + 1) % bs.length].focus(); if (e.key === "ArrowLeft") bs[(i - 1 + bs.length) % bs.length].focus(); }));
    initLab(); initSignals(); initRobust();
    document.addEventListener("click", (e) => { const a = $("#adv"); if (a.open && !a.contains(e.target)) a.open = false; });
  }
  function setTf(t) { S.tf = t; $$("#f-tf button").forEach((b) => { const on = b.dataset.v === t; b.classList.toggle("on", on); b.setAttribute("aria-checked", on); }); }
  function onSource() {
    const id = $("#f-source").value, s = S.cfg.sources.find((x) => x.id === id);
    $("#symbols").innerHTML = s.presets.map((p) => `<option value="${p}">`).join("");
    if (!s.presets.includes($("#f-symbol").value) && s.presets.length) $("#f-symbol").value = s.presets[0];
    $("#csv-box").hidden = id !== "csv";
    if (id === "csv") { $("#f-symbol").value = "MYDATA"; $("#adv").open = true; }
    if (id === "yahoo" && ["1m", "5m", "15m", "30m"].includes(S.tf)) setTf("1d");
    if (id === "yahoo" && +$("#f-days").value < 300) $("#f-days").value = 700;
    if (id.startsWith("simulated")) $("#f-days").value = Math.min(+$("#f-days").value, 400);
    $("#rb-symbols").value = RB_DEFAULTS[id] || "";
  }

  /* ---------------------------------------------------------------- appearance */
  const THEMES = [
    ["midnight", "Midnight", "Dark · charcoal with emerald and rose. The default."],
    ["paper", "Paper", "Light · warm paper with deep ink. Best in bright rooms."],
    ["nord", "Nord", "Dark · cool arctic blues; a long-established low-glare palette."],
    ["solarized", "Solarized Dark", "Dark · Solarized hues, designed around balanced contrast."],
    ["cvd", "Colour-blind safe", "Dark · blue and orange instead of green and red (Okabe–Ito)."],
    ["contrast", "High contrast", "Black and white with bold colours; passes WCAG AAA."],
  ];
  function repaint() {   // charts and canvases read their colours at draw time, so redraw them after a theme change
    if (!S.a) return;
    const cur = $(".tabs [aria-selected=true]").dataset.tab;
    chart(); tab("validation"); validation();
    if (S.lastLab) { tab("lab"); renderLab(S.lastLab); }
    tab(cur);
  }
  function setTheme(t, save = true) {
    document.documentElement.dataset.theme = t;
    if (save) { try { localStorage.setItem("ql-theme", t); } catch (e) { /* private mode: keep it for this visit only */ } }
    repaint();
  }
  function initAppearance() {
    const cur = document.documentElement.dataset.theme;
    $("#themes").innerHTML = THEMES.map(([id, name, desc]) => `<label class="theme-opt"><input type="radio" name="theme" value="${id}" ${id === cur ? "checked" : ""}><span class="sw" data-theme="${id}" aria-hidden="true"><i></i><i></i><i></i><i></i></span><span class="tx"><b>${name}</b><small>${desc}</small></span></label>`).join("");
    $("#themes").addEventListener("change", (e) => setTheme(e.target.value));
    const g = $("#guide");
    ["#guide-open", "#guide-open-2"].forEach((s) => $(s).addEventListener("click", () => g.showModal()));
    g.addEventListener("click", (e) => { if (e.target === g) g.close(); });   // click on the backdrop closes it
    document.addEventListener("click", (e) => $$("details.adv[open]").forEach((d) => { if (!d.contains(e.target)) d.open = false; }));
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") $$("details.adv[open]").forEach((d) => { d.open = false; d.querySelector("summary").focus(); }); });
    $$(".tabs button").forEach((b) => { b.id = "tabbtn-" + b.dataset.tab; b.setAttribute("aria-controls", "tab-" + b.dataset.tab); });
    $$(".tabpane").forEach((p) => { p.setAttribute("role", "tabpanel"); p.setAttribute("aria-labelledby", "tabbtn-" + p.id.slice(4)); });
  }
  function tab(name) {
    $$(".tabs button").forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === name));
    $$(".tabpane").forEach((p) => (p.hidden = p.id !== "tab-" + name));
    if (name === "signals") loadSignals();
    requestAnimationFrame(() => { S.chart && S.chart.resize(); Object.values(S.charts).forEach((c) => c.resize && c.resize()); });
  }

  /* ------------------------------------------------------------ run + poll */
  function showError(title, msg) { const e = $("#error"); e.hidden = false; e.innerHTML = `<h3>${esc(title)}</h3><p>${esc(msg)}</p>`; }
  function setBusy(on) { $("#run").disabled = on; $("#demo").disabled = on; $("#progress").classList.toggle("on", on); if (!on) $("#progress i").style.width = "0"; }

  async function run() {
    $("#error").hidden = true; $("#empty").hidden = true; $("#loading").hidden = false;
    $$(".tabpane").forEach((p) => (p.hidden = true));
    setBusy(true); stage(0.01, "Submitting");
    const base = {
      source: $("#f-source").value, symbol: $("#f-symbol").value.trim(), tf: S.tf, days: +$("#f-days").value, horizon: +$("#f-horizon").value,
      fee_bps: +$("#f-fee").value, spread_bps: +$("#f-spread").value, slip_bps: +$("#f-slip").value,
      window: $("#f-window").value ? +$("#f-window").value : null, ref_symbol: $("#f-ref").value.trim() || null,
      label: $("#f-label").value,
    };
    try {
      let job;
      if (base.source === "csv") {
        const f = $("#f-csv").files[0]; if (!f) throw new Error("Choose a CSV file first (columns: time, open, high, low, close, volume).");
        const fd = new FormData(); fd.append("file", f); fd.append("name", base.symbol); fd.append("tf", base.tf); fd.append("horizon", base.horizon);
        fd.append("fee_bps", base.fee_bps); fd.append("spread_bps", base.spread_bps); fd.append("slip_bps", base.slip_bps);
        job = await api("/api/analyze/csv", { method: "POST", body: fd });
      } else job = await post("/api/analyze", base);
      const id = await poll(job.job_id);
      S.a = await api("/api/analysis/" + id);
      S.labCount = 0; S.lastLab = null;
      render();
    } catch (e) {
      $("#loading").hidden = true; showError("Analysis could not be completed", e.message);
      if (!S.a) $("#empty").hidden = false;
      else { $("#tab-dashboard").hidden = false; }
    } finally { setBusy(false); }
  }
  function stage(f, s) { $("#load-stage").textContent = s; $("#progress i").style.width = Math.round(f * 100) + "%"; }
  async function poll(id) {
    for (;;) {
      const j = await api("/api/jobs/" + id);
      stage(j.progress || 0, j.stage || "Working");
      if (j.status === "done") return j.analysis_id;
      if (j.status === "error") throw new Error(j.error || "Unknown error");
      await new Promise((r) => setTimeout(r, 450));
    }
  }

  /* --------------------------------------------------------------- render */
  function render() {
    $("#loading").hidden = true; $("#empty").hidden = true;
    tab("dashboard");   // show first so canvases measure a real width
    banner(); overview(); chart(); prediction(); explain(); feed(); perf(); validation(); labReset();
  }
  function banner() {
    const m = S.a.meta, o = S.a.overview, k = m.kind, el = $("#banner");
    const age = o.freshness.age_seconds, ageTxt = age == null ? "" : age < 120 ? "just now" : age < 7200 ? Math.round(age / 60) + " min ago" : age < 172800 ? Math.round(age / 3600) + " h ago" : Math.round(age / 86400) + " d ago";
    const msgs = {
      simulated: m.source === "simulated_edge"
        ? ["sim", "SIMULATED · PLANTED EDGE", "A small persistent drift was deliberately planted. This source exists only to test whether the validator can detect a real edge. It is not evidence about real markets."]
        : ["sim", "SIMULATED DATA", "Generated by a random process, not a market. Results show how the pipeline behaves, not how markets behave."],
      live: ["live", "LIVE", `Exchange feed via ${m.source}. Last closed bar ${ageTxt}. The open bar is shown hollow and is never used for modelling.`],
      delayed: ["delayed", "DELAYED", `${m.source} data, typically ~15 min late for equities. Last closed bar ${ageTxt}.`],
      historical: ["delayed", "HISTORICAL", "User-supplied file. Not a live feed."],
      cached: ["stale", "CACHED / STALE", "The live source failed; showing stored candles that may be out of date."],
    }[k] || ["delayed", k.toUpperCase(), ""];
    let html = `<div class="banner ${msgs[0]}"><b>${msgs[1]}</b><span>${esc(msgs[2])}</span></div>`;
    const extra = (m.notes || []).filter((n) => !/^Exchange REST|^SIMULATED/.test(n));
    if (extra.length) html += `<div class="banner delayed"><span>${extra.map(esc).join(" · ")}</span></div>`;
    if (m.quality && (m.quality.duplicates_removed || m.quality.invalid_ohlc_rows_removed || m.quality.gaps_over_3x))
      html += `<div class="banner delayed"><span>Data cleaning: ${m.quality.duplicates_removed || 0} duplicate, ${m.quality.invalid_ohlc_rows_removed || 0} invalid, ${m.quality.missing_value_rows_removed || 0} missing-value bars removed; ${m.quality.gaps_over_3x || 0} gaps &gt;3× the bar length.</span></div>`;
    el.innerHTML = html;
  }
  function overview() {
    const o = S.a.overview, p = S.a.params, m = S.a.meta, reg = o.regime;
    const regCls = reg === "uptrend" ? "up" : reg === "downtrend" ? "down" : reg === "high-vol" ? "warn" : "";
    const fr = o.freshness;
    $("#overview").innerHTML = `
      <div class="ov price"><div class="k">${esc(m.symbol)} · ${esc(p.tf)} · ${esc(m.source)}</div><div class="v ${cls(o.chg_bar)}" id="ov-price">${price(o.price)}</div><div class="s"><span class="${cls(o.chg_bar)}">${spct(o.chg_bar)}</span> last bar · <span class="${cls(o.chg_period)}">${spct(o.chg_period)}</span> ${o.period_label}</div></div>
      <div class="ov"><div class="k">Volume (last bar)</div><div class="v">${compact(o.volume)}</div><div class="s">${num(o.volume_z, 1)}σ vs 20-bar avg${Math.abs(o.volume_z) > 2 ? " · anomaly" : ""}</div></div>
      <div class="ov"><div class="k">Volatility (ann.)</div><div class="v">${pct(o.volatility_ann, 0)}</div><div class="s">ATR ${price(o.atr)} · ${pct(o.atr_pct, 2)}</div></div>
      <div class="ov"><div class="k">Regime</div><div class="v"><span class="chip ${regCls}">${esc(reg)}</span></div><div class="s">trailing statistics only</div></div>
      <div class="ov"><div class="k">Data freshness</div><div class="v"><span class="chip ${fr.fresh ? (fr.kind === "simulated" ? "warn" : "up") : "down"}"><i class="dot"></i>${fr.kind}</span></div><div class="s">${fr.fresh ? "fresh" : "stale"} · ${QL.fmtTime(Date.parse(fr.last_bar) / 1000, 60, false)}</div></div>
      <div class="ov"><div class="k">Bars modelled</div><div class="v">${m.bars_used.toLocaleString()}</div><div class="s">${m.features} features</div></div>`;
    const el = $("#ov-price"); el.classList.add("flash");
  }
  const compact = (v) => (v == null ? NA : Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 2 }).format(v));

  /* ---------------------------------------------------------------- chart */
  function chart() {
    const host = $("#chart-host"), c = S.a.chart, sg = S.a.signal;
    host.setAttribute("aria-label", `Candlestick chart of ${S.a.meta.symbol}, ${S.a.params.tf}. Current signal: ${sg.signal}. Use the layer buttons above to toggle overlays; the numbers are repeated in the panels beside it.`);
    if (!S.chart) {
      S.chart = new QL.CandleChart(host, { volume: true, rsi: true });
      const defs = [["sma20", "SMA 20"], ["sma50", "SMA 50"], ["bb", "Bollinger"], ["zones", "S/R zones"], ["markers", "OOS trades"], ["forecast", "Forecast range"], ["levels", "Signal levels"]];
      $("#layer-chips").innerHTML = defs.map(([k, l]) => `<button type="button" data-k="${k}" class="${S.chart.layers[k] ? "on" : ""}" aria-pressed="${!!S.chart.layers[k]}">${l}</button>`).join("");
      $("#layer-chips").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; const k = b.dataset.k, v = !S.chart.layers[k]; S.chart.setLayers({ [k]: v }); b.classList.toggle("on", v); b.setAttribute("aria-pressed", v); });
    }
    const levels = [], trade = sg.signal !== "NO TRADE";
    let zoneBox = null;
    if (trade) {
      zoneBox = { lo: sg.entry_zone[0], hi: sg.entry_zone[1], color: sg.signal === "LONG" ? rgba("--up-rgb", .14) : rgba("--down-rgb", .14) };
      levels.push({ price: sg.stop_loss, color: css("--down"), label: "STOP " + price(sg.stop_loss) });
      sg.take_profit.forEach((t, i) => levels.push({ price: t, color: css("--up"), label: `TP${i + 1} ${price(t)}` }));
      levels.push({ price: (sg.entry_zone[0] + sg.entry_zone[1]) / 2, color: css("--text-2"), label: "ENTRY", dash: [2, 3] });
    }
    S.chart.setData({ candles: c.candles, tf: c.tf_seconds, sma20: c.sma20, sma50: c.sma50, bb_up: c.bb_up, bb_lo: c.bb_lo, rsi: c.rsi, markers: c.markers, cone: c.cone, zones: c.zones, forming: c.forming, levels, zoneBox });
  }

  /* ----------------------------------------------------------- prediction */
  function prediction() {
    const sg = S.a.signal, lv = S.a.live, p = S.a.params, ev = S.a.validation.assessment;
    const word = sg.signal === "NO TRADE" ? "No trade" : sg.signal === "LONG" ? "Long" : "Short";
    const k = sg.signal.replace(" ", "");
    const gradeCls = ev.edge === "demonstrated" ? "up" : ev.edge === "weak" || ev.edge === "predictive" ? "warn" : "down";
    const upPct = lv.p_up * 100;
    const rg = lv.range_log || [null, null];
    const exp = sg.expected_move_pct, mc = sg.mc;
    let body = `
      <div class="sig-head"><div><div class="muted">Signal for ${esc(S.a.meta.symbol)} · ${esc(p.tf)} · ${p.horizon}-bar horizon</div><div class="sig-word ${k}">${word}</div>
      <div class="sig-sub">${sg.signal === "NO TRADE" ? "Model leans " + sg.model_lean.toLowerCase() + ", but conditions do not justify a position." : "Generated " + when(sg.created_ts) + ""}</div></div>
      <span class="chip ${gradeCls}" title="Based on measured out-of-sample results">${esc(sg.model_confidence.evidence_grade)}</span></div>
      <div class="probbar" aria-hidden="true"><i class="d" style="width:${100 - upPct}%"></i><i class="u" style="width:${upPct}%"></i></div>
      <div class="probnums"><span class="neg">${(100 - upPct).toFixed(1)}% down</span><span class="pos">${upPct.toFixed(1)}% up</span></div>
      <dl class="kv">
        <dt>Expected return (${p.horizon} bars)</dt><dd class="${cls(exp)}">${spct(exp)}</dd>
        <dt>80% prediction range</dt><dd>${rg[0] == null ? NA : spct(Math.expm1(rg[0] + (Math.log(1 + (exp || 0)))))} to ${rg[1] == null ? NA : spct(Math.expm1(rg[1] + Math.log(1 + (exp || 0))))}</dd>
        <dt>Expected volatility (ann.)</dt><dd>${pct(S.a.overview.volatility_ann, 0)}</dd>
        <dt>Model agreement</dt><dd>${esc(sg.model_confidence.agreement)}</dd>
        <dt>Calibration error (ECE)</dt><dd>${sg.model_confidence.calibration_ece == null ? NA : pct(sg.model_confidence.calibration_ece, 1)}</dd>
        <dt>Expires</dt><dd>${sg.signal === "NO TRADE" ? NA : when(sg.expires_ts)}</dd>
      </dl>`;
    if (sg.signal !== "NO TRADE") {
      body += `<h3>Trade plan</h3><dl class="kv">
        <dt>Entry zone</dt><dd>${price(sg.entry_zone[0])} – ${price(sg.entry_zone[1])}</dd>
        <dt>Stop-loss</dt><dd class="neg">${price(sg.stop_loss)}</dd>
        <dt>Take-profit 1 / 2</dt><dd class="pos">${price(sg.take_profit[0])} / ${price(sg.take_profit[1])}</dd>
        <dt>Reward : risk (TP1)</dt><dd>${num(sg.risk_reward, 2)}</dd>
        <dt>Probability of success</dt><dd>${pct(sg.probability_of_success, 1)}</dd>
        <dt>Simulated P(TP1 before stop)</dt><dd>${mc.available ? pct(mc.p_tp1_before_stop, 0) : NA}</dd>
        <dt>P(touch TP2)</dt><dd>${mc.available ? pct(mc.p_touch_tp2, 0) : NA}</dd>
        <dt>EV after costs</dt><dd class="${cls(sg.ev_r_net_of_costs)}">${sg.ev_r_net_of_costs == null ? NA : num(sg.ev_r_net_of_costs, 2) + " R"}</dd>
        <dt>Size for ${pct(0.01, 0)} equity risk</dt><dd>${sg.suggested_size_pct_equity ? pct(sg.suggested_size_pct_equity, 0) + " of equity" : NA}</dd></dl>
        <div class="callout">${esc(sg.validity)}</div>
        <h3>Invalidated if</h3><ul class="checks">${sg.invalidation.map((t) => `<li><span class="no">×</span><span>${esc(t)}</span></li>`).join("")}</ul>`;
    } else {
      body += `<div class="callout ${ev.edge === "none" ? "bad" : "warn"}"><b>Why no trade</b><ul class="checks" style="margin-top:6px">${sg.blocking_reasons.map((t) => `<li><span class="no">×</span><span>${esc(t)}</span></li>`).join("")}</ul></div>`;
    }
    body += `<h3>Gate checks</h3><ul class="checks">${sg.checks.map((c) => `<li><span class="${c.ok ? "ok" : "no"}">${c.ok ? "✓" : "×"}</span><span>${esc(c.name)}</span></li>`).join("")}</ul>
      <div class="btn-row"><button class="btn" id="log-sig">Log this signal</button></div>
      <p class="foot">${esc(sg.model_confidence.note)} Simulated paths bootstrap historical volatility-adjusted returns; they are estimates, not observed frequencies.</p>`;
    $("#prediction").innerHTML = `<div class="panel-head"><h2>Prediction</h2></div>` + body;
    $("#log-sig").addEventListener("click", logSignal);
  }
  async function logSignal() {
    try { const r = await post("/api/signals/log", { analysis_id: S.a.id }); toast(r.message); } catch (e) { toast(e.message); }
  }

  /* ----------------------------------------------------------- explanation */
  function explain() {
    const ex = S.a.explain, sg = S.a.signal, sim = sg.similar_conditions || {}, vm = S.a.validation;
    const maxI = Math.max(...ex.global_importance.map((d) => d.importance), 1e-9);
    const maxL = Math.max(...ex.local.map((d) => Math.abs(d.contribution)), 1e-9);
    const probs = Object.entries(sg.model_probs).map(([m, p]) => `<div class="barrow"><span class="lab">${esc(vm.labels[m] || m)}</span><div class="track div"><i class="${p >= .5 ? "p" : "n"}" style="${p >= .5 ? `left:50%;width:${(p - .5) * 100}%` : `right:50%;width:${(.5 - p) * 100}%`}"></i></div><span class="val">${(p * 100).toFixed(1)}%</span></div>`).join("");
    $("#explain").innerHTML = `<div class="panel-head"><h2>Why</h2></div>
      <h3 style="margin-top:0">Model agreement</h3><div class="bars">${probs}</div>
      <p class="foot">Bars show each model's calibrated P(up) relative to 50%.</p>
      <h3>What moved this prediction (logistic model)</h3><div class="bars">${ex.local.map((d) => `<div class="barrow" title="${esc(d.group)}: value ${num(d.value, 3)} (z ${num(d.z, 2)})"><span class="lab">${esc(d.feature)}</span><div class="track div"><i class="${d.contribution >= 0 ? "p" : "n"}" style="${d.contribution >= 0 ? `left:50%;width:${(Math.abs(d.contribution) / maxL) * 50}%` : `right:50%;width:${(Math.abs(d.contribution) / maxL) * 50}%`}"></i></div><span class="val">${d.contribution >= 0 ? "+" : ""}${num(d.contribution, 2)}</span></div>`).join("")}</div>
      <p class="foot">Signed contribution to log-odds of an up-move. Right = pushes up, left = pushes down.</p>
      <h3>Most relied-on features (out-of-sample)</h3><div class="bars">${ex.global_importance.slice(0, 8).map((d) => `<div class="barrow" title="${esc(d.group)}"><span class="lab">${esc(d.feature)}</span><div class="track"><i class="g" style="width:${Math.max(0, d.importance / maxI) * 100}%"></i></div><span class="val">${d.importance.toFixed(4)}</span></div>`).join("") || '<div class="muted">Not enough folds to estimate importance.</div>'}</div>
      <p class="foot">${esc(ex.importance_note)}</p>
      <h3>Historical reliability in similar conditions</h3>
      <div class="callout">${sim.n ? `In <b>${sim.n}</b> out-of-sample bars with a similar predicted probability${sim.same_regime ? " in the same regime" : ""}, the model's direction was right <b>${pct(sim.hit_rate, 1)}</b> of the time.${sim.n < 40 ? " Small sample: treat with caution." : ""}` : "Too few comparable out-of-sample bars to say."}</div>
      <h3>Market conditions</h3><dl class="kv"><dt>Regime</dt><dd>${esc(sg.market_conditions.regime)}</dd><dt>ATR</dt><dd>${price(sg.market_conditions.atr)}</dd><dt>Nearest zones</dt><dd>${S.a.chart.zones.length} detected</dd></dl>`;
  }

  /* ----------------------------------------------------------- feed + perf */
  async function feed() {
    const el = $("#feed");
    try {
      const { signals } = await api("/api/signals");
      const cur0 = S.a.signal; const rows = signals.filter((s) => s.symbol === S.a.meta.symbol && s.tf === S.a.params.tf && s.created_at !== cur0.created_ts).slice(0, 8);
      const loggedNow = signals.some((s) => s.symbol === S.a.meta.symbol && s.tf === S.a.params.tf && s.created_at === cur0.created_ts);
      $("#feed-note").textContent = "logged for this asset";
      const cur = S.a.signal;
      let html = `<table><thead><tr><th>Created</th><th>Dir</th><th class="n">Conf</th><th>Entry</th><th class="n">R:R</th><th>Status</th></tr></thead><tbody>`;
      html += `<tr class="hl"><td class="mono">${when(cur.created_ts).slice(5, 16)}</td><td><b class="${cur.signal === "LONG" ? "pos" : cur.signal === "SHORT" ? "neg" : ""}">${cur.signal}</b></td><td class="n">${pct(cur.model_confidence.calibrated_probability, 0)}</td><td class="mono">${cur.entry_zone ? price(cur.entry_zone[0]) + "–" + price(cur.entry_zone[1]) : NA}</td><td class="n">${cur.risk_reward ? num(cur.risk_reward, 2) : NA}</td><td><span class="status ${cur.signal === "NO TRADE" ? "NO_TRADE" : "PENDING"}">${cur.signal === "NO TRADE" ? "NO TRADE" : "CURRENT"}</span>${loggedNow ? ' <span class="muted">logged</span>' : ""}</td></tr>`;
      rows.forEach((r) => { const p = r.payload; html += `<tr><td class="mono">${when(r.created_at).slice(5, 16)}</td><td><b class="${p.signal === "LONG" ? "pos" : p.signal === "SHORT" ? "neg" : ""}">${p.signal}</b></td><td class="n">${pct(p.model_confidence.calibrated_probability, 0)}</td><td class="mono">${p.entry_zone ? price(p.entry_zone[0]) + "–" + price(p.entry_zone[1]) : NA}</td><td class="n">${p.risk_reward ? num(p.risk_reward, 2) : NA}</td><td><span class="status ${r.status}">${r.status.replace("_", " ")}</span></td></tr>`; });
      el.innerHTML = html + "</tbody></table>" + (rows.length ? "" : '<div class="empty-row">No logged signals yet. Use “Log this signal” to start an audit trail.</div>');
    } catch (e) { el.innerHTML = `<div class="empty-row">Signal feed unavailable: ${esc(e.message)}</div>`; }
  }
  function perf() {
    const v = S.a.validation, pm = v.primary, m = v.metrics[pm], t = m.test, st = S.a.strategies.primary.test, ev = v.assessment;
    $("#perf").innerHTML = `
      <div class="callout ${ev.edge === "none" ? "bad" : ev.edge === "demonstrated" ? "good" : "warn"}" style="margin-top:0"><b>${ev.edge === "demonstrated" ? "Edge demonstrated out-of-sample" : ev.edge === "predictive" ? "Predictive, but not tradable after costs" : ev.edge === "weak" ? "Weak / mixed evidence" : "No demonstrated edge"}.</b> ${esc(ev.verdict)}</div>
      <div class="tbl-wrap" tabindex="0" role="group" aria-label="Scrollable table"><table style="margin-top:10px"><thead><tr><th>${esc(v.labels[pm])}</th><th class="n">In-sample</th><th class="n">Valid.</th><th class="n">Test</th></tr></thead><tbody>
      ${[["Accuracy", "accuracy", pct], ["Brier skill", "brier_skill", (x) => num(x, 3)], ["AUC", "auc", (x) => num(x, 3)]].map(([l, k, f]) => `<tr><td>${l}</td><td class="n">${f(m.in_sample[k])}</td><td class="n">${f(m.validation[k])}</td><td class="n">${f(m.test[k])}</td></tr>`).join("")}
      <tr><td>Net return (after costs)</td><td class="n">${NA}</td><td class="n ${cls(S.a.strategies.primary.validation.total_return)}">${spct(S.a.strategies.primary.validation.total_return, 1)}</td><td class="n ${cls(st.total_return)}">${spct(st.total_return, 1)}</td></tr>
      <tr><td>Buy &amp; hold</td><td class="n">${NA}</td><td class="n">${spct(S.a.strategies.primary.validation.buyhold_return, 1)}</td><td class="n">${spct(st.buyhold_return, 1)}</td></tr>
      <tr><td>Sharpe</td><td class="n">${NA}</td><td class="n">${num(S.a.strategies.primary.validation.sharpe, 2)}</td><td class="n">${num(st.sharpe, 2)}</td></tr>
      <tr><td>Trades</td><td class="n">${NA}</td><td class="n">${S.a.strategies.primary.validation.n_trades}</td><td class="n">${st.n_trades}</td></tr></tbody></table></div>
      <p class="foot">In-sample numbers are optimistic by construction. The held-out test was not used to select anything. Full tables on the Validation tab.</p>`;
  }

  /* ---------------------------------------------------------- validation */
  function validation() {
    const v = S.a.validation, ev = v.assessment, f = v.folds, L = v.labels;
    const order = ["ensemble", "logit", "core", "rf", "gb", "momentum", "meanrev", "random"];
    const rowM = (m) => {
      const d = v.metrics[m], cell = (x, fn) => `<td class="n">${x == null ? NA : fn(x)}</td>`;
      const seg = (k, lab) => { const s = d[k]; if (!s) return ""; return `<tr class="${m === v.primary && k === "test" ? "hl" : ""}"><td>${k === "in_sample" ? esc(L[m]) : ""}</td><td>${lab}</td>${cell(s.n, (x) => x.toLocaleString())}${cell(s.accuracy, (x) => pct(x, 1))}${cell(s.precision, (x) => pct(x, 0))}${cell(s.recall, (x) => pct(x, 0))}${cell(s.f1, (x) => num(x, 3))}${cell(s.brier, (x) => num(x, 4))}${cell(s.brier_skill, (x) => num(x, 3))}${cell(s.logloss, (x) => num(x, 4))}${cell(s.auc, (x) => num(x, 3))}${cell(s.p_value_acc_gt_50, (x) => num(x, 3))}</tr>`; };
      return `<tr class="grp"><td colspan="12">${esc(L[m])}${m === v.primary ? "  ·  selected on validation log-loss" : ""}</td></tr>` + (d.in_sample ? seg("in_sample", "In-sample") : "") + seg("validation", "Validation") + seg("test", "Held-out test");
    };
    const strat = (seg) => order.map((m) => { const r = S.a.strategies[seg][m]; return `<tr class="${m === v.primary ? "hl" : ""}"><td>${esc(L[m])}</td><td class="n">${r.n_trades}</td><td class="n ${cls(r.total_return)}">${spct(r.total_return, 1)}</td><td class="n ${cls(r.gross_return_before_costs)}">${spct(r.gross_return_before_costs, 1)}</td><td class="n">${num(r.sharpe, 2)}</td><td class="n">${num(r.sortino, 2)}</td><td class="n neg">${pct(r.max_drawdown, 1)}</td><td class="n">${pct(r.win_rate, 0)}</td><td class="n">${r.profit_factor == null ? NA : r.profit_factor === Infinity ? "∞" : num(r.profit_factor, 2)}</td><td class="n ${cls(r.avg_return_per_trade)}">${spct(r.avg_return_per_trade, 2)}</td></tr>`; }).join("") + `<tr><td>Buy &amp; hold</td><td class="n">1</td><td class="n ${cls(S.a.strategies.primary[seg].buyhold_return)}">${spct(S.a.strategies.primary[seg].buyhold_return, 1)}</td><td class="n">${NA}</td><td class="n">${num(S.a.strategies.primary[seg].buyhold_sharpe, 2)}</td><td class="n">${NA}</td><td class="n neg">${pct(S.a.strategies.primary[seg].buyhold_max_drawdown, 1)}</td><td class="n">${NA}</td><td class="n">${NA}</td><td class="n">${NA}</td></tr>`;
    const sh = ["Strategy", "Trades", "Net return", "Before costs", "Sharpe", "Sortino", "Max DD", "Win rate", "Profit factor", "Avg / trade"];
    $("#validation").innerHTML = `
      <div class="verdict ${ev.edge}"><h2>${ev.edge === "demonstrated" ? "Out-of-sample edge demonstrated" : ev.edge === "predictive" ? "Predictive, but not tradable after costs" : ev.edge === "weak" ? "Evidence is weak or mixed" : "No demonstrated edge"}</h2><p>${esc(ev.verdict)}</p></div>
      <div class="vgrid">
        <div class="panel"><div class="panel-head"><h2>Edge checklist</h2><span class="muted">primary: ${esc(L[v.primary])}</span></div><ul class="checks">${ev.checks.map((c) => `<li><span class="${c.ok ? "ok" : "no"}">${c.ok ? "✓" : "×"}</span><span>${esc(c.name)} <span class="muted mono">(${c.value == null ? NA : num(c.value, 3)})</span></span></li>`).join("")}</ul></div>
        <div class="panel"><div class="panel-head"><h2>Protocol</h2></div><ol class="proto">${v.protocol.map((t) => `<li>${esc(t)}</li>`).join("")}</ol></div>
        ${inferenceHTML(v)}
        <div class="panel full"><div class="panel-head"><h2>Walk-forward layout</h2><span class="muted">${f.n_folds} folds · ${esc(f.window)} · ${f.purge_bars}-bar purge</span></div><div class="mini-chart short" id="wf-plot"></div>
          <p class="foot">Validation: ${f.n_validation.toLocaleString()} bars (${f.validation[0].slice(0, 10)} → ${f.validation[1].slice(0, 10)}). Held-out test: ${f.n_test.toLocaleString()} bars (${f.test[0].slice(0, 10)} → ${f.test[1].slice(0, 10)}). First ${f.init_train.toLocaleString()} labelled bars are training only.</p></div>
        <div class="panel full"><div class="panel-head"><h2>Classification metrics by model and segment</h2></div><div class="tbl-wrap" tabindex="0" role="group" aria-label="Scrollable table"><table><thead><tr><th>Model</th><th>Segment</th><th class="n">N</th><th class="n">Accuracy</th><th class="n">Precision</th><th class="n">Recall</th><th class="n">F1</th><th class="n">Brier</th><th class="n">Brier skill</th><th class="n">Log loss</th><th class="n">AUC</th><th class="n">p (acc&gt;50%)</th></tr></thead><tbody>${order.map(rowM).join("")}</tbody></table></div>
          <p class="foot">Brier skill &gt; 0 means better than always predicting the training base rate. p-values divide the sample by the horizon because overlapping labels are not independent. Baselines are hard votes, not calibrated probabilities. Return-model rank correlation (IC): validation ${num(v.regression.ic_validation, 3)}, test ${num(v.regression.ic_test, 3)}.</p></div>
        <div class="panel"><div class="panel-head"><h2>Calibration (pooled out-of-sample)</h2><span class="muted">ECE ${v.calibration.ece == null ? NA : pct(v.calibration.ece, 1)}</span></div><div class="mini-chart tall" id="cal-plot"></div><p class="foot">Dots on the diagonal = predicted probabilities match observed frequencies. Dot size ∝ sample count.</p></div>
        <div class="panel"><div class="panel-head"><h2>Performance by regime</h2></div><div class="tbl-wrap" tabindex="0" role="group" aria-label="Scrollable table"><table><thead><tr><th>Regime</th><th class="n">N</th><th class="n">Share</th><th class="n">Accuracy</th><th class="n">Brier skill</th></tr></thead><tbody>${v.regime_accuracy.map((r) => `<tr><td>${esc(r.regime)}</td><td class="n">${r.n}</td><td class="n">${pct(r.share, 0)}</td><td class="n">${pct(r.accuracy, 1)}</td><td class="n ${cls(r.brier_skill)}">${num(r.brier_skill, 3)}</td></tr>`).join("") || `<tr><td colspan="5" class="empty-row">Not enough data per regime.</td></tr>`}</tbody></table></div>
          <h3>Hyper-parameter search (purged CV, first window only)</h3><div class="tbl-wrap" tabindex="0" role="group" aria-label="Scrollable table"><table><thead><tr><th>Model</th><th>Params</th><th class="n">CV log loss</th></tr></thead><tbody>${Object.entries(v.tuning).flatMap(([m, rows]) => rows.map((r) => `<tr class="${JSON.stringify(r.params) === JSON.stringify(v.chosen_params[m]) ? "hl" : ""}"><td>${esc(L[m])}</td><td class="mono">${esc(JSON.stringify(r.params))}</td><td class="n">${num(r.cv_logloss, 4)}</td></tr>`)).join("")}</tbody></table></div></div>
        <div class="panel full"><div class="panel-head"><h2>Strategy comparison · validation</h2><span class="muted">optimistic: threshold &amp; model chosen here</span></div><div class="tbl-wrap" tabindex="0" role="group" aria-label="Scrollable table"><table><thead><tr>${sh.map((h, i) => `<th class="${i ? "n" : ""}">${h}</th>`).join("")}</tr></thead><tbody>${strat("validation")}</tbody></table></div></div>
        <div class="panel full"><div class="panel-head"><h2>Strategy comparison · held-out test</h2><span class="muted">entry threshold ${v.chosen_threshold} · costs ${S.a.params.fee_bps}+${S.a.params.spread_bps / 2}+${S.a.params.slip_bps} bps / side</span></div><div class="tbl-wrap" tabindex="0" role="group" aria-label="Scrollable table"><table><thead><tr>${sh.map((h, i) => `<th class="${i ? "n" : ""}">${h}</th>`).join("")}</tr></thead><tbody>${strat("test")}</tbody></table></div>
          <p class="foot">Eight strategies are compared on one test set, so one of them will often look good by chance alone. Only the model selected beforehand on validation (highlighted) counts toward the verdict above; do not cherry-pick another row.</p><div class="mini-chart" id="cmp-plot" style="margin-top:12px"></div><div class="legend" id="cmp-legend"></div></div>
      </div>`;
    drawValidationPlots();
    drawInferencePlots();
  }
  function ciBar(lo, hi, mean) {
    if (lo == null || hi == null) return '<div class="muted">Too few trades for an interval.</div>';
    const a = Math.min(lo, 0), b = Math.max(hi, 0), pad = (b - a) * 0.15 || 1, A = a - pad, B = b + pad, X = (v) => ((v - A) / (B - A)) * 100;
    return `<div class="ci"><span class="axis"></span><span class="zero" style="left:${X(0)}%"></span><span class="bar" style="left:${X(lo)}%;width:${X(hi) - X(lo)}%"></span><span class="pt" style="left:${X(mean)}%"></span></div><div class="ci-l"><span>${num(A, 0)} bps</span><span>0</span><span>${num(B, 0)} bps</span></div>`;
  }
  function costBars(label, r) {
    if (!r || r.gross_bps_per_trade == null) return `<div class="muted">${label}: no trades.</div>`;
    const m = Math.max(Math.abs(r.gross_bps_per_trade), Math.abs(r.cost_bps_per_trade), Math.abs(r.net_bps_per_trade), 1);
    const row = (k, v, c) => `<div class="costbar"><span class="muted">${k}</span><span class="t"><i style="width:${(Math.abs(v) / m) * 100}%;background:${c}"></i></span><span class="mono ${k === "Net" ? cls(v) : ""}">${num(v, 1)} bps</span></div>`;
    return `<h3 style="margin-top:6px">${label} <span class="muted">· ${r.n_trades} trades</span></h3>${row("Gross", r.gross_bps_per_trade, "var(--accent-cool)")}${row("Costs", -r.cost_bps_per_trade, "var(--down)")}${row("Net", r.net_bps_per_trade, r.net_bps_per_trade >= 0 ? "var(--up)" : "var(--down)")}<div class="muted" style="font-size:11.5px">Costs could rise ${r.breakeven_cost_multiple == null ? NA : num(r.breakeven_cost_multiple, 2) + "×"} before the average trade breaks even.</div>`;
  }
  function inferenceHTML(v) {
    const inf = v.inference, t = inf.test, val = inf.validation, pm = t.permutation || {}, st = S.a.strategies.primary;
    const ci = t.ci90_bps || [null, null], cal = (S.cfg && S.cfg.calibration && S.cfg.calibration.summary) || null;
    const dsrv = val.dsr ? val.dsr.dsr : null;
    const rows = v.fold_skill || [], mx = Math.max(0.02, ...rows.map((r) => Math.abs(r.brier_skill || 0)));
    return `
      <div class="panel"><div class="panel-head"><h2>Statistical inference · held-out test</h2><span class="muted">primary: ${esc(v.labels[v.primary])}</span></div>
        <dl class="kv" style="margin-top:0"><dt>Trades</dt><dd>${t.n_trades}</dd>
          <dt>Mean net return per trade</dt><dd class="${cls(t.mean_bps)}">${t.mean_bps == null ? NA : num(t.mean_bps, 1) + " bps"}</dd>
          <dt>90% bootstrap interval</dt><dd>${ci[0] == null ? NA : num(ci[0], 1) + " to " + num(ci[1], 1) + " bps"}</dd>
          <dt>Bootstrap P(true mean &gt; 0)</dt><dd>${t.prob_mean_positive == null ? NA : pct(t.prob_mean_positive, 0)}</dd>
          <dt>Probabilistic Sharpe (vs 0)</dt><dd>${t.psr == null ? NA : num(t.psr, 3)}</dd>
          <dt>Rank IC (prediction vs outcome)</dt><dd>${t.ic && t.ic.available ? num(t.ic.ic, 3) + " · p " + num(t.ic.p_value, 3) : NA}</dd>
          <dt>Permutation p (signal timing)</dt><dd>${pm.available ? num(pm.p_value, 3) : NA}</dd>
          <dt>Validation: deflated Sharpe</dt><dd>${dsrv == null ? NA : num(dsrv, 3)} <span class="muted">(${val.n_trials} configs tried)</span></dd></dl>
        ${ciBar(ci[0], ci[1], t.mean_bps)}
        <h3>Shifted-signal null (total return)</h3><div class="mini-chart short" id="perm-plot"></div>
        <p class="foot">${esc(inf.notes[0])}</p></div>
      <div class="panel"><div class="panel-head"><h2>Edge vs cost per trade</h2></div>
        ${costBars("Validation", st.validation)}${costBars("Held-out test", st.test)}
        <p class="foot">Unlevered basis points per round trip. If gross edge is smaller than cost, no amount of model improvement helps: reduce turnover or find a cheaper venue.</p>
        <h3>Decay monitor</h3>
        <div class="mini-chart short" id="roll-plot"></div>
        <p class="foot">Rolling ${v.rolling.window}-bar Brier skill vs the base rate, pooled out-of-sample. A drift below zero means the model has stopped beating a coin weighted by the training base rate.</p>
        <div class="foldbars" aria-label="Brier skill per walk-forward fold">${rows.map((r) => `<span title="fold ${r.fold}: skill ${num(r.brier_skill, 3)}, accuracy ${pct(r.accuracy, 0)}, n=${r.n}"><i style="height:${Math.min(100, (Math.abs(r.brier_skill || 0) / mx) * 50)}%;${r.brier_skill >= 0 ? "bottom:50%;background:var(--up)" : "top:50%;background:var(--down)"}"></i></span>`).join("")}</div>
        <p class="foot">${v.fold_positive_share == null ? NA : pct(v.fold_positive_share, 0)} of folds beat the base rate. Last ${v.recent.window} out-of-sample bars: accuracy ${pct(v.recent.accuracy, 1)}, Brier skill ${num(v.recent.brier_skill, 3)}.</p>
        ${cal ? `<div class="callout" style="margin-top:8px"><b>How trustworthy is this verdict?</b> On ${cal.null ? cal.null.n : "?"} simulated random markets it said “demonstrated” <b>${cal.null ? pct(cal.null.demonstrated, 0) : NA}</b> of the time; with a planted medium edge, <b>${cal.e25 ? pct(cal.e25.demonstrated, 0) : NA}</b>; strong edge, <b>${cal.e50 ? pct(cal.e50.demonstrated, 0) : NA}</b>; weak edge, <b>${cal.e12 ? pct(cal.e12.demonstrated, 0) : NA}</b>. Simulated, not real markets.</div>` : '<div class="callout" style="margin-top:8px">The verdict\'s false-positive rate has not been measured on this install. Run <span class="mono">scripts/power_study.py</span>.</div>'}
      </div>`;
  }
  function drawHist(host, hist, edges, observed, fmt) {
    const el = $(host); if (!el) return; el.innerHTML = ""; const cv = document.createElement("canvas"); el.append(cv);
    const dpr = devicePixelRatio || 1, W = el.clientWidth || 400, H = el.clientHeight || 150; cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + "px"; cv.style.height = H + "px";
    const x = cv.getContext("2d"); x.scale(dpr, dpr);
    const mx = Math.max(...hist, 1), n = hist.length, lo = Math.min(edges[0], observed), hi = Math.max(edges[edges.length - 1], observed), X = (v) => 6 + ((v - lo) / (hi - lo || 1)) * (W - 12);
    hist.forEach((h, i) => { x.fillStyle = rgba("--cool-rgb", .55); const hh = (h / mx) * (H - 26); x.fillRect(X(edges[i]) + 1, H - 16 - hh, Math.max(1, X(edges[i + 1]) - X(edges[i]) - 2), hh); });
    x.strokeStyle = css("--accent-warm"); x.lineWidth = 2; x.beginPath(); x.moveTo(X(observed), 2); x.lineTo(X(observed), H - 16); x.stroke();
    x.fillStyle = css("--text-3"); x.font = "11px " + css("--mono"); x.textAlign = "left"; x.fillText(fmt(lo), 6, H - 2); x.textAlign = "right"; x.fillText(fmt(hi), W - 6, H - 2);
    x.fillStyle = css("--accent-warm"); x.textAlign = X(observed) > W / 2 ? "right" : "left"; x.fillText("actual " + fmt(observed), X(observed) + (X(observed) > W / 2 ? -6 : 6), 12);
  }
  function drawInferencePlots() {
    const v = S.a.validation, pm = v.inference.test.permutation;
    if (pm && pm.available) drawHist("#perm-plot", pm.hist, pm.edges, pm.observed, (z) => spct(z, 0));
    else if ($("#perm-plot")) $("#perm-plot").innerHTML = '<div class="empty-row">Segment too short for a permutation test.</div>';
    const r = v.rolling, pts = r.t.map((t, i) => [t, r.skill[i]]).filter((p) => p[1] != null);
    S.charts.roll = new QL.LineChart($("#roll-plot"), { fmt: (z) => z.toFixed(3), zero: 0 });
    S.charts.roll.set([{ name: "Rolling Brier skill", color: css("--accent-cool"), pts, w: 1.5 }]);
  }
  function drawValidationPlots() {
    const v = S.a.validation, f = v.folds;
    // walk-forward strip
    const host = $("#wf-plot"); host.innerHTML = ""; const cv = document.createElement("canvas"); cv.className = "plot"; host.append(cv);
    const W = host.clientWidth || 600, H = 150, dpr = devicePixelRatio || 1; cv.width = W * dpr; cv.height = H * dpr; cv.style.height = H + "px";
    const x = cv.getContext("2d"); x.scale(dpr, dpr);
    const total = f.folds.length ? f.folds[f.folds.length - 1].test_to + 1 : 1, X = (i) => 6 + (i / total) * (W - 12);
    x.fillStyle = css("--surface-3"); x.fillRect(6, 10, X(f.init_train) - 6, 18); x.fillStyle = css("--text-3"); x.font = "11px " + css("--mono"); x.fillText("initial training", 10, 22);
    f.folds.forEach((fo, k) => { const y = 34 + (k % 4) * 22; x.fillStyle = rgba("--cool-rgb", .35); x.fillRect(X(fo.train_from), y, Math.max(1, X(fo.train_to) - X(fo.train_from)), 8); const val = fo.test_from < (total * 0 + S.a.segments && 0); x.fillStyle = css("--accent-warm"); x.fillRect(X(fo.test_from), y, Math.max(2, X(fo.test_to + 1) - X(fo.test_from)), 8); });
    x.fillStyle = css("--text-2"); x.fillText("blue = training window · gold = out-of-sample chunk (folds cycle over 4 rows)", 8, H - 6);
    // calibration
    const ch = $("#cal-plot"); ch.innerHTML = ""; const c2 = document.createElement("canvas"); ch.append(c2);
    const w2 = ch.clientWidth || 400, h2 = 300; c2.width = w2 * dpr; c2.height = h2 * dpr; c2.style.height = h2 + "px"; c2.style.width = "100%"; const y2 = c2.getContext("2d"); y2.scale(dpr, dpr);
    const pad = 34, Px = (p) => pad + p * (w2 - pad - 12), Py = (p) => h2 - pad - p * (h2 - pad - 12);
    y2.strokeStyle = css("--hair"); y2.fillStyle = css("--text-3"); y2.font = "11px " + css("--mono");
    [0, .25, .5, .75, 1].forEach((t) => { y2.beginPath(); y2.moveTo(Px(t), Py(0)); y2.lineTo(Px(t), Py(1)); y2.moveTo(Px(0), Py(t)); y2.lineTo(Px(1), Py(t)); y2.stroke(); y2.textAlign = "center"; y2.fillText(t.toFixed(2), Px(t), h2 - 14); y2.textAlign = "right"; y2.fillText(t.toFixed(2), pad - 6, Py(t) + 4); });
    y2.setLineDash([4, 4]); y2.strokeStyle = rgba("--ink-rgb", .4); y2.beginPath(); y2.moveTo(Px(0), Py(0)); y2.lineTo(Px(1), Py(1)); y2.stroke(); y2.setLineDash([]);
    const bins = v.calibration.bins || []; const mx = Math.max(...bins.map((b) => b.n), 1);
    if (!bins.length) { y2.fillStyle = css("--text-3"); y2.textAlign = "center"; y2.fillText("Not enough out-of-sample predictions", w2 / 2, h2 / 2); }
    y2.strokeStyle = css("--accent-cool"); y2.lineWidth = 1.3; y2.beginPath(); bins.forEach((b, i) => { i ? y2.lineTo(Px(b.mean_p), Py(b.observed)) : y2.moveTo(Px(b.mean_p), Py(b.observed)); }); y2.stroke();
    bins.forEach((b) => { y2.fillStyle = css("--accent-warm"); y2.beginPath(); y2.arc(Px(b.mean_p), Py(b.observed), 3 + 6 * Math.sqrt(b.n / mx), 0, 6.3); y2.fill(); });
    y2.fillStyle = css("--text-3"); y2.textAlign = "center"; y2.fillText("predicted P(up)", w2 / 2, h2 - 1);
    // test equity comparison
    const L = v.labels, cols = modelCols();
    S.charts.cmp = new QL.LineChart($("#cmp-plot"), { fmt: (x2) => "$" + x2.toFixed(0) });
    const ser = Object.keys(cols).map((m) => ({ name: L[m], color: cols[m], pts: S.a.strategies.test[m].equity, w: m === v.primary ? 2 : 1.1, dash: m.startsWith("random") ? [3, 3] : [] }));
    const bh = S.a.strategies.test.ensemble.buyhold_equity; if (bh) ser.push({ name: "Buy & hold", color: css("--text-2"), pts: bh, dash: [6, 3], w: 1.2 });
    S.charts.cmp.set(ser);
    $("#cmp-legend").innerHTML = ser.map((s) => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("");
  }

  /* ----------------------------------------------------------------- lab */
  function initLab() {
    $("#l-seg").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; $$("#l-seg button").forEach((x) => x.classList.toggle("on", x === b)); testWarn(); });
    $("#l-thr").addEventListener("input", () => ($("#o-thr").textContent = (+$("#l-thr").value).toFixed(2)));
    $("#lab-form").addEventListener("submit", (e) => { e.preventDefault(); runLab(); });
    $("#l-compare").addEventListener("click", compareAll);
  }
  function labReset() {
    const v = S.a.validation, d = S.a.strategies.defaults, L = v.labels;
    $("#l-model").innerHTML = ["ensemble", "logit", "core", "rf", "gb", "momentum", "meanrev", "random"].map((m) => `<option value="${m}" ${m === v.primary ? "selected" : ""}>${esc(L[m])}${m === v.primary ? " (selected)" : ""}</option>`).join("");
    $("#l-thr").value = d.thr; $("#o-thr").textContent = (+d.thr).toFixed(2); $("#l-hold").value = d.hold; $("#l-sl").value = d.sl_atr; $("#l-tp").value = d.tp_atr;
    $("#l-fee").value = d.fee_bps; $("#l-spread").value = d.spread_bps; $("#l-slip").value = d.slip_bps; $("#l-risk").value = d.risk_pct * 100; $("#l-lev").value = d.max_leverage; $("#l-sizing").value = d.sizing; $("#l-kf").value = d.kelly_frac;
    $("#lab-results").innerHTML = `<div class="panel placeholder">Run a backtest to see trades on the chart, equity, drawdowns, Monte Carlo and sensitivity analysis.</div>`;
    testWarn();
  }
  const labSeg = () => $("#l-seg .on").dataset.v;
  function testWarn() {
    const el = $("#l-test-counter"), seg = labSeg();
    if (seg === "validation") { el.hidden = true; return; }
    el.hidden = false; el.textContent = `You are looking at held-out data. ${S.labCount} test-set run${S.labCount === 1 ? "" : "s"} so far this session. Tuning parameters against it makes the result optimistic.`;
  }
  function labBody() {
    return { analysis_id: S.a.id, model: $("#l-model").value, segment: labSeg(), thr: +$("#l-thr").value, hold: +$("#l-hold").value, sl_atr: +$("#l-sl").value, tp_atr: +$("#l-tp").value, fee_bps: +$("#l-fee").value, spread_bps: +$("#l-spread").value, slip_bps: +$("#l-slip").value, risk_pct: +$("#l-risk").value / 100, max_leverage: +$("#l-lev").value, allow_short: $("#l-short").value === "1", sizing: $("#l-sizing").value, kelly_frac: +$("#l-kf").value };
  }
  async function runLab() {
    const btn = $("#l-run"); btn.disabled = true; btn.textContent = "Running…";
    try {
      const r = await post("/api/lab/backtest", labBody()); S.lastLab = r;
      if (labSeg() !== "validation") { S.labCount++; testWarn(); }
      renderLab(r);
    } catch (e) { $("#lab-results").innerHTML = `<div class="errbox"><h3>Backtest failed</h3><p>${esc(e.message)}</p></div>`; }
    finally { btn.disabled = false; btn.textContent = "Run backtest"; }
  }
  function metric(k, v, s, c) { return `<div class="metric"><div class="k">${k}</div><div class="v ${c || ""}">${v}</div>${s ? `<div class="s">${s}</div>` : ""}</div>`; }
  function renderLab(r) {
    const x = r.result, mc = r.monte_carlo, se = r.sensitivity, bh = x.buyhold_return;
    const pf = x.profit_factor == null ? NA : x.profit_factor === Infinity ? "∞" : num(x.profit_factor, 2);
    let html = `<div class="panel"><div class="panel-head"><h2>${esc(r.label)} · ${esc(r.segment)}</h2><span class="muted">${x.n_trades} trades · ${pct(x.exposure, 0)} in market</span></div>
      <div class="callout warn" style="margin:0 0 10px">${esc(r.warning)} Backtested results are simulations, not live trading performance.</div>
      <div class="metrics">
        ${metric("Net return", spct(x.total_return, 1), `buy &amp; hold ${spct(bh, 1)}`, cls(x.total_return))}
        ${metric("Before costs", spct(x.gross_return_before_costs, 1), `cost drag ${spct(-x.cost_drag, 1)}`, cls(x.gross_return_before_costs))}
        ${metric("Sharpe", num(x.sharpe, 2), `B&amp;H ${num(x.buyhold_sharpe, 2)}`)}
        ${metric("Sortino", num(x.sortino, 2))}
        ${metric("Max drawdown", pct(x.max_drawdown, 1), `B&amp;H ${pct(x.buyhold_max_drawdown, 1)}`, "neg")}
        ${metric("Win rate", pct(x.win_rate, 0), x.n_trades < 30 ? "small sample" : "")}
        ${metric("Profit factor", pf)}
        ${metric("Avg / trade", spct(x.avg_return_per_trade, 2), `median ${spct(x.median_return_per_trade, 2)}`, cls(x.avg_return_per_trade))}
        ${metric("Edge / trade (bps)", x.gross_bps_per_trade == null ? NA : `${num(x.gross_bps_per_trade, 1)} → ${num(x.net_bps_per_trade, 1)}`, x.cost_bps_per_trade == null ? "" : `costs ${num(x.cost_bps_per_trade, 1)} bps`, cls(x.net_bps_per_trade))}
        ${metric("Breakeven costs", x.breakeven_cost_multiple == null ? NA : num(x.breakeven_cost_multiple, 2) + "×", "of your cost assumption")}
        ${r.inference ? metric("Mean / trade, 90% CI", r.inference.ci90_bps[0] == null ? NA : `${num(r.inference.mean_bps, 1)} bps`, r.inference.ci90_bps[0] == null ? "too few trades" : `${num(r.inference.ci90_bps[0], 1)} to ${num(r.inference.ci90_bps[1], 1)}`, cls(r.inference.mean_bps)) : ""}
        ${r.inference ? metric("Prob. Sharpe · perm. p", `${r.inference.psr == null ? NA : num(r.inference.psr, 2)} · ${r.inference.permutation && r.inference.permutation.available ? num(r.inference.permutation.p_value, 2) : NA}`, "uncorrected for tuning") : ""}
      </div></div>
      <div class="panel"><div class="panel-head"><h2>Trades on price</h2><span class="muted">${r.chart.downsampled ? "price downsampled for display" : ""}</span></div><div class="chart-host" id="lab-chart" style="height:380px"></div></div>
      <div class="grid2"><div class="panel"><div class="panel-head"><h2>Equity curve</h2></div><div class="mini-chart" id="lab-eq"></div><div class="legend"><span><i style="background:var(--up)"></i>Strategy</span><span><i style="background:var(--text-2)"></i>Buy &amp; hold</span></div></div>
      <div class="panel"><div class="panel-head"><h2>Drawdown</h2></div><div class="mini-chart" id="lab-dd"></div></div></div>`;
    html += `<div class="grid2"><div class="panel"><div class="panel-head"><h2>Monte Carlo (bootstrap of trades)</h2></div>${mc && mc.available ? `<div class="mini-chart short" id="lab-mc"></div><dl class="kv"><dt>Probability of net loss</dt><dd>${pct(mc.prob_loss, 0)}</dd><dt>Final return 5th / 50th / 95th pct</dt><dd>${spct(mc.final_return.p5, 0)} / ${spct(mc.final_return.p50, 0)} / ${spct(mc.final_return.p95, 0)}</dd><dt>Max drawdown median / 95th worst</dt><dd>${pct(mc.max_drawdown.p50, 0)} / ${pct(mc.max_drawdown.p5, 0)}</dd></dl><p class="foot">${mc.sims.toLocaleString()} resamples of the realised trade returns. It captures sampling luck, not regime change.</p>` : `<div class="empty-row">${esc(mc ? mc.reason : "")}</div>`}</div>
      <div class="panel"><div class="panel-head"><h2>Sensitivity: threshold × cost level</h2></div>${sensTable(se)}<p class="foot">Net return after costs. Columns scale the configured fee, spread and slippage. A strategy that only works at zero cost has no usable edge.</p></div></div>
      <div class="grid2"><div class="panel"><div class="panel-head"><h2>By regime</h2></div>${r.by_regime.length ? `<table><thead><tr><th>Regime</th><th class="n">Trades</th><th class="n">Win</th><th class="n">Avg</th><th class="n">Total</th></tr></thead><tbody>${r.by_regime.map((g) => `<tr><td>${esc(g.regime)}</td><td class="n">${g.n}</td><td class="n">${pct(g.win_rate, 0)}</td><td class="n ${cls(g.avg_return)}">${spct(g.avg_return, 2)}</td><td class="n ${cls(g.total)}">${spct(g.total, 1)}</td></tr>`).join("")}</tbody></table>` : '<div class="empty-row">No trades.</div>'}</div>
      <div class="panel"><div class="panel-head"><h2>Exit reasons</h2></div>${exitReasons(x.trades)}</div></div>
      <div class="panel"><div class="panel-head"><h2>Individual signals</h2><span class="muted">latest 200 · click a row to jump on chart</span></div><div class="tbl-wrap" tabindex="0" role="group" aria-label="Scrollable table" style="max-height:360px"><table><thead><tr><th>Signal bar → entry</th><th>Side</th><th class="n">P</th><th class="n">Entry</th><th class="n">Exit</th><th>Reason</th><th class="n">Bars</th><th class="n">Net</th><th>Regime</th></tr></thead><tbody>${x.trades.slice(-200).reverse().map((t) => `<tr class="click" data-t="${Date.parse(t.entry_time) / 1000}"><td class="mono">${t.entry_time.slice(0, 16).replace("T", " ")}</td><td><b class="${t.side === "LONG" ? "pos" : "neg"}">${t.side}</b></td><td class="n">${pct(t.p, 0)}</td><td class="n">${price(t.entry)}</td><td class="n">${price(t.exit)}</td><td>${t.reason}</td><td class="n">${t.bars}</td><td class="n ${cls(t.net_ret)}">${spct(t.net_ret, 2)}</td><td>${esc(t.regime || NA)}</td></tr>`).join("") || `<tr><td colspan="9" class="empty-row">No trades with these settings.</td></tr>`}</tbody></table></div></div>`;
    $("#lab-results").innerHTML = html;
    // charts
    const lc = new QL.CandleChart($("#lab-chart"), { volume: false, rsi: false, padRightBars: 0 });
    lc.setLayers({ sma20: false, zones: false, forecast: false, levels: false, markers: true });
    lc.setData({ candles: r.chart.candles, tf: r.chart.tf_seconds, markers: r.trade_markers }, false);
    S.charts.labCandle = lc;
    $$("#lab-results tr.click").forEach((tr) => tr.addEventListener("click", () => { const t = +tr.dataset.t; const idx = r.chart.candles.findIndex((c) => c[0] >= t); if (idx >= 0) { lc.view.start = Math.max(0, idx - lc.view.bars / 2); lc._clamp(); lc.draw(); $("#lab-chart").scrollIntoView({ block: "center", behavior: "smooth" }); } }));
    S.charts.eq = new QL.LineChart($("#lab-eq"), { fmt: (v) => "$" + v.toFixed(0) });
    S.charts.eq.set([{ name: "Strategy", color: css("--up"), pts: x.equity, w: 1.6 }, { name: "Buy & hold", color: css("--text-2"), pts: x.buyhold_equity, dash: [6, 3] }]);
    S.charts.dd = new QL.LineChart($("#lab-dd"), { fmt: (v) => (v * 100).toFixed(0) + "%", zero: 0, area: true });
    S.charts.dd.set([{ name: "Drawdown", color: css("--down"), pts: x.drawdown, area: rgba("--down-rgb", .14) }]);
    if (mc && mc.available) drawMC(mc);
  }
  function sensTable(se) {
    return `<table class="heat"><thead><tr><th>Threshold</th>${se.cost_scales.map((c) => `<th>${c}× costs</th>`).join("")}</tr></thead><tbody>${se.thresholds.map((t, i) => `<tr><th>${t.toFixed(2)}</th>${se.grid[i].map((g) => { const a = Math.min(.5, Math.abs(g.net) * 1.6 + .05); return `<td style="background:${g.net >= 0 ? rgba("--up-rgb", a) : rgba("--down-rgb", a)}" title="${g.n} trades · Sharpe ${num(g.sharpe, 2)}">${spct(g.net, 1)}<div class="muted">${g.n} tr</div></td>`; }).join("")}</tr>`).join("")}</tbody></table>`;
  }
  function exitReasons(trades) {
    if (!trades.length) return '<div class="empty-row">No trades.</div>';
    const c = {}; trades.forEach((t) => (c[t.reason] = (c[t.reason] || 0) + 1));
    return `<div class="bars">${Object.entries(c).map(([k, n]) => `<div class="barrow"><span class="lab">${k}</span><div class="track"><i class="g" style="width:${(n / trades.length) * 100}%"></i></div><span class="val">${n}</span></div>`).join("")}</div>`;
  }
  function drawMC(mc) {
    const host = $("#lab-mc"); const cv = document.createElement("canvas"); host.append(cv); const dpr = devicePixelRatio || 1, W = host.clientWidth, H = host.clientHeight; cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + "px"; cv.style.height = H + "px";
    const x = cv.getContext("2d"); x.scale(dpr, dpr); const mx = Math.max(...mc.hist), n = mc.hist.length, bw = (W - 12) / n, e = mc.hist_edges;
    mc.hist.forEach((h, i) => { const mid = (e[i] + e[i + 1]) / 2; x.fillStyle = mid >= 0 ? rgba("--up-rgb", .65) : rgba("--down-rgb", .65); const hh = (h / mx) * (H - 24); x.fillRect(6 + i * bw + 1, H - 16 - hh, bw - 2, hh); });
    x.fillStyle = css("--text-3"); x.font = "11px " + css("--mono");
    x.textAlign = "left"; x.fillText(spct(e[0], 0), 6, H - 2); x.textAlign = "right"; x.fillText(spct(e[e.length - 1], 0), W - 6, H - 2);
    const zi = (0 - e[0]) / (e[e.length - 1] - e[0]); if (zi > 0 && zi < 1) { x.strokeStyle = rgba("--ink-rgb", .5); x.beginPath(); x.moveTo(6 + zi * (W - 12), 0); x.lineTo(6 + zi * (W - 12), H - 16); x.stroke(); }
  }
  async function compareAll() {
    const btn = $("#l-compare"); btn.disabled = true; btn.textContent = "Comparing…";
    try {
      const models = [...$("#l-model").options].map((o) => o.value), body = labBody(), out = [];
      for (const m of models) { const r = await post("/api/lab/backtest", { ...body, model: m, extras: false }); out.push(r); }
      if (labSeg() !== "validation") { S.labCount++; testWarn(); }
      const cols = modelCols();
      $("#lab-results").innerHTML = `<div class="panel"><div class="panel-head"><h2>Strategy comparison · ${esc(labSeg())}</h2></div><div class="callout warn" style="margin:0 0 10px">Same parameters, entry rules and costs for every model. Rule-based baselines vote on every bar; ML models trade only above the threshold.</div>
        <div class="mini-chart tall" id="cmp-lab"></div><div class="legend">${out.map((r) => `<span><i style="background:${cols[r.model]}"></i>${esc(r.label)}</span>`).join("")}<span><i style="background:var(--text-2)"></i>Buy &amp; hold</span></div>
        <div class="tbl-wrap" tabindex="0" role="group" aria-label="Scrollable table" style="margin-top:12px"><table><thead><tr><th>Strategy</th><th class="n">Trades</th><th class="n">Net</th><th class="n">Sharpe</th><th class="n">Max DD</th><th class="n">Win</th><th class="n">PF</th><th class="n">Avg/trade</th></tr></thead><tbody>${out.map((r) => { const x = r.result; return `<tr><td>${esc(r.label)}</td><td class="n">${x.n_trades}</td><td class="n ${cls(x.total_return)}">${spct(x.total_return, 1)}</td><td class="n">${num(x.sharpe, 2)}</td><td class="n neg">${pct(x.max_drawdown, 1)}</td><td class="n">${pct(x.win_rate, 0)}</td><td class="n">${x.profit_factor == null ? NA : x.profit_factor === Infinity ? "∞" : num(x.profit_factor, 2)}</td><td class="n ${cls(x.avg_return_per_trade)}">${spct(x.avg_return_per_trade, 2)}</td></tr>`; }).join("")}<tr><td>Buy &amp; hold</td><td class="n">1</td><td class="n ${cls(out[0].result.buyhold_return)}">${spct(out[0].result.buyhold_return, 1)}</td><td class="n">${num(out[0].result.buyhold_sharpe, 2)}</td><td class="n neg">${pct(out[0].result.buyhold_max_drawdown, 1)}</td><td class="n">${NA}</td><td class="n">${NA}</td><td class="n">${NA}</td></tr></tbody></table></div></div>`;
      S.charts.cmpLab = new QL.LineChart($("#cmp-lab"), { fmt: (v) => "$" + v.toFixed(0) });
      S.charts.cmpLab.set([...out.map((r) => ({ name: r.label, color: cols[r.model], pts: r.result.equity, w: 1.4 })), { name: "Buy & hold", color: css("--text-2"), pts: out[0].result.buyhold_equity, dash: [6, 3] }]);
    } catch (e) { toast(e.message); } finally { btn.disabled = false; btn.textContent = "Compare all strategies"; }
  }

  /* ---------------------------------------------------------- robustness */
  const RB_DEFAULTS = { simulated: "S1, S2, S3, S4, S5, S6", simulated_edge: "E1, E2, E3, E4, E5, E6", binance: "BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT",
    yahoo: "SPY, AAPL, MSFT, NVDA, ^GSPC, EURUSD=X", csv: "" };
  function initRobust() {
    $("#rb-tfs").innerHTML = ["15m", "1h", "4h", "1d"].map((t) => `<label class="chk"><input type="checkbox" value="${t}" ${t === "1h" ? "checked" : ""}>${t}</label>`).join("");
    $("#rb-form").addEventListener("submit", (e) => { e.preventDefault(); runRobust(); });
    $("#rb-symbols").value = RB_DEFAULTS[$("#f-source").value] || "";
  }
  async function runRobust() {
    const src = $("#f-source").value;
    if (src === "csv") return toast("Batch runs need a market source, not a single CSV file.");
    const symbols = $("#rb-symbols").value.split(",").map((x) => x.trim()).filter(Boolean), tfs = $$("#rb-tfs input:checked").map((i) => i.value);
    if (!symbols.length || !tfs.length) return toast("Add at least one symbol and one timeframe.");
    const btn = $("#rb-run"); btn.disabled = true; btn.textContent = "Running…"; $("#rb-results").innerHTML = ""; $("#progress").classList.add("on");
    try {
      const { job_id } = await post("/api/robustness", { source: src, symbols, tfs, days: +$("#f-days").value, horizon: +$("#f-horizon").value, fee_bps: +$("#f-fee").value, spread_bps: +$("#f-spread").value, slip_bps: +$("#f-slip").value, label: $("#f-label").value });
      for (;;) {
        const j = await api("/api/jobs/" + job_id);
        $("#rb-status").textContent = `${j.stage}`; $("#progress i").style.width = Math.round((j.progress || 0) * 100) + "%";
        renderRobust(j);
        if (j.status !== "running") { $("#rb-status").textContent = j.status === "done" ? `Finished ${j.rows.length} runs.` : "Stopped: " + (j.error || ""); break; }
        await new Promise((r) => setTimeout(r, 1000));
      }
    } catch (e) { $("#rb-status").textContent = e.message; toast(e.message); }
    finally { btn.disabled = false; btn.textContent = "Run batch"; $("#progress").classList.remove("on"); $("#progress i").style.width = "0"; }
  }
  function renderRobust(j) {
    const rows = j.rows || [], sm = j.summary || {};
    let box = "";
    if (sm.n_ok) {
      const k = sm.demonstrated, n = sm.n_ok;
      let lead;
      if (sm.calibration_missing) lead = `The validator's false-positive rate has not been measured on this install, so “by chance” cannot be quantified. Run scripts/power_study.py.`;
      else lead = `If there were no edge anywhere, about <b>${num(sm.expected_by_chance, 1)}</b> of ${n} would be flagged by chance (validator false-positive rate on simulated random markets: ${pct(sm.null_fpr, 0)} over ${sm.null_fpr_n} runs${sm.null_fpr === 0 ? ", floored at half an observation" : ""}). Probability of at least ${k} flagged by luck alone: <b>${num(sm.p_excess, 3)}</b>.${sm.power_on_planted_edge != null ? ` On a medium planted drift (strength 0.25) the validator flags ${pct(sm.power_on_planted_edge, 0)}, so a miss on a real small edge is likely.` : ""}`;
      const cls2 = k === 0 ? "bad" : (!sm.calibration_missing && sm.p_excess < 0.05 ? "good" : "warn");
      box = `<div class="callout ${cls2}" style="margin:0 0 12px"><b>${k} of ${n} series show a demonstrated edge</b> · ${sm.predictive || 0} predictive but not tradable · ${sm.weak} weak · ${sm.none} none. ${lead}<br><span class="muted">Median edge per trade on the held-out test: ${num(sm.median_gross_bps, 1)} bps gross → ${num(sm.median_net_bps, 1)} bps net. ${pct(sm.positive_test_return_share, 0)} of series had a positive net test return (≈50% is what no-edge looks like).</span></div>`;
    }
    const body = rows.map((r) => r.error ? `<tr><td>${esc(r.symbol)}</td><td>${esc(r.tf)}</td><td colspan="10" class="neg">${esc(r.error)}</td></tr>`
      : `<tr><td>${esc(r.symbol)}${r.kind === "simulated" ? ' <span class="chip warn">SIM</span>' : ""}</td><td>${esc(r.tf)}</td><td><span class="vchip ${r.edge}">${r.edge.toUpperCase()}</span></td><td class="n">${r.n_pass}/${r.n_checks}</td><td>${esc(S.cfg.models[r.primary] || r.primary)}</td><td class="n">${r.n_trades}</td><td class="n ${cls(r.brier_skill)}">${num(r.brier_skill, 3)}</td><td class="n ${cls(r.test_return)}">${spct(r.test_return, 1)}</td><td class="n">${spct(r.buyhold, 1)}</td><td class="n">${r.gross_bps == null ? NA : num(r.gross_bps, 1) + " → " + num(r.net_bps, 1)}</td><td class="n">${r.perm_p == null ? NA : num(r.perm_p, 2)}</td><td class="n">${r.psr == null ? NA : num(r.psr, 2)}</td></tr>`).join("");
    $("#rb-results").innerHTML = `<div class="panel">${box}<div class="tbl-wrap" tabindex="0" role="group" aria-label="Scrollable table"><table><thead><tr><th>Symbol</th><th>TF</th><th>Verdict</th><th class="n">Checks</th><th>Primary model</th><th class="n">Trades</th><th class="n">Brier skill</th><th class="n">Test net</th><th class="n">Buy &amp; hold</th><th class="n">bps/trade g→n</th><th class="n">Perm p</th><th class="n">PSR</th></tr></thead><tbody>${body || '<tr><td colspan="12" class="empty-row">Waiting for the first run…</td></tr>'}</tbody></table></div><p class="foot">Held-out test segment only. “Checks” counts passed edge checks (all must pass for DEMONSTRATED). Selecting the best row afterwards would reintroduce the selection bias this table exists to expose.</p></div>`;
  }

  /* ------------------------------------------------------------- signals */
  function initSignals() {
    $("#s-log").addEventListener("click", async () => { if (!S.a) return toast("Run an analysis first."); await logSignal(); loadSignals(); });
    $("#s-refresh").addEventListener("click", async () => { if (!S.a) return toast("Run an analysis first."); try { const r = await post("/api/signals/refresh", { analysis_id: S.a.id }); toast(r.new_events ? `${r.new_events} new status event(s) appended.` : "No new events."); loadSignals(); } catch (e) { toast(e.message); } });
  }
  async function loadSignals() {
    const el = $("#signal-log");
    try {
      const { signals } = await api("/api/signals");
      if (!signals.length) { el.innerHTML = '<div class="empty-row">No signals logged yet. Run an analysis, then “Log current signal”.</div>'; return; }
      el.innerHTML = `<table><thead><tr><th>Created</th><th>Asset</th><th>TF</th><th>Signal</th><th class="n">Prob</th><th>Entry zone</th><th class="n">Stop</th><th class="n">TP1</th><th class="n">R:R</th><th>Expires</th><th>Status</th><th>Timeline</th></tr></thead><tbody>${signals.map((r) => { const p = r.payload, nt = p.signal === "NO TRADE"; return `<tr><td class="mono">${when(r.created_at)}</td><td>${esc(r.symbol)}${p.data_kind === "simulated" ? ' <span class="chip warn">SIM</span>' : ""}</td><td>${esc(r.tf)}</td><td><b class="${p.signal === "LONG" ? "pos" : p.signal === "SHORT" ? "neg" : ""}">${p.signal}</b></td><td class="n">${nt ? NA : pct(p.probability_of_success, 1)}</td><td class="mono">${nt ? NA : price(p.entry_zone[0]) + " – " + price(p.entry_zone[1])}</td><td class="n">${nt ? NA : price(p.stop_loss)}</td><td class="n">${nt ? NA : price(p.take_profit[0])}</td><td class="n">${nt ? NA : num(p.risk_reward, 2)}</td><td class="mono">${nt ? NA : when(p.expires_ts)}</td><td><span class="status ${r.status}">${r.status.replace("_", " ")}</span></td><td class="muted">${r.events.map((e) => `${e.status.replace("_", " ").toLowerCase()} (${when(e.ts).slice(5, 16)})`).join(" → ")}</td></tr>`; }).join("")}</tbody></table>`;
    } catch (e) { el.innerHTML = `<div class="empty-row">${esc(e.message)}</div>`; }
  }

  init();
})();
