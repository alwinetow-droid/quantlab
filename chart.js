/* QuantLab chart engine: canvas candlesticks, volume, RSI, overlays, trade markers, forecast cone.
   No dependencies. Pan = drag, zoom = wheel / pinch, crosshair + tooltip on hover. */
(function () {
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const rgba = (n, a) => `rgba(${css(n)},${a})`;
  const reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
  const easeOut = (t) => 1 - Math.pow(1 - t, 3);

  function niceTicks(lo, hi, n) {
    const span = hi - lo || 1, raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || mag * 10;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(v);
    return out;
  }
  function fmtPrice(v) {
    const a = Math.abs(v);
    return a >= 1000 ? v.toLocaleString("en-US", { maximumFractionDigits: 2 }) : a >= 1 ? v.toFixed(2) : v.toPrecision(4);
  }
  function fmtTime(t, tf, long) {
    const d = new Date(t * 1000), p = (x) => String(x).padStart(2, "0");
    const date = `${d.getUTCFullYear()}-${p(d.getUTCMonth() + 1)}-${p(d.getUTCDate())}`;
    if (tf >= 86400) return date;
    const hm = `${p(d.getUTCHours())}:${p(d.getUTCMinutes())}`;
    return long ? `${date} ${hm}` : `${p(d.getUTCMonth() + 1)}-${p(d.getUTCDate())} ${hm}`;
  }

  class CandleChart {
    constructor(host, opts = {}) {
      this.host = host;
      this.opts = Object.assign({ volume: true, rsi: false, padRightBars: 0 }, opts);
      this.cv = document.createElement("canvas");
      this.cv.className = "chart-canvas";
      this.tip = document.createElement("div");
      this.tip.className = "chart-tip";
      host.append(this.cv, this.tip);
      this.d = { candles: [], tf: 3600 };
      this.view = { start: 0, bars: 120 };
      this.mouse = null;
      this.anim = 1;
      this.layers = { sma20: true, sma50: false, bb: false, zones: true, markers: true, forecast: true, levels: true };
      this._bind();
      new ResizeObserver(() => this.resize()).observe(host);
      this.resize();
    }
    setLayers(l) { Object.assign(this.layers, l); this.draw(); }
    setData(d, animate = true) {
      this.d = d;
      const n = d.candles.length, pad = this.opts.padRightBars || (d.cone && d.cone.length ? d.cone.length : 0);
      this.pad = pad;
      this.view.bars = Math.min(Math.max(60, Math.round(this.W / 7)), n + pad);
      this.view.start = n + pad - this.view.bars;
      if (animate && !reduce) this._animate(); else { this.anim = 1; this.draw(); }
    }
    _animate() {
      const t0 = performance.now(), dur = 520;
      const tick = (now) => {
        const k = Math.min(1, (now - t0) / dur);
        this.anim = easeOut(k);
        this.draw();
        if (k < 1) requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    }
    resize() {
      const r = this.host.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
      this.W = Math.max(200, r.width); this.H = Math.max(200, r.height);
      this.cv.width = this.W * dpr; this.cv.height = this.H * dpr;
      this.cv.style.width = this.W + "px"; this.cv.style.height = this.H + "px";
      this.ctx = this.cv.getContext("2d");
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.draw();
    }
    _bind() {
      const cv = this.cv;
      let drag = null;
      cv.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, s: this.view.start }; cv.setPointerCapture(e.pointerId); cv.classList.add("grabbing"); });
      cv.addEventListener("pointerup", () => { drag = null; cv.classList.remove("grabbing"); });
      cv.addEventListener("pointermove", (e) => {
        const r = cv.getBoundingClientRect();
        this.mouse = { x: e.clientX - r.left, y: e.clientY - r.top };
        if (drag) {
          const bw = this.plotW / this.view.bars;
          this.view.start = drag.s - (e.clientX - drag.x) / bw;
          this._clamp();
        }
        this.draw();
      });
      cv.addEventListener("pointerleave", () => { this.mouse = null; this.tip.style.opacity = 0; this.draw(); });
      cv.addEventListener("wheel", (e) => {
        e.preventDefault();
        const r = cv.getBoundingClientRect(), fx = (e.clientX - r.left) / this.plotW;
        const factor = Math.exp(e.deltaY * 0.0012), old = this.view.bars;
        const total = this.d.candles.length + (this.pad || 0);
        this.view.bars = Math.min(Math.max(20, old * factor), Math.max(30, total));
        this.view.start += (old - this.view.bars) * Math.min(Math.max(fx, 0), 1);
        this._clamp(); this.draw();
      }, { passive: false });
      cv.addEventListener("dblclick", () => { this.setData(this.d, false); });
    }
    _clamp() {
      const total = this.d.candles.length + (this.pad || 0);
      this.view.start = Math.max(-5, Math.min(this.view.start, total - this.view.bars + 5));
    }
    _x(i) { return this.padL + ((i - this.view.start) + 0.5) * (this.plotW / this.view.bars); }
    _idxAtX(x) { return Math.round((x - this.padL) / (this.plotW / this.view.bars) + this.view.start - 0.5); }
    _idxOfTime(t) {
      const c = this.d.candles; let lo = 0, hi = c.length - 1;
      if (!c.length) return -1;
      if (t <= c[0][0]) return 0;
      if (t >= c[hi][0]) return hi + (t - c[hi][0]) / this.d.tf;
      while (lo < hi) { const m = (lo + hi + 1) >> 1; if (c[m][0] <= t) lo = m; else hi = m - 1; }
      return lo;
    }

    draw() {
      const ctx = this.ctx; if (!ctx) return;
      const W = this.W, H = this.H, c = this.d.candles;
      ctx.clearRect(0, 0, W, H);
      this.padL = 6; this.padR = 62; this.padT = 8; this.padB = 22;
      this.plotW = W - this.padL - this.padR;
      const showVol = this.opts.volume, showRsi = this.opts.rsi && this.d.rsi;
      const innerH = H - this.padT - this.padB;
      const rsiH = showRsi ? innerH * 0.17 : 0, volH = showVol ? innerH * 0.14 : 0, gap = (showRsi ? 8 : 0) + (showVol ? 6 : 0);
      const priceH = innerH - rsiH - volH - gap;
      const pTop = this.padT, vTop = pTop + priceH + (showVol ? 6 : 0), rTop = vTop + volH + (showRsi ? 8 : 0);
      this.priceH = priceH;
      if (!c.length) return;
      const i0 = Math.max(0, Math.floor(this.view.start)), i1 = Math.min(c.length - 1, Math.ceil(this.view.start + this.view.bars));
      const bw = this.plotW / this.view.bars;
      // price range over the visible window (+ forecast and key levels so they are never clipped)
      let lo = Infinity, hi = -Infinity;
      for (let i = i0; i <= i1; i++) { lo = Math.min(lo, c[i][3]); hi = Math.max(hi, c[i][2]); }
      const extra = [];
      if (this.layers.bb && this.d.bb_lo) for (let i = i0; i <= i1; i++) { const a = this.d.bb_lo[i], b = this.d.bb_up[i]; if (a != null) extra.push(a); if (b != null) extra.push(b); }
      if (this.layers.forecast && this.d.cone) this.d.cone.forEach((p) => extra.push(p.lo, p.hi));
      if (this.layers.levels && this.d.levels) this.d.levels.forEach((l) => extra.push(l.price));
      if (this.layers.levels && this.d.zoneBox) extra.push(this.d.zoneBox.lo, this.d.zoneBox.hi);
      extra.forEach((v) => { if (isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } });
      const padP = (hi - lo) * 0.06 || hi * 0.01; lo -= padP; hi += padP;
      const y = (p) => { const a = this.anim, last = c[c.length - 1][4]; const q = last + (p - last) * (0.55 + 0.45 * a); return pTop + (1 - (q - lo) / (hi - lo)) * priceH; };
      this._y = y; this._lo = lo; this._hi = hi;

      const grid = css("--hair"), txt = css("--text-3"), up = css("--up"), dn = css("--down"), upA = css("--up-a"), dnA = css("--down-a");
      ctx.font = "11px " + css("--mono"); ctx.textBaseline = "middle";
      // grid + price axis
      ctx.strokeStyle = grid; ctx.fillStyle = txt; ctx.lineWidth = 1;
      ctx.textAlign = "left";
      niceTicks(lo, hi, 6).forEach((v) => {
        const yy = Math.round(y(v)) + 0.5; if (yy < pTop || yy > pTop + priceH) return;
        ctx.beginPath(); ctx.moveTo(this.padL, yy); ctx.lineTo(W - this.padR, yy); ctx.stroke();
        ctx.fillText(fmtPrice(v), W - this.padR + 8, yy);
      });
      // time axis
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      const every = Math.max(1, Math.round(110 / bw));
      for (let i = Math.ceil(this.view.start / every) * every; i < this.view.start + this.view.bars; i += every) {
        if (i < 0 || i >= c.length) continue;
        const x = this._x(i); if (x < this.padL + 20 || x > W - this.padR - 20) continue;
        ctx.fillStyle = txt; ctx.fillText(fmtTime(c[i][0], this.d.tf, false), x, H - this.padB + 6);
        ctx.strokeStyle = grid; ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, pTop); ctx.lineTo(Math.round(x) + 0.5, pTop + priceH); ctx.stroke();
      }
      ctx.textBaseline = "middle";

      ctx.save(); ctx.beginPath(); ctx.rect(this.padL, 0, this.plotW, H); ctx.clip();
      // S/R zones
      if (this.layers.zones && this.d.zones) this.d.zones.forEach((z) => {
        const y1 = y(z.high), y2 = y(z.low);
        ctx.fillStyle = z.kind === "support" ? rgba("--up-rgb", 0.07) : rgba("--down-rgb", 0.07);
        ctx.fillRect(this.padL, Math.min(y1, y2), this.plotW, Math.max(2, Math.abs(y2 - y1)));
      });
      // Bollinger band
      if (this.layers.bb && this.d.bb_up) {
        ctx.fillStyle = rgba("--ink-rgb", 0.06); ctx.beginPath(); let started = false;
        for (let i = i0; i <= i1; i++) { const v = this.d.bb_up[i]; if (v == null) continue; const x = this._x(i), yy = y(v); started ? ctx.lineTo(x, yy) : ctx.moveTo(x, yy); started = true; }
        for (let i = i1; i >= i0; i--) { const v = this.d.bb_lo[i]; if (v == null) continue; ctx.lineTo(this._x(i), y(v)); }
        ctx.closePath(); ctx.fill();
      }
      // volume
      if (showVol) {
        let vmax = 0; for (let i = i0; i <= i1; i++) vmax = Math.max(vmax, c[i][5]);
        for (let i = i0; i <= i1; i++) {
          const h = vmax ? (c[i][5] / vmax) * volH * this.anim : 0;
          ctx.fillStyle = c[i][4] >= c[i][1] ? upA : dnA;
          ctx.fillRect(this._x(i) - Math.max(1, bw * 0.34), vTop + volH - h, Math.max(1, bw * 0.68), h);
        }
      }
      // candles
      for (let i = i0; i <= i1; i++) {
        const [, o, h, l, cl] = c[i], x = this._x(i), isUp = cl >= o, col = isUp ? up : dn;
        ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 1;
        const xx = Math.round(x) + 0.5;
        ctx.beginPath(); ctx.moveTo(xx, y(h)); ctx.lineTo(xx, y(l)); ctx.stroke();
        const top = y(Math.max(o, cl)), bot = y(Math.min(o, cl)), w = Math.max(1, Math.floor(bw * 0.68));
        ctx.fillRect(Math.round(x - w / 2), Math.round(top), w, Math.max(1, Math.round(bot - top)));
      }
      // forming (still open) bar, drawn hollow
      const f = this.d.forming;
      if (f && c.length) {
        const i = c.length, x = this._x(i), isUp = f.close >= f.open, col = isUp ? up : dn;
        ctx.strokeStyle = col; ctx.setLineDash([2, 2]);
        ctx.strokeRect(Math.round(x - bw * 0.34), y(Math.max(f.open, f.close)), Math.max(2, bw * 0.68), Math.max(1, Math.abs(y(f.open) - y(f.close))));
        ctx.setLineDash([]);
      }
      // moving averages
      const line = (arr, color, wd) => {
        if (!arr) return; ctx.strokeStyle = color; ctx.lineWidth = wd; ctx.beginPath(); let s = false;
        for (let i = i0; i <= i1; i++) { const v = arr[i]; if (v == null) { s = false; continue; } const x = this._x(i), yy = y(v); s ? ctx.lineTo(x, yy) : ctx.moveTo(x, yy); s = true; }
        ctx.stroke();
      };
      if (this.layers.sma20) line(this.d.sma20, css("--accent-warm"), 1.2);
      if (this.layers.sma50) line(this.d.sma50, css("--accent-cool"), 1.2);
      if (this.layers.bb) { line(this.d.bb_up, rgba("--ink-rgb", 0.45), 1); line(this.d.bb_lo, rgba("--ink-rgb", 0.45), 1); }
      // forecast cone (beyond the last bar)
      const cone = this.d.cone;
      if (this.layers.forecast && cone && cone.length > 1) {
        const base = c.length - 1;
        ctx.beginPath();
        cone.forEach((p, k) => { const x = this._x(base + k), yy = y(p.hi); k ? ctx.lineTo(x, yy) : ctx.moveTo(x, yy); });
        for (let k = cone.length - 1; k >= 0; k--) ctx.lineTo(this._x(base + k), y(cone[k].lo));
        ctx.closePath(); ctx.fillStyle = rgba("--ink-rgb", 0.11); ctx.fill();
        ctx.strokeStyle = rgba("--ink-rgb", 0.8); ctx.setLineDash([5, 4]); ctx.lineWidth = 1.2; ctx.beginPath();
        cone.forEach((p, k) => { const x = this._x(base + k), yy = y(p.mid); k ? ctx.lineTo(x, yy) : ctx.moveTo(x, yy); });
        ctx.stroke(); ctx.setLineDash([]);
      }
      // signal levels + entry zone
      if (this.layers.levels) {
        const zb = this.d.zoneBox;
        if (zb) {
          const x0 = this._x(c.length - 1), y1 = y(zb.hi), y2 = y(zb.lo);
          ctx.fillStyle = zb.color || rgba("--up-rgb", 0.14);
          ctx.fillRect(x0, Math.min(y1, y2), this.plotW, Math.max(2, Math.abs(y2 - y1)));
        }
        (this.d.levels || []).forEach((l) => {
          const yy = Math.round(y(l.price)) + 0.5;
          ctx.strokeStyle = l.color; ctx.lineWidth = 1; ctx.setLineDash(l.dash || [4, 4]);
          ctx.beginPath(); ctx.moveTo(this._x(c.length - 1), yy); ctx.lineTo(W - this.padR, yy); ctx.stroke(); ctx.setLineDash([]);
        });
      }
      // trade markers (out-of-sample backtest trades)
      if (this.layers.markers && this.d.markers) {
        this.d.markers.forEach((m) => {
          const ie = this._idxOfTime(m.t), ix = this._idxOfTime(m.x);
          if (ie < i0 - 2 && ix < i0 - 2) return; if (ie > i1 + 2) return;
          const xe = this._x(ie), xx = this._x(ix), win = m.ret > 0, col = win ? up : dn;
          ctx.strokeStyle = col; ctx.globalAlpha = 0.55; ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(xe, y(m.entry)); ctx.lineTo(xx, y(m.exit)); ctx.stroke(); ctx.globalAlpha = 1;
          ctx.fillStyle = m.side === "LONG" ? up : dn;
          const ty = y(m.entry), s = 4;
          ctx.beginPath();
          if (m.side === "LONG") { ctx.moveTo(xe, ty - s - 1); ctx.lineTo(xe - s, ty + s - 1); ctx.lineTo(xe + s, ty + s - 1); }
          else { ctx.moveTo(xe, ty + s + 1); ctx.lineTo(xe - s, ty - s + 1); ctx.lineTo(xe + s, ty - s + 1); }
          ctx.closePath(); ctx.fill();
          ctx.fillStyle = col; ctx.beginPath(); ctx.arc(xx, y(m.exit), 2.2, 0, 6.3); ctx.fill();
        });
      }
      ctx.restore();

      // RSI pane
      if (showRsi) {
        ctx.strokeStyle = grid; ctx.strokeRect(this.padL + 0.5, rTop + 0.5, this.plotW - 1, rsiH - 1);
        [30, 70].forEach((lv) => { const yy = rTop + (1 - lv / 100) * rsiH; ctx.beginPath(); ctx.setLineDash([2, 4]); ctx.moveTo(this.padL, yy); ctx.lineTo(W - this.padR, yy); ctx.stroke(); ctx.setLineDash([]); });
        ctx.save(); ctx.beginPath(); ctx.rect(this.padL, rTop, this.plotW, rsiH); ctx.clip();
        ctx.strokeStyle = css("--accent-cool"); ctx.lineWidth = 1.2; ctx.beginPath(); let s = false;
        for (let i = i0; i <= i1; i++) { const v = this.d.rsi[i]; if (v == null) { s = false; continue; } const yy = rTop + (1 - v / 100) * rsiH; s ? ctx.lineTo(this._x(i), yy) : ctx.moveTo(this._x(i), yy); s = true; }
        ctx.stroke(); ctx.restore();
        ctx.fillStyle = txt; ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillText("RSI 14", W - this.padR + 8, rTop + rsiH / 2);
      }

      // last price tag
      const lastC = c[c.length - 1][4], ly = y(lastC);
      ctx.fillStyle = c[c.length - 1][4] >= c[c.length - 1][1] ? up : dn;
      ctx.fillRect(W - this.padR + 2, ly - 9, this.padR - 4, 18);
      ctx.fillStyle = css("--on-up"); ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.font = "600 11px " + css("--mono");
      ctx.fillText(fmtPrice(lastC), W - this.padR / 2, ly + 0.5);
      // level labels
      if (this.layers.levels && this.d.levels) this.d.levels.forEach((l) => {
        const yy = y(l.price);
        ctx.fillStyle = l.color; ctx.textAlign = "left"; ctx.font = "500 10px " + css("--mono");
        ctx.fillText(l.label, this._x(c.length - 1) + 6, yy - 7);
      });
      this._crosshair(ctx, c, y, lo, hi, pTop, priceH);
    }

    _crosshair(ctx, c, y, lo, hi, pTop, priceH) {
      const m = this.mouse; if (!m || m.x < this.padL || m.x > this.W - this.padR) { this.tip.style.opacity = 0; return; }
      const i = this._idxAtX(m.x), W = this.W, H = this.H;
      ctx.strokeStyle = rgba("--ink-rgb", 0.35); ctx.setLineDash([3, 3]); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(Math.round(m.x) + 0.5, pTop); ctx.lineTo(Math.round(m.x) + 0.5, H - this.padB); ctx.stroke();
      if (m.y >= pTop && m.y <= pTop + priceH) { ctx.beginPath(); ctx.moveTo(this.padL, Math.round(m.y) + 0.5); ctx.lineTo(W - this.padR, Math.round(m.y) + 0.5); ctx.stroke(); }
      ctx.setLineDash([]);
      if (m.y >= pTop && m.y <= pTop + priceH) {
        const price = lo + (1 - (m.y - pTop) / priceH) * (hi - lo);
        ctx.fillStyle = css("--surface-3"); ctx.fillRect(W - this.padR + 2, m.y - 9, this.padR - 4, 18);
        ctx.fillStyle = css("--text"); ctx.textAlign = "center"; ctx.font = "11px " + css("--mono"); ctx.fillText(fmtPrice(price), W - this.padR / 2, m.y + 0.5);
      }
      if (i >= 0 && i < c.length) {
        const [t, o, h, l, cl, v] = c[i], chg = ((cl / o - 1) * 100).toFixed(2);
        let extra = "";
        (this.d.markers || []).forEach((mk) => { if (Math.abs(this._idxOfTime(mk.t) - i) < 0.5) extra += `<div class="tip-m ${mk.ret > 0 ? "pos" : "neg"}">${mk.side} entry · ${(mk.ret * 100).toFixed(2)}% net · ${mk.reason}</div>`; });
        this.tip.innerHTML = `<div class="tip-t">${fmtTime(t, this.d.tf, true)} UTC</div><div class="tip-g"><span>O</span>${fmtPrice(o)}<span>H</span>${fmtPrice(h)}<span>L</span>${fmtPrice(l)}<span>C</span>${fmtPrice(cl)}</div><div class="tip-g"><span>Vol</span>${v.toLocaleString("en-US", { maximumFractionDigits: 2 })}<span>Chg</span>${chg}%</div>${extra}`;
        const tw = 190, left = m.x + 16 + tw > this.W - this.padR ? m.x - tw - 12 : m.x + 16;
        this.tip.style.transform = `translate(${Math.max(4, left)}px, ${Math.max(4, Math.min(m.y + 12, this.H - 120))}px)`;
        this.tip.style.opacity = 1;
      } else this.tip.style.opacity = 0;
    }
  }

  /* Small line/area chart for equity curves and drawdowns. series: [{name,color,pts:[[t,v]...],dash}] */
  class LineChart {
    constructor(host, opts = {}) {
      this.host = host; this.opts = Object.assign({ fmt: (v) => v.toFixed(0), area: false, zero: null }, opts);
      this.cv = document.createElement("canvas"); host.append(this.cv);
      this.tip = document.createElement("div"); this.tip.className = "chart-tip"; host.append(this.tip);
      this.series = []; this.mouse = null;
      this.cv.addEventListener("pointermove", (e) => { const r = this.cv.getBoundingClientRect(); this.mouse = { x: e.clientX - r.left, y: e.clientY - r.top }; this.draw(); });
      this.cv.addEventListener("pointerleave", () => { this.mouse = null; this.tip.style.opacity = 0; this.draw(); });
      new ResizeObserver(() => this.resize()).observe(host); this.resize();
    }
    resize() {
      const r = this.host.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
      this.W = Math.max(160, r.width); this.H = Math.max(100, r.height);
      this.cv.width = this.W * dpr; this.cv.height = this.H * dpr; this.cv.style.width = this.W + "px"; this.cv.style.height = this.H + "px";
      this.ctx = this.cv.getContext("2d"); this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0); this.draw();
    }
    set(series) {
      this.series = series;
      if (reduce) { this.k = 1; this.draw(); return; }
      const t0 = performance.now(); const tick = (n) => { this.k = easeOut(Math.min(1, (n - t0) / 600)); this.draw(); if (this.k < 1) requestAnimationFrame(tick); };
      requestAnimationFrame(tick);
    }
    draw() {
      const ctx = this.ctx; if (!ctx) return; const W = this.W, H = this.H, k = this.k == null ? 1 : this.k;
      ctx.clearRect(0, 0, W, H);
      const all = this.series.flatMap((s) => s.pts); if (!all.length) return;
      const pl = 6, pr = 54, pt = 8, pb = 20;
      let t0 = Infinity, t1 = -Infinity, lo = Infinity, hi = -Infinity;
      all.forEach(([t, v]) => { t0 = Math.min(t0, t); t1 = Math.max(t1, t); lo = Math.min(lo, v); hi = Math.max(hi, v); });
      if (this.opts.zero != null) { lo = Math.min(lo, this.opts.zero); hi = Math.max(hi, this.opts.zero); }
      const padv = (hi - lo) * 0.08 || 1; lo -= padv; hi += padv;
      const X = (t) => pl + ((t - t0) / (t1 - t0 || 1)) * (W - pl - pr), Y = (v) => pt + (1 - (v - lo) / (hi - lo)) * (H - pt - pb);
      ctx.font = "11px " + css("--mono"); ctx.strokeStyle = css("--hair"); ctx.fillStyle = css("--text-3"); ctx.textAlign = "left"; ctx.textBaseline = "middle";
      niceTicks(lo, hi, 4).forEach((v) => { const yy = Math.round(Y(v)) + 0.5; ctx.beginPath(); ctx.moveTo(pl, yy); ctx.lineTo(W - pr, yy); ctx.stroke(); ctx.fillText(this.opts.fmt(v), W - pr + 6, yy); });
      if (this.opts.zero != null) { ctx.strokeStyle = rgba("--ink-rgb", 0.25); const z = Math.round(Y(this.opts.zero)) + 0.5; ctx.beginPath(); ctx.moveTo(pl, z); ctx.lineTo(W - pr, z); ctx.stroke(); }
      ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillStyle = css("--text-3");
      [0, 0.5, 1].forEach((f) => { const t = t0 + (t1 - t0) * f; ctx.textAlign = f === 0 ? "left" : f === 1 ? "right" : "center"; ctx.fillText(fmtTime(t, 86400), pl + f * (W - pl - pr) + (f === 1 ? 0 : 0), H - pb + 5); });
      ctx.save(); ctx.beginPath(); ctx.rect(pl, 0, (W - pl - pr) * k + 1, H); ctx.clip();
      this.series.forEach((s) => {
        ctx.strokeStyle = s.color; ctx.lineWidth = s.w || 1.4; ctx.setLineDash(s.dash || []); ctx.beginPath();
        s.pts.forEach(([t, v], i) => { const x = X(t), y = Y(v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); ctx.setLineDash([]);
        if (this.opts.area && s.area) { ctx.lineTo(X(s.pts[s.pts.length - 1][0]), Y(this.opts.zero ?? lo)); ctx.lineTo(X(s.pts[0][0]), Y(this.opts.zero ?? lo)); ctx.closePath(); ctx.fillStyle = s.area; ctx.fill(); }
      });
      ctx.restore();
      const m = this.mouse;
      if (m && m.x > pl && m.x < W - pr) {
        const tt = t0 + ((m.x - pl) / (W - pl - pr)) * (t1 - t0);
        ctx.strokeStyle = rgba("--ink-rgb", 0.3); ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(m.x, pt); ctx.lineTo(m.x, H - pb); ctx.stroke(); ctx.setLineDash([]);
        let html = `<div class="tip-t">${fmtTime(tt, 86400)}</div>`;
        this.series.forEach((s) => { let best = s.pts[0], bd = Infinity; s.pts.forEach((p) => { const d = Math.abs(p[0] - tt); if (d < bd) { bd = d; best = p; } }); html += `<div class="tip-line"><i style="background:${s.color}"></i>${s.name}<b>${this.opts.fmt(best[1])}</b></div>`; });
        this.tip.innerHTML = html; this.tip.style.transform = `translate(${m.x > W / 2 ? m.x - 200 : m.x + 14}px, ${Math.max(4, Math.min(m.y, H - 90))}px)`; this.tip.style.opacity = 1;
      } else this.tip.style.opacity = 0;
    }
  }

  window.QL = Object.assign(window.QL || {}, { CandleChart, LineChart, fmtTime, fmtPrice });
})();
