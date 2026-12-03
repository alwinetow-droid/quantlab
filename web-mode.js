/* Static-site mode: routes the front-end's /api/* calls to the in-browser Python engine instead of a server. */
(() => {
  const w = new Worker("worker.js", { type: "module" }), pend = new Map(), jobs = new Map();
  let n = 0;
  const Q = (window.QLWeb = { onBoot: null, onJob: null });
  w.onmessage = ({ data: m }) => {
    if (m.type === "boot") Q.onBoot && Q.onBoot(m.f, m.m);
    else if (m.type === "bootfail") Q.onBoot && Q.onBoot(-1, m.m);
    else if (m.type === "job") { const j = JSON.parse(m.data); jobs.set(m.id, j); Q.onJob && Q.onJob(j); }
    else if (m.type === "res") { pend.get(m.id)(m); pend.delete(m.id); }
  };
  const call = (method, path, body) => new Promise((res) => { pend.set(++n, res); w.postMessage({ id: n, method, path, body }); });
  Q.api = async (path, opts = {}) => {
    let body = opts.body;
    if (typeof body === "string") body = JSON.parse(body);
    else if (body instanceof FormData) {          // CSV upload: read the file here, send its text
      const o = {}; body.forEach((v, k) => { if (k !== "file") o[k] = v; });
      o.csv_text = await body.get("file").text(); body = o;
    }
    const m = await call(opts.method || "GET", path, body);
    const out = JSON.parse(m.text);
    if (m.status >= 400) throw new Error(out.detail || `Request failed (${m.status})`);
    return out;
  };
  Q.job = (id) => jobs.get(id);
})();
