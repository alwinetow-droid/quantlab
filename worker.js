/* In-browser engine: Pyodide in a module Web Worker (Pyodide 314 requires module workers). Loads the QuantLab Python package from ./py and answers API calls. */
import { loadPyodide } from "./pyodide/pyodide.mjs";

const post = (m) => self.postMessage(m);
const boot = async () => {
  post({ type: "boot", f: 0.03, m: "Starting the Python runtime" });
  const py = await loadPyodide({ indexURL: new URL("pyodide/", self.location).href });
  post({ type: "boot", f: 0.12, m: "Loading numpy, pandas, scipy and scikit-learn (cached after the first visit)" });
  await py.loadPackage(["numpy", "pandas", "scipy", "scikit-learn"]);
  post({ type: "boot", f: 0.85, m: "Loading the QuantLab engine" });
  const files = await (await fetch("py/manifest.json")).json();
  py.FS.mkdirTree("/home/pyodide/server");
  for (const f of files) py.FS.writeFile("/home/pyodide/" + f, new Uint8Array(await (await fetch("py/" + f)).arrayBuffer()));
  // the signal log must survive reloads: persist the sqlite file in IndexedDB
  py.FS.mkdirTree("/home/pyodide/data");
  py.FS.mount(py.FS.filesystems.IDBFS, {}, "/home/pyodide/data");
  await new Promise((r) => py.FS.syncfs(true, r));
  py.runPython("import sys; sys.path.insert(0, '/home/pyodide')");
  const handle = py.pyimport("server.web_api").handle;
  post({ type: "boot", f: 1, m: "Ready" });
  return { py, handle };
};
const ready = boot().catch((e) => { post({ type: "bootfail", m: String(e && e.message || e) }); throw e; });

self.onmessage = async (e) => {
  const { id, method, path, body } = e.data;
  try {
    const { py, handle } = await ready;
    const r = handle(method, path, body ? JSON.stringify(body) : "");
    const [status, text] = r.toJs(); r.destroy();
    if (method !== "GET") await new Promise((res) => py.FS.syncfs(false, res));
    post({ type: "res", id, status, text });
  } catch (err) {
    post({ type: "res", id, status: 500, text: JSON.stringify({ detail: "Engine failed to start: " + (err && err.message || err) }) });
  }
};
