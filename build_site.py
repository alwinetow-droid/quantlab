"""Build the static, server-less site (GitHub Pages ready): the front-end, the Python engine and a self-hosted Pyodide.

    python scripts/build_site.py --download            # fetches the Pyodide release from GitHub (~340 MB, once)
    python scripts/build_site.py --pyodide DIR         # or use an already-extracted release folder

Output: ./site (override with --out). Serve it with any static host: `python -m http.server -d site`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYODIDE_VERSION = "314.0.8"          # Python 3.14, numpy 2.4, pandas 3.0, scipy 1.18, scikit-learn 1.8
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn"]
RUNTIME = ["pyodide.js", "pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]
SKIP_PY = {"main.py"}                # FastAPI transport is not shipped to the browser


def closure(lock: dict, names: list[str]) -> list[str]:
    seen: dict[str, str] = {}
    todo = list(names)
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        pkg = lock["packages"][n]
        seen[n] = pkg["file_name"]
        todo += pkg.get("depends", [])
    return sorted(seen.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pyodide", help="folder of an extracted Pyodide release (contains pyodide.js)")
    ap.add_argument("--download", action="store_true", help=f"download Pyodide {PYODIDE_VERSION} from GitHub")
    ap.add_argument("--out", default=str(ROOT / "site"))
    a = ap.parse_args()
    out, tmp = Path(a.out), None
    if a.download:
        tmp = tempfile.mkdtemp()
        url = f"https://github.com/pyodide/pyodide/releases/download/{PYODIDE_VERSION}/pyodide-{PYODIDE_VERSION}.tar.bz2"
        print("downloading", url)
        tgz = Path(tmp) / "p.tar.bz2"
        urllib.request.urlretrieve(url, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(tmp, filter="data")
        src = Path(tmp) / "pyodide"
    elif a.pyodide:
        src = Path(a.pyodide)
    else:
        ap.error("give --download or --pyodide DIR")
    if not (src / "pyodide.js").exists():
        raise SystemExit(f"{src} does not look like a Pyodide release (no pyodide.js)")

    if out.exists():
        shutil.rmtree(out)
    (out / "assets").mkdir(parents=True)
    (out / "py" / "server").mkdir(parents=True)
    (out / "pyodide").mkdir()
    (out / ".nojekyll").write_text("")

    web = ROOT / "web"
    html = (web / "index.html").read_text().replace(
        '<script src="assets/app.js">', '<script src="assets/web-mode.js"></script>\n<script src="assets/app.js">')
    (out / "index.html").write_text(html)
    for f in ("app.js", "chart.js", "styles.css", "web-mode.js"):
        shutil.copy(web / f, out / "assets" / f)
    shutil.copy(web / "worker.js", out / "worker.js")

    files = []
    for f in sorted((ROOT / "server").iterdir()):
        if f.suffix in (".py", ".json") and f.name not in SKIP_PY:
            shutil.copy(f, out / "py" / "server" / f.name)
            files.append(f"server/{f.name}")
    (out / "py" / "manifest.json").write_text(json.dumps(files))

    lock = json.loads((src / "pyodide-lock.json").read_text())
    for f in RUNTIME + closure(lock, PACKAGES):
        shutil.copy(src / f, out / "pyodide" / f)
    mb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"built {out}  ({mb:.0f} MB, {len(files)} python files)")
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
