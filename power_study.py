"""Validate the validator.

Runs the FULL pipeline on many simulated markets and reports how often each verdict is produced:
  * NULL markets  (pure random process)         -> the false-positive rate of the edge verdict
  * EDGE markets  (small planted persistent drift) -> the power of the edge verdict
It also reports per-gate pass rates so you can see which checks actually discriminate.

Protocol: use one block of seeds to look at behaviour/tune gates (--offset 0), and a DIFFERENT block (--offset 100)
for the confirmation run whose numbers are shipped in server/calibration.json (--write).

    python scripts/power_study.py --n 20 --offset 0
    python scripts/power_study.py --n 20 --offset 100 --write
"""
import argparse, json, os, sys, time, datetime
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def one(args):
    kind, i, tf, days, horizon, label = args
    from server.pipeline import Params, run_analysis, GATES
    src = "simulated" if kind == "null" else f"simulated_edge:{int(kind[1:]) / 100}"   # e.g. e25 -> strength 0.25
    t = time.time()
    try:
        a = run_analysis(Params(source=src, symbol=f"{kind.upper()}{i}", tf=tf, days=days, horizon=horizon,
                                label=label, fast=True))
    except Exception as e:  # noqa: BLE001
        return {"kind": kind, "i": i, "error": str(e)}
    v = a.payload["validation"]; ev = v["assessment"]; inf = v["inference"]["test"]
    return {"kind": kind, "i": i, "edge": ev["edge"], "n_pass": ev["n_pass"], "checks": [c["ok"] for c in ev["checks"]],
            "names": [c["name"] for c in ev["checks"]], "primary": v["primary"],
            "test_net_bps": a.payload["strategies"]["primary"]["test"]["net_bps_per_trade"],
            "test_gross_bps": a.payload["strategies"]["primary"]["test"]["gross_bps_per_trade"],
            "perm_p": (inf["permutation"] or {}).get("p_value"), "psr": inf["psr"], "secs": time.time() - t}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20); ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--tf", default="1h"); ap.add_argument("--days", type=int, default=300)
    ap.add_argument("--horizon", type=int, default=12); ap.add_argument("--label", default="fixed")
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", default=None); ap.add_argument("--edges", default="0.12,0.25,0.5", help="planted edge strengths")
    a = ap.parse_args()
    kinds = ["null"] + [f"e{int(float(x) * 100)}" for x in a.edges.split(",")]
    jobs = [(k, a.offset + i, a.tf, a.days, a.horizon, a.label) for i in range(a.n) for k in kinds]
    t0 = time.time(); rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one, jobs):
            rows.append(r)
            print(f"[{time.time()-t0:6.0f}s] {r['kind']:4s} {r['i']:3d} ->", r.get("edge", r.get("error")), r.get("n_pass", ""), flush=True)
    from server.pipeline import GATES
    summary = {"config": {"tf": a.tf, "days": a.days, "horizon": a.horizon, "label": a.label, "n_per_kind": a.n,
                          "seed_offset": a.offset, "gates": GATES, "date": datetime.date.today().isoformat()}}
    for kind in kinds:
        ok = [r for r in rows if r["kind"] == kind and "error" not in r]
        n = len(ok)
        if not n:
            continue
        names = ok[0]["names"]
        summary[kind] = {
            "n": n,
            "demonstrated": sum(r["edge"] == "demonstrated" for r in ok) / n,
            "predictive": sum(r["edge"] == "predictive" for r in ok) / n,
            "weak": sum(r["edge"] == "weak" for r in ok) / n,
            "none": sum(r["edge"] == "none" for r in ok) / n,
            "mean_checks_passed": sum(r["n_pass"] for r in ok) / n,
            "gate_pass_rates": {nm[:70]: sum(r["checks"][j] for r in ok) / n for j, nm in enumerate(names)},
            "mean_test_gross_bps": sum((r["test_gross_bps"] or 0) for r in ok) / n,
            "mean_test_net_bps": sum((r["test_net_bps"] or 0) for r in ok) / n,
            "primary_models": {m: sum(r["primary"] == m for r in ok) for m in {r["primary"] for r in ok}},
        }
    print(json.dumps(summary, indent=2))
    tag = f"{a.offset}"
    path = a.out or os.path.join("/tmp", f"power_study_{tag}.json")
    json.dump({"summary": summary, "rows": rows}, open(path, "w"), indent=1)
    if a.write:
        cal = {"summary": summary, "note": "Measured on SIMULATED markets (null = random process; edge = planted persistent drift). "
               "These rates describe the validator's behaviour on synthetic data, not on real markets."}
        json.dump(cal, open(os.path.join(os.path.dirname(__file__), "..", "server", "calibration.json"), "w"), indent=2)
        print("wrote server/calibration.json")


if __name__ == "__main__":
    main()
