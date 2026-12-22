"""Notional against the borrowing rate: Addendum 14 (letter/analysis_plan.md).

    python3 -I analysis/36_notional_borrow.py

Reads the borrowing index at the blocks already used (Compound `borrowIndex()` for the first version;
`getPrimeFactors(currencyId, blockTime)` for the third), for the markets of the screened sample.
Raw answers: data/raw/notional/borrow_calls.jsonl. Tables: output/tables/notional_borrow_results.csv,
notional_borrow_panel.csv.
"""
from __future__ import annotations
import importlib.util, json, sys, warnings, datetime as dt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "output" / "tables"; RAW = ROOT / "data" / "raw" / "notional"; bp = 1e4
def load(n, f):
    spec = importlib.util.spec_from_file_location(n, ROOT / "analysis" / f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
c = load("c32", "32_notional_collect.py"); reg = load("m19", "19_v3_mean_reversion.py").reg; CL = ["asset", "exp"]
pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40); pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
P = pd.read_csv(OUT / "notional_panel_screened_with_arb.csv"); main = set(pd.read_csv(OUT / "notional_panel_screened.csv")[["mk", "h"]].itertuples(index=False, name=None))
ID = {ch: {s: i for i, s in d.items()} for ch, d in c.SYM.items()}; blocks = json.loads((RAW / "blocks.json").read_text())
P["cid"] = [ID[ch][cu] for ch, cu in zip(P.chain, P.currency)]; P["t"] = P.obs_date.map(c.unix); P["Tm"] = P.maturity.map(c.unix); P["t0"] = P.t - c.Q
ct = {}
for l in (RAW / "calls.jsonl").open():
    r = json.loads(l)
    if r["method"] == "ctoken" and r["error"] == "": ct[r["currency"]] = r["to"]
path = RAW / "borrow_calls.jsonl"; done = {}
if path.exists():
    for l in path.open():
        r = json.loads(l)
        if r["error"] in ("", "revert"): done[(r["dep"], r["ts"], r["currency"])] = r
need = sorted({(d, int(ts), int(ci)) for d, ci, a, b, e in zip(P.dep, P.cid, P.t, P.Tm, P.t0) for ts in (a, b, e)} - set(done))
def one(k):
    dep, ts, ci = k; v = c.DEP[dep]; blk = blocks.get(f"{v[0]}:{ts}")
    to, data = (ct[ci], c.sel("borrowIndex()")) if v[2] == 2 else (v[1], c.sel("getPrimeFactors(uint16,uint256)") + c.arg(ci) + c.arg(ts))
    res, err = (None, "no block") if blk is None else c.call(v[6], to, data, blk)
    return {"dep": dep, "ts": ts, "currency": ci, "to": to, "block": blk, "result": res, "error": err, "pulled_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
print(len(need), "borrowing-index calls", flush=True)
with ThreadPoolExecutor(4) as ex, path.open("a") as f:
    for i, r in enumerate(ex.map(one, need), 1):
        f.write(json.dumps(r) + "\n"); done[(r["dep"], r["ts"], r["currency"])] = r
        if i % 200 == 0: f.flush(); print(i, flush=True)
W = lambda h: [int(h[2 + 64 * i:66 + 64 * i], 16) for i in range((len(h) - 2) // 64)] if h and len(h) >= 66 else None
def idx(dep, ts, ci, k):          # k: 0 supply factor (third version only), 1 borrowing index
    w = W(done.get((dep, int(ts), int(ci)), {}).get("result"))
    if not w: return np.nan
    return float(w[0]) if c.DEP[dep][2] == 2 and k == 1 else (float(w[k]) if c.DEP[dep][2] == 3 and len(w) > 1 else np.nan)
for nm, col in (("Bt", "t"), ("BT", "Tm"), ("B0", "t0")): P[nm] = [idx(d, ts, ci, 1) for d, ts, ci in zip(P.dep, P[col], P.cid)]
P["St"], P["ST"] = [idx(d, ts, ci, 0) for d, ts, ci in zip(P.dep, P.t, P.cid)], [idx(d, ts, ci, 0) for d, ts, ci in zip(P.dep, P.Tm, P.cid)]
P["rb"] = np.log(P.BT / P.Bt) / (P.h / 365); P["mb"] = np.log(P.Bt / P.B0) * 365 / 90
chk = (np.log(P.ST / P.St) / (P.h / 365) - P.r).dropna() * bp
print(f"supply factor against the index of Addendum 11 (third version, {len(chk)} forecasts): max abs difference in realised yield {chk.abs().max():.3f} bp")
print("forecasts", len(P), "with borrowing yields", int(P[["rb", "mb"]].notna().all(axis=1).sum()), "| unanswered calls", sum(r["error"] not in ("", "revert") for r in done.values()))
P["asset"], P["exp"], P["main"] = P.currency, P.maturity, [(m, h) in main for m, h in zip(P.mk, P.h)]
P.to_csv(OUT / "notional_borrow_panel.csv", index=False)

def tests(d, lab):
    d = d.dropna(subset=["rb", "mb"]).copy(); res = []
    d["wedge"] = (d.rb - d.r) * bp; g = d.groupby("mk")
    info = {"forecasts": len(d), "markets": d.mk.nunique(), "wedge_mean": d.wedge.mean(), "wedge_sd": d.wedge.std(), "wedge_between_share": 1 - ((d.wedge - g.wedge.transform("mean")) ** 2).sum() / ((d.wedge - d.wedge.mean()) ** 2).sum(),
            "share_y_between_r_and_rb": float(((d.y >= d.r) & (d.y <= d.rb)).mean()), "share_y_above_rb": float((d.y > d.rb).mean()), "share_y_below_r": float((d.y < d.r).mean())}
    for nm, R, M in (("deposit rate", d.r, d.m90), ("midpoint", (d.r + d.rb) / 2, (d.m90 + d.mb) / 2), ("borrowing rate", d.rb, d.mb)):
        x = d.assign(R=R, M=M); x["ey"], x["em"] = (x.y - x.R) * bp, (x.M - x.R) * bp; gg = x.groupby("mk"); x["gain"] = x.em.abs() - x.ey.abs()
        x["gain_dm"] = (x.em - gg.em.transform("mean")).abs() - (x.ey - gg.ey.transform("mean")).abs()
        o = {"sample": lab, "outcome": nm, "mean_err_y": x.ey.mean(), "mean_err_m": x.em.mean(), "mae_y": x.ey.abs().mean(), "mae_m": x.em.abs().mean()}
        b, se, *_ = reg(x, "ey", [], CL); o["mean_err_y_se"] = se[0]
        for k in ("gain", "gain_dm"): b, se, *_ = reg(x, k, [], CL); o[k], o[k + "_se"] = b[0], se[0]
        o["between_y"] = 1 - ((x.ey - gg.ey.transform("mean")) ** 2).sum() / ((x.ey - x.ey.mean()) ** 2).sum()
        for cc in ("R", "y", "M"): x[cc + "_w"] = (x[cc] - gg[cc].transform("mean")) * bp
        b, se, *_ = reg(x, "R_w", ["y_w", "M_w"], CL); o["fe_y"], o["fe_y_se"], o["fe_m"], o["fe_m_se"] = b[1], se[1], b[2], se[2]
        res.append({**o, **info})
    return res
R = pd.DataFrame(tests(P[P.main], "screened (main)") + tests(P, "screened, ARB period kept") + tests(P[P.main & (P.version == 2)], "first version") + tests(P[P.main & (P.version == 3)], "third version"))
R.to_csv(OUT / "notional_borrow_results.csv", index=False); print(R.set_index(["sample", "outcome"]).T.to_string())
