"""Simulated yields and the expiry-date share. Rules: letter/analysis_plan.md, Addendum 9.

    python3 -I analysis/27_v5_simulation_dates.py
"""
from __future__ import annotations
import importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "output" / "tables"
def load(n, f):
    spec = importlib.util.spec_from_file_location(n, ROOT / "analysis" / f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
m19 = load("m19", "19_v3_mean_reversion.py"); reg, hd, ch = m19.reg, m19.hd, m19.ch; bp, DAY, REPS = 1e4, 86400, 2000
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40); pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
A = pd.read_csv(OUT / "v3_panel.csv"); B = A.dropna(subset=["m90"]).reset_index(drop=True).copy()
H = [c for c in hd(B)]

# ---------- A. simulation
cr = ch.chain_rates(); ser = {k: g.set_index("ts").rate.sort_index() for k, g in cr.groupby(["chain_id", "sy_addr"])}
B["t"] = [int(pd.Timestamp(d).timestamp()) for d in B.obs_date]; B["T"] = [int(pd.Timestamp(e).timestamp()) for e in B.expiry]
mkts = []
for mk, g in B.groupby("mk", sort=False):
    s_ = ser[(g.chain_id.iloc[0], g.sy_addr.iloc[0])]; d0, T = g.t.min() - 90 * DAY, g["T"].iloc[0]
    grid = np.arange(d0, T + 1, DAY); L = np.interp(grid, s_.index.values, np.log(s_.values)); x = np.diff(L)
    it = ((g.t.values - d0) // DAY).astype(int); iT = len(grid) - 1
    mkts.append({"mk": mk, "idx": g.index.values, "x": x, "it": it, "iT": iT, "yrs": (T - g.t.values) / DAY / 365, "tail": (T - grid[-1]) / DAY})
def rm(m, x):
    c = np.concatenate([[0], np.cumsum(x)]); return (c[m["iT"]] - c[m["it"]]) / m["yrs"], (c[m["it"]] - c[m["it"] - 90]) * 365 / 90
r0, m0 = np.empty(len(B)), np.empty(len(B))
for m in mkts: r0[m["idx"]], m0[m["idx"]] = rm(m, m["x"])
print("=== A. check of the reconstruction: max |r - r_panel| %.1f bp, max |m - m_panel| %.1f bp; median days simulated per market %.0f" % (np.abs(r0 - B.r).max() * bp, np.abs(m0 - B.m90).max() * bp, np.median([len(m["x"]) for m in mkts])))

G = B.mk.values; codes = pd.factorize(G)[0]; nmk = codes.max() + 1; cnt = np.bincount(codes)
def dm(v): return v - (np.bincount(codes, v, nmk) / cnt)[codes]
Hd = np.column_stack([dm(B[c].values.astype(float)) for c in H]); Hd = Hd[:, Hd.std(0) > 1e-12]
q5 = (B.q == 5).values
def stats_(r, y, m):
    rd, yd, md = dm(r), dm(y), dm(m); o = {}
    b = np.linalg.lstsq(np.column_stack([yd, md, Hd]), rd, rcond=None)[0]; o["b_y"], o["b_m"] = b[0], b[1]
    o["b_m_alone"] = np.linalg.lstsq(np.column_stack([md, Hd]), rd, rcond=None)[0][0]; o["b_y_alone"] = np.linalg.lstsq(np.column_stack([yd, Hd]), rd, rcond=None)[0][0]
    g = (np.abs(dm(m - r)) - np.abs(dm(y - r))) * bp; o["gain_all"], o["gain_q5"] = g.mean(), g[q5].mean()
    o["raw_gain"] = (np.abs(m - r) - np.abs(y - r)).mean() * bp
    return o
act = stats_(B.r.values, B.y.values, B.m90.values); print("   data:", {k: round(v, 2) for k, v in act.items()})
rng = np.random.default_rng(20261222); spread = (B.y - B.m90).values; yact = B.y.values
def sim(m, kind):
    x = m["x"]; n = len(x); mu, sd = x.mean(), x.std()
    if kind == "N1": return mu + sd * rng.standard_normal(n)
    if kind == "N2":
        d = x - mu; den = (d[:-1] ** 2).sum(); phi = float(np.clip((d[1:] * d[:-1]).sum() / den, 0, .99)) if den > 0 else 0.0
        e = rng.standard_normal(n) * sd * np.sqrt(1 - phi ** 2); z = np.empty(n); z[0] = rng.standard_normal() * sd
        for i in range(1, n): z[i] = phi * z[i - 1] + e[i]
        return mu + z
    k = int(np.ceil(n / 30)); st = rng.integers(0, n, k); return np.concatenate([np.take(x, np.arange(s, s + 30), mode="wrap") for s in st])[:n]
rows = []
for kind in ("N1", "N2", "N3"):
    res = {"a": [], "b": []}
    for _ in range(REPS):
        r, m_ = np.empty(len(B)), np.empty(len(B))
        for m in mkts: r[m["idx"]], m_[m["idx"]] = rm(m, sim(m, kind))
        res["a"].append(stats_(r, m_ + spread, m_)); res["b"].append(stats_(r, yact, m_))
    for form in ("a", "b"):
        D = pd.DataFrame(res[form])
        for k in D.columns:
            v = D[k].values; rows.append({"process": kind, "fixed_yield": {"a": "simulated m + actual spread", "b": "actual y"}[form], "stat": k, "data": act[k], "sim_mean": v.mean(), "sim_sd": v.std(), "p2.5": np.percentile(v, 2.5), "p97.5": np.percentile(v, 97.5), "share_sim_ge_data": (v >= act[k]).mean(), "share_sim_le_data": (v <= act[k]).mean()})
S = pd.DataFrame(rows); S.to_csv(OUT / "v5_simulation.csv", index=False); print(S.to_string(index=False))

# ---------- B. expiry dates
print("\n=== B. Variance shares: between expiry dates, between markets within dates, within markets")
def shares(d, v):
    e = d[v].values; tot = ((e - e.mean()) ** 2).sum(); n = len(e)
    def r2(key):
        mu = pd.Series(e).groupby(d[key].values).transform("mean").values; k = d[key].nunique(); r = 1 - ((e - mu) ** 2).sum() / tot; return r, 1 - (1 - r) * (n - 1) / (n - k), k
    return r2("expiry_date"), r2("mk"), r2("underlying_asset")
rng2 = np.random.default_rng(20261222); rows = []
for lab, d, v in (("y - r, 403", A.assign(e=A.y - A.r), "e"), ("y - r, 331", B.assign(e=B.y - B.r), "e"), ("m - r, 331", B.assign(e=B.m90 - B.r), "e"), ("y - m, 331", B.assign(e=B.y - B.m90), "e"), ("r, 331", B.assign(e=B.r), "e")):
    (rd, ard, kd), (rmk, armk, kmk), (ra, ara, ka) = shares(d, v); ref = []
    for _ in range(REPS):
        dd = d.copy(); dd["mk"] = dd.groupby("expiry_date").mk.transform(lambda s: rng2.permutation(s.values)); ref.append(shares(dd, v)[1][0] - rd)
    rows.append({"variable": lab, "n": len(d), "dates": kd, "markets": kmk, "between_dates": rd, "markets_within_dates": rmk - rd, "within_markets": 1 - rmk, "adj_between_dates": ard, "adj_markets_within_dates": armk - ard, "ref_mean_within_dates": np.mean(ref), "ref_p95": np.percentile(ref, 95), "p_perm": np.mean(np.array(ref) >= rmk - rd), "between_assets": ra})
V = pd.DataFrame(rows); V.to_csv(OUT / "v5_date_shares.csv", index=False); print(V.to_string(index=False))
nd = B.groupby("expiry_date").mk.nunique(); print(f"   expiry dates {len(nd)}; with one market {int((nd == 1).sum())}; markets per date median {nd.median():.0f}, max {nd.max()}")

print("\n=== Absolute errors after removing date-level means (bp); gain > 0: fixed yield more accurate than m")
def bound(d, mode):
    d = d.copy()
    for v in ("y", "m90"):
        e = (d[v] - d.r) * bp
        if mode == "raw": d[f"d_{v}"] = e
        elif mode == "market": d[f"d_{v}"] = e - e.groupby(d.mk).transform("mean")
        elif mode == "date": d[f"d_{v}"] = e - e.groupby(d.expiry_date).transform("mean")
        else:
            sd_, nd_ = e.groupby(d.expiry_date).transform("sum"), e.groupby(d.expiry_date).transform("size"); sm, nm = e.groupby(d.mk).transform("sum"), e.groupby(d.mk).transform("size")
            d[f"d_{v}"] = e - (sd_ - sm) / (nd_ - nm).replace(0, np.nan)
    d = d.dropna(subset=["d_y", "d_m90"]); out = []
    for sub, g in (("all", d), ("Q1 to Q4", d[d.q < 5]), ("Q5", d[d.q == 5])):
        x = g.assign(dl=g.d_m90.abs() - g.d_y.abs()); b, se, p, V_, n, G_, _ = reg(x, "dl", []); tc = stats.t.ppf(.975, max(G_ - 1, 1))
        out.append({"removed": mode, "subset": sub, "n": n, "markets": g.mk.nunique(), "MAE_m": g.d_m90.abs().mean(), "MAE_y": g.d_y.abs().mean(), "gain": b[0], "se": se[0], "p": p[0], "lo": b[0] - tc * se[0], "hi": b[0] + tc * se[0]})
    return out
multi = B[B.expiry_date.map(nd) > 1]
R = pd.DataFrame(bound(B, "raw") + bound(multi, "raw") + bound(B, "market") + bound(B, "date") + bound(B, "other markets, same date")); R.loc[3:5, "removed"] = "raw, dates with two or more markets"
R.to_csv(OUT / "v5_date_bound.csv", index=False); print(R.to_string(index=False))
