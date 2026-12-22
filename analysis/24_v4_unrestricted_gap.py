"""Unrestricted regression by pool size and decomposition of the gap. Rules: letter/analysis_plan.md, Addendum 7.

    python3 -I analysis/24_v4_unrestricted_gap.py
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
m19 = load("m19", "19_v3_mean_reversion.py"); reg, hd, est = m19.reg, m19.hd, m19.est; bp = 1e4
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40); pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
A = pd.read_csv(OUT / "v3_panel.csv"); A["obs"], A["exp"] = pd.to_datetime(A.obs), pd.to_datetime(A.exp); B = A.dropna(subset=["m90"]).copy()


def unres(d, thr=1e6, extra=(), xs=("y", "m90"), lab="", cl=("underlying_asset", "expiry_date")):
    d = d.copy(); d["big"] = (d.tvl_obs >= thr) * 1.0; cols = list(xs) + ["big"]
    for x in xs: d[f"{x}_b"] = d[x] * d.big; cols.append(f"{x}_b")
    cols += list(extra) + hd(d)
    b, se, p, V, n, G, r2 = reg(d, "r", cols, list(cl)); df = max(G - 1, 1); tc = stats.t.ppf(.975, df); ix = lambda c: 1 + cols.index(c)
    def lin(w_): w = np.zeros(len(b)); [w.__setitem__(ix(c), v) for c, v in w_.items()]; e, s_ = w @ b, float(np.sqrt(w @ V @ w)); return e, s_, 2 * stats.t.sf(abs(e / s_), df)
    out = {"spec": lab, "n": n, "n_big": int(d.big.sum()), "clusters": G, "r2": r2}
    for x in xs:
        out[f"{x}_small"], out[f"se_{x}_small"], _ = lin({x: 1}); out[f"{x}_big"], out[f"se_{x}_big"], _ = lin({x: 1, f"{x}_b": 1}); out[f"{x}_diff"], out[f"se_{x}_diff"], out[f"p_{x}_diff"] = lin({f"{x}_b": 1})
    out["lo_y_diff"], out["hi_y_diff"] = out["y_diff"] - tc * out["se_y_diff"], out["y_diff"] + tc * out["se_y_diff"]
    for g, w_ in (("small", {x: 1 for x in xs}), ("big", {**{x: 1 for x in xs}, **{f"{x}_b": 1 for x in xs}})):
        w = np.zeros(len(b)); [w.__setitem__(ix(c), v) for c, v in w_.items()]; e, s_ = w @ b - 1, float(np.sqrt(w @ V @ w)); out[f"sum_{g}"], out[f"p_sum1_{g}"] = e + 1, 2 * stats.t.sf(abs(e / s_), df)
    return out


def restricted(d, x, thr=1e6):
    d = d.dropna(subset=[x]).copy(); d["big"] = (d.tvl_obs >= thr) * 1.0; d["e"], d["z"] = d.r - d.m90, d[x] - d.m90; d["zb"] = d.z * d.big
    b, se, p, V, n, G, _ = reg(d, "e", ["z", "big", "zb"] + hd(d)); w = np.zeros(len(b)); w[1] = w[3] = 1
    return {"x": x, "n": n, "slope_small": b[1], "se_small": se[1], "slope_big": w @ b, "se_big": float(np.sqrt(w @ V @ w)), "diff": b[3], "se_diff": se[3], "p_diff": p[3]}


print("=== A. Unrestricted regression r = a + b_y y + b_m m, by pool size (USD 1 million unless stated)")
yb = pd.get_dummies(B.ym, prefix="ym", drop_first=True).astype(float); yb = yb.loc[:, yb.sum() > 1]; Bm = pd.concat([B, yb], axis=1)
rows = [unres(B, lab="Baseline (primary)"), unres(Bm, extra=list(yb.columns), lab="Forecast-month effects (primary)"), unres(B, 0.5e6, lab="Threshold USD 0.5m"), unres(B, 2e6, lab="Threshold USD 2m"), unres(B, 3e6, lab="Threshold USD 3m"),
        unres(B[B.asset_class == "stable"], lab="Lending and savings"), unres(B[B.asset_class == "staked"], lab="Staking"), unres(B[B.fam == "none"], lab="Without Gains and BOLD vaults"), unres(B, xs=("y", "m90", "s"), lab="Seven-day yield added"),
        unres(B[B.q < 5], lab="Q1 to Q4"), unres(B[B.q == 5], lab="Q5"), unres(B, cl=("name", "ym"), lab="Baseline, cluster token x forecast month")]
U = pd.DataFrame(rows); U.to_csv(OUT / "v4_unrestricted.csv", index=False)
print(U[["spec", "n", "n_big", "clusters", "y_small", "se_y_small", "y_big", "se_y_big", "y_diff", "se_y_diff", "p_y_diff", "lo_y_diff", "hi_y_diff", "m90_small", "se_m90_small", "m90_big", "se_m90_big", "m90_diff", "se_m90_diff", "sum_small", "p_sum1_small", "sum_big", "p_sum1_big", "r2"]].to_string(index=False))
loo = [(t, unres(B[B["name"] != t])) for t in B["name"].unique()]; lo_, hi_ = min(loo, key=lambda t: t[1]["y_diff"]), max(loo, key=lambda t: t[1]["y_diff"])
print(f"   leave one token out, difference in b_y: {lo_[1]['y_diff']:.2f} (without {lo_[0]}) to {hi_[1]['y_diff']:.2f} (without {hi_[0]}); b_y in big pools {min(t[1]['y_big'] for t in loo):.2f} to {max(t[1]['y_big'] for t in loo):.2f}")
try:
    d = B.copy(); d["big"] = (d.tvl_obs >= 1e6) * 1.0; d["y_b"], d["m_b"] = d.y * d.big, d.m90 * d.big; cols = ["y", "m90", "big", "y_b", "m_b"] + hd(d)
    for cl in ("underlying_asset", "expiry_date"): print(f"   wild cluster bootstrap p, difference in b_y, clusters by {cl}: {m19.vp.v2.wild_coef(d, 'r', cols, 4, cl):.3f}")
except Exception as e: print("   wild bootstrap failed:", e)
print("\nPlacebo for the mechanical channel: restricted slope of r - m on x - m by pool size")
Pl = pd.DataFrame([restricted(B, "y"), restricted(B, "mAll"), restricted(B, "s"), restricted(B, "s30"), restricted(B, "m60")]); Pl.to_csv(OUT / "v4_restricted_placebo.csv", index=False); print(Pl.to_string(index=False))
print("   sd of m - r (bp): big %.0f small %.0f | sd of y - m: big %.0f small %.0f | sd of m: big %.0f small %.0f" % (B[B.tvl_obs >= 1e6].eval("m90 - r").std() * bp, B[B.tvl_obs < 1e6].eval("m90 - r").std() * bp, B[B.tvl_obs >= 1e6].eval("y - m90").std() * bp, B[B.tvl_obs < 1e6].eval("y - m90").std() * bp, B[B.tvl_obs >= 1e6].m90.std() * bp, B[B.tvl_obs < 1e6].m90.std() * bp))

print("\n=== B. Decomposition of the gap")
def share(d, v, by):
    x = d[v] - d[v].mean(); fit = d.groupby(by)[v].transform("mean") - d[v].mean(); r2 = (fit ** 2).sum() / (x ** 2).sum(); k = d[by].nunique(); n = len(d); return r2, 1 - (1 - r2) * (n - 1) / (n - k), k
A["gy"] = (A.y - A.r) * bp; B["gy"], B["gm"], B["gs"] = (B.y - B.r) * bp, (B.m90 - B.r) * bp, (B.s - B.r) * bp
rows = []
for lab, d, v in (("y - r, 403 forecasts", A, "gy"), ("y - r, 331 forecasts", B, "gy"), ("m - r, 331 forecasts", B, "gm"), ("s - r, 331 forecasts", B, "gs"), ("y - r, pools >= 1m", B[B.tvl_obs >= 1e6], "gy"), ("y - r, pools < 1m", B[B.tvl_obs < 1e6], "gy"), ("y - r, Q1 to Q4", A[A.q < 5], "gy"), ("y - r, Q5", A[A.q == 5], "gy")):
    row = {"variable": lab, "n": len(d), "sd_bp": d[v].std(), "mean_bp": d[v].mean()}
    for by in ("mk", "name", "expiry_date", "ym", "h"):
        r2, ar2, k = share(d, v, by); row[f"R2_{by}"], row[f"adjR2_{by}"], row[f"k_{by}"] = r2, ar2, k
    rows.append(row)
D = pd.DataFrame(rows); D.to_csv(OUT / "v4_gap_decomposition.csv", index=False)
print(D[["variable", "n", "mean_bp", "sd_bp", "R2_mk", "adjR2_mk", "k_mk", "R2_name", "adjR2_name", "k_name", "R2_expiry_date", "adjR2_expiry_date", "R2_ym", "adjR2_ym", "R2_h"]].to_string(index=False))
mg = A.groupby("mk").agg(gap=("gy", "mean"), sd_within=("gy", "std"), n=("gy", "size"), token=("name", "first"), exp=("exp", "first"), first_obs=("obs", "min"), pool=("tvl_obs", "median"), cls=("asset_class", "first"), fam=("fam", "first")).reset_index()
print("   market-mean gap (bp): mean %.0f, sd %.0f, 10th %.0f, median %.0f, 90th %.0f | mean within-market sd %.0f | corr of market gap with log median pool size %.2f" % (mg.gap.mean(), mg.gap.std(), mg.gap.quantile(.1), mg.gap.median(), mg.gap.quantile(.9), mg.sd_within.mean(), np.corrcoef(mg.gap, np.log(mg.pool))[0, 1]))
prev = []
for r in mg.itertuples():
    e = mg[(mg.token == r.token) & (mg.exp < r.first_obs)]; prev.append(np.average(e.gap, weights=e.n) if len(e) else np.nan)
mg["prev_gap"] = prev; pm = mg.dropna(subset=["prev_gap"])
sl = stats.linregress(pm.prev_gap, pm.gap); print(f"   (ii) persistence: {len(pm)} markets with an earlier market on the same token ({pm.token.nunique()} tokens): market gap on earlier gap, slope {sl.slope:.2f} (s.e. {sl.stderr:.2f}, p={sl.pvalue:.3f}), R2 {sl.rvalue**2:.2f}, rank corr {stats.spearmanr(pm.prev_gap, pm.gap)[0]:.2f}")

print("\n(iii) infeasible bound: each forecast less its own market's mean error (bp)")
for v in ("y", "m90", "s"): B[f"e_{v}"] = (B[v] - B.r) * bp; B[f"d_{v}"] = B[f"e_{v}"] - B.groupby("mk")[f"e_{v}"].transform("mean")
rows = []
for lab, d in (("all", B), ("pool >= 1m", B[B.tvl_obs >= 1e6]), ("pool < 1m", B[B.tvl_obs < 1e6]), ("Q1 to Q4", B[B.q < 5]), ("Q5", B[B.q == 5])):
    x = d.assign(dl=d.d_m90.abs() - d.d_y.abs(), dr=d.e_m90.abs() - d.e_y.abs()); b, se, p, V, n, G, _ = reg(x, "dl", []); b0, se0, *_ = reg(x, "dr", [])[:2]; tc = stats.t.ppf(.975, max(G - 1, 1))
    rows.append({"subset": lab, "n": n, "markets": d.mk.nunique(), "MAE_m_raw": d.e_m90.abs().mean(), "MAE_y_raw": d.e_y.abs().mean(), "gain_raw": b0[0], "se_raw": se0[0], "MAE_m_within": d.d_m90.abs().mean(), "MAE_y_within": d.d_y.abs().mean(), "MAE_s_within": d.d_s.abs().mean(), "gain_within": b[0], "se_within": se[0], "p": p[0], "lo": b[0] - tc * se[0], "hi": b[0] + tc * se[0]})
W = pd.DataFrame(rows); W.to_csv(OUT / "v4_within_market.csv", index=False); print(W.to_string(index=False))

print("\n(iv) feasible adjustments, out of sample (bp)")
A2 = A.sort_values("obs"); out = []
for r in A2.itertuples():
    tr = A2[A2.exp < r.obs]
    if tr.mk.nunique() < 20: continue
    g = tr.y - tr.r; tk = g[tr["name"] == r.name]; big = (tr.tvl_obs >= 1e6) == (r.tvl_obs >= 1e6); gm = (tr.m90 - tr.r)[tr["name"] == r.name].dropna()
    out.append({"idx": r.Index, "y_pool": r.y - g.mean(), "y_token": r.y - tk.mean() if len(tk) >= 3 else np.nan, "n_token": len(tk), "y_size": r.y - g[big].mean() if big.sum() >= 10 else np.nan, "m_token": r.m90 - gm.mean() if len(gm) >= 3 else np.nan})
o = pd.DataFrame(out).set_index("idx"); c = A2.loc[o.index].join(o).dropna(subset=["m90"])
def cmpf(d, bench, f, lab):
    d = d.dropna(subset=[bench, f]); x = d.assign(dl=((d.r - d[bench]).abs() - (d.r - d[f]).abs()) * bp); b, se, p, V, n, G, _ = reg(x, "dl", []); tc = stats.t.ppf(.975, max(G - 1, 1))
    return {"comparison": lab, "n": n, "markets": d.mk.nunique(), "tokens": d["name"].nunique(), "MAE_bench": ((d.r - d[bench]).abs() * bp).mean(), "MAE_f": ((d.r - d[f]).abs() * bp).mean(), "bias_f": ((d[f] - d.r) * bp).mean(), "gain": b[0], "se": se[0], "p": p[0], "lo": b[0] - tc * se[0], "hi": b[0] + tc * se[0]}
ct = c.dropna(subset=["y_token"]); cs = c.dropna(subset=["y_size"])
F = pd.DataFrame([cmpf(c, "m90", "y_pool", "pooled gap vs m (Addendum 6)"), cmpf(ct, "m90", "y", "raw y vs m, rows with a token gap"), cmpf(ct, "m90", "y_pool", "pooled gap vs m, same rows"), cmpf(ct, "m90", "y_token", "token gap vs m"), cmpf(ct, "y_pool", "y_token", "token gap vs pooled gap"),
                  cmpf(ct, "m_token", "y_token", "token gap vs m less its token error"), cmpf(ct[ct.tvl_obs >= 1e6], "m90", "y_token", "token gap vs m, pools >= 1m"), cmpf(ct[ct.tvl_obs < 1e6], "m90", "y_token", "token gap vs m, pools < 1m"),
                  cmpf(cs, "m90", "y_size", "pool-size gap vs m"), cmpf(cs[cs.tvl_obs >= 1e6], "m90", "y_size", "pool-size gap vs m, pools >= 1m"), cmpf(cs[cs.tvl_obs < 1e6], "m90", "y_size", "pool-size gap vs m, pools < 1m")])
F.to_csv(OUT / "v4_feasible_gap.csv", index=False); print(F.to_string(index=False))
