"""Checks on the market-level offset. Rules: letter/analysis_plan.md, Addendum 8.

    python3 -I analysis/25_v5_offset.py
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
m19 = load("m19", "19_v3_mean_reversion.py"); reg, hd = m19.reg, m19.hd; bp = 1e4
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40); pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
A = pd.read_csv(OUT / "v3_panel.csv"); A["obs"], A["exp"] = pd.to_datetime(A.obs), pd.to_datetime(A.exp); B = A.dropna(subset=["m90"]).copy()
B["big"], B["q5"] = (B.tvl_obs >= 1e6) * 1.0, (B.q == 5) * 1.0


def within(d, xs, inter=None, lab=""):
    """Market fixed effects by demeaning within market; horizon dummies demeaned too."""
    d = d.copy(); cols = list(xs)
    if inter:
        for x in xs: d[f"{x}_i"] = d[x] * d[inter]; cols.append(f"{x}_i")
        cols.append(inter)
    cols += hd(d); w = d[["r"] + cols] - d.groupby("mk")[["r"] + cols].transform("mean"); w[["underlying_asset", "expiry_date", "mk"]] = d[["underlying_asset", "expiry_date", "mk"]]
    keep = [c for c in cols if w[c].std() > 1e-12]
    b, se, p, V, n, G, r2 = reg(w, "r", keep); out = {"spec": lab, "n": n, "markets": d.mk.nunique(), "r2_within": r2}
    for c in keep:
        if not c.startswith("h") or c in xs: out[f"b_{c}"], out[f"se_{c}"], out[f"p_{c}"] = b[1 + keep.index(c)], se[1 + keep.index(c)], p[1 + keep.index(c)]
    if inter:
        for x in xs:
            wv = np.zeros(len(b)); wv[1 + keep.index(x)] = wv[1 + keep.index(f"{x}_i")] = 1; out[f"b_{x}_hi"], out[f"se_{x}_hi"] = wv @ b, float(np.sqrt(wv @ V @ wv))
    return out

print("=== 1. Within-market regressions (market and horizon fixed effects)")
b, se, p, V, n, G, r2 = reg(B, "r", ["y", "m90"] + hd(B)); print(f"   without market effects: y {b[1]:.2f} ({se[1]:.2f}), m {b[2]:.2f} ({se[2]:.2f}), R2 {r2:.2f}")
W = pd.DataFrame([within(B, ["y", "m90"], lab="y and m"), within(B, ["y"], lab="y alone"), within(B, ["m90"], lab="m alone"), within(B, ["y", "m90", "s"], lab="y, m and s"), within(B, ["y", "m90"], "big", "by pool size (i = pool >= 1m)"), within(B, ["y", "m90"], "q5", "by volatility (i = Q5)"),
                  within(B[B.fam == "none"], ["y", "m90"], lab="without Gains and BOLD vaults"), within(B[B.asset_class == "stable"], ["y", "m90"], lab="lending and savings"), within(B[B.asset_class == "staked"], ["y", "m90"], lab="staking"), within(A, ["y", "s"], lab="y and s, 403 forecasts")])
W.to_csv(OUT / "v5_within_regression.csv", index=False); print(W.to_string(index=False))
print("   within-market sd (bp): r %.0f, y %.0f, m %.0f, s %.0f | forecasts per market: median %.0f, min %.0f" % tuple([(B[v] - B.groupby("mk")[v].transform("mean")).std() * bp for v in ("r", "y", "m90", "s")] + [B.groupby("mk").size().median(), B.groupby("mk").size().min()]))

print("\n=== 2. Robustness of the bound (bp); gain > 0 means the fixed yield is more accurate than the benchmark")
def bound(d, bench="m90", loo=False, sq=False, lab=""):
    d = d.dropna(subset=[bench]).copy(); n_ = d.groupby("mk").r.transform("size"); d = d[n_ >= 2].copy(); n_ = d.groupby("mk").r.transform("size")
    for v in ("y", bench):
        e = (d[v] - d.r) * bp; mu = e.groupby(d.mk).transform("mean"); d[f"d_{v}"] = e - ((mu * n_ - e) / (n_ - 1) if loo else mu)
    L = np.square if sq else np.abs; rows = []
    for sub, g in (("all", d), ("Q1 to Q4", d[d.q < 5]), ("Q5", d[d.q == 5]), ("pool >= 1m", d[d.tvl_obs >= 1e6]), ("pool < 1m", d[d.tvl_obs < 1e6])):
        x = g.assign(dl=L(g[f"d_{bench}"]) - L(g.d_y)); b, se, p, V, n, G, _ = reg(x, "dl", []); tc = stats.t.ppf(.975, max(G - 1, 1)); sc = (lambda v: np.sqrt(v.mean())) if sq else (lambda v: v.mean())
        rows.append({"variant": lab, "subset": sub, "n": n, "markets": g.mk.nunique(), "err_bench": sc(L(g[f"d_{bench}"])), "err_y": sc(L(g.d_y)), "gain": b[0], "se": se[0], "p": p[0], "lo": b[0] - tc * se[0], "hi": b[0] + tc * se[0]})
    return rows
n5 = B.groupby("mk").r.transform("size") >= 5
R = pd.DataFrame(bound(B, lab="market mean removed (Addendum 7)") + bound(B, loo=True, lab="(a) leave-one-out market mean") + bound(B[n5], lab="(b) markets with five or more forecasts") + bound(B, sq=True, lab="(c) squared loss (RMSE shown)") + bound(B[B.fam == "none"], lab="(d) without Gains and BOLD vaults") + bound(A, bench="m60", lab="(e) 60-day trailing yield") + bound(A, bench="s", lab="seven-day yield as benchmark, 403"))
R.to_csv(OUT / "v5_bound_robustness.csv", index=False); print(R.to_string(index=False))

print("\n=== 3. What the offset consists of (market means, bp)")
M = B.assign(gap=(B.y - B.r) * bp, spread=(B.y - B.m90) * bp, miss=(B.m90 - B.r) * bp).groupby("mk").agg(gap=("gap", "mean"), spread=("spread", "mean"), miss=("miss", "mean"), n=("gap", "size"), pool=("tvl_obs", "median"), notrade=("vol0", lambda x: (x <= 0).mean()), cls=("asset_class", "first"), fam=("fam", "first"), underlying_asset=("underlying_asset", "first"), expiry_date=("expiry_date", "first"), token=("name", "first")).reset_index()
print(f"   {len(M)} markets: mean gap {M.gap.mean():.0f} (sd {M.gap.std():.0f}); mean spread y - m {M.spread.mean():.0f} (sd {M.spread.std():.0f}); mean m - r {M.miss.mean():.0f} (sd {M.miss.std():.0f}); corr(spread, m - r) {M.spread.corr(M.miss):.2f}")
v = M.gap.var(); print(f"   variance of the market gap: spread {M.spread.var()/v:.2f}, m - r {M.miss.var()/v:.2f}, 2cov {2*M[['spread','miss']].cov().iloc[0,1]/v:.2f} | covariance shares: spread {M.gap.cov(M.spread)/v:.2f}, m - r {M.gap.cov(M.miss)/v:.2f}")
for yv, xv in (("gap", "spread"), ("miss", "spread")):
    b, se, p, V, n, G, r2 = reg(M, yv, [xv]); print(f"   market {yv} on market {xv}: slope {b[1]:.2f} ({se[1]:.2f}, p={p[1]:.3f}), intercept {b[0]:.0f} ({se[0]:.0f}), R2 {r2:.2f}, n {n}")
print("   share of markets with gap > 0: %.2f; spread > 0: %.2f; m - r > 0: %.2f | mean |gap| %.0f, |spread| %.0f, |m - r| %.0f" % ((M.gap > 0).mean(), (M.spread > 0).mean(), (M.miss > 0).mean(), M.gap.abs().mean(), M.spread.abs().mean(), M.miss.abs().mean()))
x = B.assign(sp=(B.y - B.m90) * bp); r2 = 1 - ((x.sp - x.groupby("mk").sp.transform("mean")) ** 2).sum() / ((x.sp - x.sp.mean()) ** 2).sum(); print(f"   share of the variance of the spread y - m between markets: {r2:.2f}")

print("\n=== 4. Offset and market characteristics (across markets)")
M["lpool"], M["absgap"], M["stable"], M["vault"], M["abssp"] = np.log(M.pool), M.gap.abs(), (M.cls == "stable") * 1.0, (M.fam != "none") * 1.0, M.spread.abs()
rows = []
for yv in ("gap", "absgap", "spread", "miss"):
    for xs in (["lpool"], ["notrade"], ["lpool", "notrade", "stable", "vault"]):
        b, se, p, V, n, G, r2 = reg(M, yv, xs); rows.append({"dep": yv, **{f"{x}": f"{b[1+i]:.0f} ({se[1+i]:.0f}){'*' if p[1+i] < .1 else ''}{'*' if p[1+i] < .05 else ''}{'*' if p[1+i] < .01 else ''}" for i, x in enumerate(xs)}, "r2": r2, "n": n})
C = pd.DataFrame(rows).fillna(""); C.to_csv(OUT / "v5_offset_characteristics.csv", index=False); print(C.to_string(index=False))
for lab, g in (("pool >= 1m", M[M.pool >= 1e6]), ("pool < 1m", M[M.pool < 1e6])): print(f"   {lab}: {len(g)} markets; mean gap {g.gap.mean():.0f}, sd {g.gap.std():.0f}, mean |gap| {g.absgap.mean():.0f}; mean spread {g.spread.mean():.0f}, sd {g.spread.std():.0f}; mean m - r {g.miss.mean():.0f}, sd {g.miss.std():.0f}")
M.to_csv(OUT / "v5_market_level.csv", index=False)
