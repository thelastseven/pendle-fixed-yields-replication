"""Exploratory checks prompted by the payoff-composition brief (2026-12-21). Not pre-specified.

    python3 -I projects/onchain-lab/analysis/07_brief_checks.py
"""
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("est", ROOT / "analysis" / "04_estimate.py")
est = importlib.util.module_from_spec(spec); spec.loader.exec_module(est)
p = pd.read_csv(ROOT / "data/processed/panel_h60.csv", parse_dates=["expiry"])
cls = pd.read_csv(ROOT / "data/asset_classification.csv")
p = p[~p.flag_price]
main, pts = p[p["sample"] == "main"], p[p["sample"] == "points"]

# 1 counts
miss = cls.merge(pd.read_csv(ROOT / "data/processed/panel_h60.csv")[["chain_id", "market"]], how="left", indicator=True)
print("1. classified but not in 60-day panel:", miss[miss._merge == "left_only"][["name", "sample", "life_days"]].to_dict("records"))
print("   main: underlying addresses", main.underlying_asset.nunique(), "| token names", main["name"].nunique(),
      "| expiry dates", main.expiry_date.nunique(), "| chains", main.chain_id.value_counts().to_dict())

def reg(d, y, cols, cl):
    d = d.dropna(subset=[y] + cols)
    X = np.column_stack([np.ones(len(d))] + [d[c].values for c in cols])
    b, V, _, G = est.ols(d[y].values, X, [d[c].values for c in cl])
    return b, V, G, len(d)

def show(tag, b, V, G, n, names):
    se = np.sqrt(np.diag(V))
    print(f"   {tag} (n={n}, G={G}): " + "; ".join(f"{k} {x:.3f} ({s:.3f})" for k, x, s in zip(names, b, se)))

# 2 cluster by token name instead of address
b, V, G, n = reg(main, "dr", ["dy"], ["name", "expiry_date"]); show("2. H1 main, clustered by token name", b, V, G, n, ["a", "beta"])

# 3 unrestricted model R = a + bF + c r
for tag, d in (("main", main), ("points", pts)):
    b, V, G, n = reg(d, "r", ["y", "s"], ["underlying_asset", "expiry_date"])
    show(f"3. unrestricted {tag}", b, V, G, n, ["a", "b(F)", "c(spot)"])
    se = np.sqrt(np.diag(V)); df = max(G - 1, 1)
    R = np.array([0, 1, 1.0]); est_sum = R @ b; se_sum = np.sqrt(R @ V @ R)
    print(f"      p(b=0) {2*stats.t.sf(abs(b[1]/se[1]),df):.3f}; b+c = {est_sum:.3f} ({se_sum:.3f}), p(b+c=1) {2*stats.t.sf(abs((est_sum-1)/se_sum),df):.3f}")

# 4 measurement error in the current yield: instrument (y - s) with (y - s_lag), s_lag from days t-21..t-8
md = pd.read_csv(ROOT / "data/interim/pendle_market_day.csv", parse_dates=["timestamp"])
md["I"] = md.syPrice / (md.ptPrice + md.ytPrice)
key = md.set_index(["chain_id", "market", "timestamp"]).I
def lag(row):
    t = pd.Timestamp(row.obs_date, tz="UTC")
    try:
        return np.log(key[(row.chain_id, row.market, t - pd.Timedelta(days=8))] / key[(row.chain_id, row.market, t - pd.Timedelta(days=21))]) * 365 / 13
    except KeyError:
        return np.nan
for tag, d in (("main", main), ("points", pts)):
    d = d.copy(); d["s_lag"] = d.apply(lag, axis=1); d["z"] = d.y - d.s_lag
    d = d.dropna(subset=["z", "dr", "dy"])
    Z = np.column_stack([np.ones(len(d)), d.z]); X = np.column_stack([np.ones(len(d)), d.dy])
    fs = np.linalg.lstsq(Z, d.dy.values, rcond=None)[0]; Xh = np.column_stack([np.ones(len(d)), Z @ fs])
    biv = np.linalg.lstsq(Xh, d.dr.values, rcond=None)[0]
    u = d.dr.values - X @ biv                                   # 2SLS residuals
    XtXi = np.linalg.inv(Xh.T @ Xh); M, G = est._meat(Xh, u, d.expiry_date.values)
    se = np.sqrt(np.diag(XtXi @ M @ XtXi))
    print(f"4. IV {tag} (n={len(d)}): beta {biv[1]:.3f} ({se[1]:.3f}, clustered by expiry date); first-stage coef {fs[1]:.3f}, corr(dy,z) {np.corrcoef(d.dy,d.z)[0,1]:.3f}; sd(s - s_lag) {(d.s-d.s_lag).std()*1e4:.0f} bp")

# 5 level and slope difference, main vs points
q = pd.concat([main, pts]).copy(); q["D"] = (q["sample"] == "points").astype(float); q["DxS"] = q.D * q.dy
b, V, G, n = reg(q, "dr", ["dy", "D", "DxS"], ["underlying_asset", "expiry_date"])
show("5. interaction, 60d", b, V, G, n, ["a", "beta", "gamma(D)", "delta(DxS)"])
se = np.sqrt(np.diag(V)); print(f"      p(delta=0) {2*stats.t.sf(abs(b[3]/se[3]),G-1):.3f}; p(gamma=0) {2*stats.t.sf(abs(b[2]/se[2]),G-1):.3f}")
b, V, G, n = reg(q, "gap", ["D"], ["underlying_asset", "expiry_date"]); show("   gap difference (bp)", b, V, G, n, ["main", "points - main"])
for h in (30, 90, 120):
    ph = pd.read_csv(ROOT / f"data/processed/panel_h{h}.csv"); ph = ph[~ph.flag_price & ph["sample"].isin(["main", "points"])].copy()
    ph["D"] = (ph["sample"] == "points").astype(float); ph["DxS"] = ph.D * ph.dy
    b, V, G, n = reg(ph, "dr", ["dy", "D", "DxS"], ["underlying_asset", "expiry_date"]); show(f"   interaction, {h}d", b, V, G, n, ["a", "beta", "gamma", "delta"])
# influence: points slope without the 5 largest |dy|
for k in (0, 3, 10):
    d = pts.loc[pts.dy.abs().sort_values().index[: len(pts) - k]]
    b, V, G, n = reg(d, "dr", ["dy"], ["underlying_asset", "expiry_date"]); show(f"   points slope dropping {k} largest |spread|", b, V, G, n, ["a", "beta"])

# 6 look-ahead in screens: use pool size at the forecast date instead of the full-life median
print("6. main markets with pool TVL at forecast date < USD 100k:", int((main.tvl_obs < 1e5).sum()), "of", len(main),
      "| points:", int((pts.tvl_obs < 1e5).sum()), "of", len(pts))

# 7 within-asset variation in points status (Pendle records + tag)
c = cls.assign(pp=cls.points | cls.points_field.notna())
v = c.groupby("name").pp.agg(["min", "max", "size"]); v = v[(v["min"] != v["max"])]
print("7. token names with both points and no-points markets:", len(v), v.index.tolist())
