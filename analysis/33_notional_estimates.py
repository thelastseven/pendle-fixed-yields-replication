"""Notional as a second protocol: the tests of Addendum 11 (letter/analysis_plan.md).

    python3 -I analysis/33_notional_estimates.py

Reads output/tables/notional_panel.csv (from 32_notional_collect.py) and output/tables/v3_panel.csv (Pendle).
Writes output/tables/notional_results.csv, notional_markets.csv and notional_counts.csv.
"""
from __future__ import annotations
import importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "output" / "tables"; bp = 1e4
def load(n, f):
    spec = importlib.util.spec_from_file_location(n, ROOT / "analysis" / f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
m19 = load("m19", "19_v3_mean_reversion.py"); v2 = load("v2", "15_v2_tables.py"); reg = m19.reg
CL = ["asset", "exp"]
import sys; SFX = "_screened" if "--screened" in sys.argv else ("_screened_with_arb" if "--screened-with-arb" in sys.argv else "")   # Addendum 13
pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40); pd.set_option("display.float_format", lambda v: f"{v:,.2f}")

N = pd.read_csv(OUT / f"notional_panel{SFX}.csv")
N["asset"], N["exp"], N["protocol"], N["size"] = N.currency, N.maturity, "Notional v" + N.version.astype(str), N.size_usd
counts = {"rows (market listed at the forecast date)": len(N), "positive liquidity and fixed rate": int(((N.liquidity > 0) & (N.y > 0)).sum())}
N = N[(N.liquidity > 0) & (N.y > 0)]
counts["of these: first version, asset token changed before maturity (dropped)"] = int(((N.version == 2) & ~N.asset_same.astype(bool)).sum())
counts["with realised yield r"] = int(N.r.notna().sum()); N = N[N.r.notna()]
counts["with trailing yield m (comparison sample)"] = int(N.m90.notna().sum()); counts["markets in comparison sample"] = int(N[N.m90.notna()].mk.nunique())
P = pd.read_csv(OUT / "v3_panel.csv").dropna(subset=["m90"]); P["asset"], P["exp"], P["protocol"], P["size"] = P.underlying_asset, P.expiry_date, "Pendle", P.tvl_obs

def prep(d):
    d = d.dropna(subset=["y", "r", "m90"]).copy()
    d["ey"], d["em"] = (d.y - d.r) * bp, (d.m90 - d.r) * bp; d["gain"] = d.em.abs() - d.ey.abs()           # negative: fixed yield less accurate
    g = d.groupby("mk"); d["gain_dm"] = (d.em - g.em.transform("mean")).abs() - (d.ey - g.ey.transform("mean")).abs()
    d["msize"] = g["size"].transform("median"); return d

def tests(d, lab, boot=False):
    d = prep(d); o = {"sample": lab, "forecasts": len(d), "markets": d.mk.nunique(), "assets": d.asset.nunique(), "dates": d.exp.nunique()}
    if len(d) < 20 or d.mk.nunique() < 8: return o, None
    o.update(mae_y=d.ey.abs().mean(), mae_m=d.em.abs().mean(), mean_err_y=d.ey.mean(), mean_err_m=d.em.mean())
    for k in ("gain", "gain_dm"):
        b, se, p, *_ = reg(d, k, [], CL); o[k], o[k + "_se"] = b[0], se[0]
        if boot:
            x = d.dropna(subset=[k]); o[k + "_wild_p_date"] = float(np.ravel(v2.est.wild_p(x[k].values, np.ones((len(x), 1)), x["exp"].values, np.ones((1, 1)), np.array([0.0]), np.array([0.0])))[-1])
    sh = lambda e: 1 - ((e - e.groupby(d.mk).transform("mean")) ** 2).sum() / ((e - e.mean()) ** 2).sum()
    o["between_y"], o["between_m"] = sh(d.ey), sh(d.em)
    M = d.groupby("mk").agg(gap=("ey", "mean"), miss=("em", "mean"), size=("size", "median"), asset=("asset", "first"), exp=("exp", "first"), protocol=("protocol", "first"), n=("ey", "size")).reset_index(); M["spread"] = M.gap - M.miss
    o.update(mkt_gap=M.gap.mean(), mkt_gap_sd=M.gap.std(), mkt_spread=M.spread.mean(), mkt_miss=M.miss.mean())
    for yv in ("gap", "miss"):
        b, se, *_ = reg(M, yv, ["spread"], CL); o[f"{yv}_on_spread"], o[f"{yv}_on_spread_se"] = b[1], se[1]
    S = M.dropna(subset=["size"]); S = S[S["size"] > 0].copy(); S["lsize"] = np.log(S["size"]); S["big"] = (S["size"] >= 1e6).astype(float)
    o.update(n_small=int((S.big == 0).sum()), n_big=int(S.big.sum()), spread_small=S[S.big == 0].spread.mean(), spread_big=S[S.big == 1].spread.mean())
    if S.big.nunique() == 2:
        b, se, *_ = reg(S, "spread", ["big"], CL); o["spread_big_minus_small"], o["spread_big_minus_small_se"] = b[1], se[1]
        b, se, *_ = reg(S, "spread", ["lsize"], CL); o["spread_on_lsize"], o["spread_on_lsize_se"] = b[1], se[1]
        for k, sub in (("small", d[d.msize < 1e6]), ("big", d[d.msize >= 1e6])):
            if len(sub) >= 20 and sub.mk.nunique() >= 5: b, se, *_ = reg(sub, "gain", [], CL); o[f"gain_{k}"], o[f"gain_{k}_se"] = b[0], se[0]
    return o, M

res, mk = [], None
sets = [("Notional, all", N, True), ("Notional, first version (Compound)", N[N.version == 2], True), ("Notional, third version (prime cash)", N[N.version == 3], True),
        ("Notional, trade in previous 30 days", N[N.days_since_trade <= 30], False),
        ("Notional, market median size >= USD 0.14m", N[N.groupby("mk")["size"].transform("median") >= 0.14e6], False),
        ("Notional, market median size >= USD 1m", N[N.groupby("mk")["size"].transform("median") >= 1e6], False),
        ("Notional, stablecoins", N[N.currency.isin(["DAI", "USDC", "USDT", "FRAX", "GHO", "sDAI"])], False),
        ("Notional, other currencies", N[~N.currency.isin(["DAI", "USDC", "USDT", "FRAX", "GHO", "sDAI"])], False),
        ("Notional, oracle rate in place of last traded rate", N.assign(y=N.y_oracle), False),
        ("Pendle (letter)", P, False)]
for lab, d, boot in sets:
    o, M = tests(d, lab, boot); res.append(o)
    if lab == "Notional, all": mk = M
both = pd.concat([N[["mk", "asset", "exp", "protocol", "y", "r", "m90", "size", "h"]].assign(pend=0.0), P[["mk", "asset", "exp", "protocol", "y", "r", "m90", "size", "h"]].assign(pend=1.0)])
o, _ = tests(both, "Pendle and Notional pooled", True); B = prep(both)
for k in ("gain", "gain_dm"):
    b, se, *_ = reg(B, k, ["pend"], CL); o[f"{k}_pendle_minus_notional"], o[f"{k}_pendle_minus_notional_se"] = b[1], se[1]
res.append(o)
R = pd.DataFrame(res); R.to_csv(OUT / f"notional_results{SFX}.csv", index=False); mk.to_csv(OUT / f"notional_markets{SFX}.csv", index=False); pd.Series(counts).to_csv(OUT / f"notional_counts{SFX}.csv", header=["n"])
print(pd.Series(counts).to_string()); print()
print(prep(N).groupby(["protocol", "currency"]).agg(forecasts=("y", "size"), markets=("mk", "nunique"), y=("y", "mean"), r=("r", "mean"), m=("m90", "mean"), size_med=("size", "median")).to_string()); print()
print(R.set_index("sample").T.to_string())
