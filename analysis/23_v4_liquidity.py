"""Post hoc liquidity check for version 4 (in no addendum of the analysis plan; exploratory).

    python3 -I analysis/23_v4_liquidity.py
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
m19, m21 = load("m19", "19_v3_mean_reversion.py"), load("m21", "21_v3_gap_adjusted.py")
reg, hd = m19.reg, m19.hd; bp = 1e4

A = pd.read_csv(OUT / "v3_panel.csv"); A["obs"], A["exp"] = pd.to_datetime(A.obs), pd.to_datetime(A.exp); B = A.dropna(subset=["m90"]).copy()
B["big"] = (B.tvl_obs >= 1e6) * 1.0; B["e"], B["z"] = B.r - B.m90, B.y - B.m90; B["zb"] = B.z * B.big; B["q5"] = (B.q == 5) * 1.0
B["g"] = ((B.r - B.m90).abs() - (B.r - B.y).abs()) * bp
H = hd(B); rows = []
print("pool >= 1m: forecasts", int(B.big.sum()), "markets", B[B.big == 1].mk.nunique(), "| markets with forecasts in both groups", len(set(B[B.big == 1].mk) & set(B[B.big == 0].mk)), "| share Q5: big %.2f small %.2f | class big %s small %s" % (B[B.big == 1].q5.mean(), B[B.big == 0].q5.mean(), B[B.big == 1].asset_class.value_counts().to_dict(), B[B.big == 0].asset_class.value_counts().to_dict()))
print("median pool size (USD m): big %.2f small %.2f | zero volume on date: big %.2f small %.2f | sd of z (bp): big %.0f small %.0f | mean z: big %.0f small %.0f | mean gap y-r: big %.0f small %.0f" % (B[B.big == 1].tvl_obs.median() / 1e6, B[B.big == 0].tvl_obs.median() / 1e6, (B[B.big == 1].vol0 <= 0).mean(), (B[B.big == 0].vol0 <= 0).mean(), B[B.big == 1].z.std() * bp, B[B.big == 0].z.std() * bp, B[B.big == 1].z.mean() * bp, B[B.big == 0].z.mean() * bp, B[B.big == 1].gap.mean(), B[B.big == 0].gap.mean()))
def show(lab, d, extra=()):
    b, se, p, V, n, G, r2 = reg(d, "e", ["z", "big", "zb"] + list(extra) + hd(d)); w = np.zeros(len(b)); w[1] = w[3] = 1
    print(f"   {lab:44s} n {n}: slope small {b[1]:.2f} ({se[1]:.2f}); big {w@b:.2f} ({np.sqrt(w@V@w):.2f}); difference {b[3]:.2f} ({se[3]:.2f}, p={p[3]:.3f})")
    b2, se2, p2, *_ = reg(d, "g", ["big"] + list(extra) + hd(d)); print(f"   {'':44s} gain of y over m, big minus small: {b2[1]:.0f} ({se2[1]:.0f}, p={p2[1]:.3f})")
    return {"spec": lab, "n": n, "slope_small": b[1], "se_small": se[1], "slope_big": w @ b, "se_big": np.sqrt(w @ V @ w), "diff": b[3], "se_diff": se[3], "p_diff": p[3], "gain_diff": b2[1], "se_gain": se2[1], "p_gain": p2[1]}
print("\n(r - m) on (y - m), slope by pool size (USD 1 million)")
rows.append(show("all", B)); rows.append(show("with quintile effects", B, [c for c in []] ))
for k in range(2, 6): B[f"qd{k}"] = (B.q == k) * 1.0
rows[-1] = show("with volatility-quintile effects", B, [f"qd{k}" for k in range(2, 6)])
rows.append(show("lending and savings", B[B.asset_class == "stable"])); rows.append(show("staking", B[B.asset_class == "staked"]))
rows.append(show("without Gains and BOLD vaults", B[B.fam == "none"])); rows.append(show("Q1-Q4", B[B.q < 5])); rows.append(show("Q5", B[B.q == 5]))
rows.append(show("Ethereum", B[B.chain_id == 1])); rows.append(show("cluster by token and forecast month", B))
for thr in (0.5e6, 2e6, 3e6):
    D = B.assign(big=(B.tvl_obs >= thr) * 1.0); D["zb"] = D.z * D.big; r_ = show(f"threshold USD {thr/1e6:.1f}m (n big {int(D.big.sum())})", D); rows.append(r_)
D = B.assign(big=(B.vol0 > 0) * 1.0); D["zb"] = D.z * D.big; rows.append(show("split: traded on the forecast date", D))
D = B.assign(big=(B.vol7 >= B.vol7.median()) * 1.0); D["zb"] = D.z * D.big; rows.append(show("split: 7-day volume above median", D))
D = B.assign(lp=np.log(B.tvl_obs) - np.log(B.tvl_obs).mean()); D["zl"] = D.z * D.lp; b, se, p, *_ = reg(D, "e", ["z", "lp", "zl"] + H); print(f"   continuous: slope at mean log pool {b[1]:.2f} ({se[1]:.2f}); x log pool size {b[3]:.3f} ({se[3]:.3f}, p={p[3]:.3f})")
pd.DataFrame(rows).to_csv(OUT / "v4_liquidity.csv", index=False)
print("\nAccuracy by pool size (bp)")
acc = []
for lab, d in (("pool >= 1m", B[B.big == 1]), ("pool < 1m", B[B.big == 0]), ("pool >= 1m, Q5", B[(B.big == 1) & (B.q == 5)]), ("pool < 1m, Q5", B[(B.big == 0) & (B.q == 5)]), ("pool >= 1m, Q1-Q4", B[(B.big == 1) & (B.q < 5)]), ("pool < 1m, Q1-Q4", B[(B.big == 0) & (B.q < 5)])):
    b, se, p, V, n, G, _ = reg(d, "g", []); tc = stats.t.ppf(.975, max(G - 1, 1)); b1, se1, *_ = reg(d, "e", ["z"])[:2]
    print(f"   {lab:20s} n {n:3d} markets {d.mk.nunique():2d} clusters {G:2d}: MAE s {((d.r-d.s).abs()*bp).mean():4.0f} m {((d.r-d.m90).abs()*bp).mean():4.0f} y {((d.r-d.y).abs()*bp).mean():4.0f}; gain of y over m {b[0]:6.1f} ({se[0]:.1f}) [{b[0]-tc*se[0]:.0f}, {b[0]+tc*se[0]:.0f}]; gap {d.gap.mean():4.0f}; slope {b1[1]:.2f} ({se1[1]:.2f})")
    acc.append({"group": lab, "n": n, "markets": d.mk.nunique(), "MAE_s": ((d.r-d.s).abs()*bp).mean(), "MAE_m": ((d.r-d.m90).abs()*bp).mean(), "MAE_y": ((d.r-d.y).abs()*bp).mean(), "gain": b[0], "se": se[0], "lo": b[0]-tc*se[0], "hi": b[0]+tc*se[0], "gap": d.gap.mean(), "slope": b1[1], "se_slope": se1[1]})
pd.DataFrame(acc).to_csv(OUT / "v4_liquidity_accuracy.csv", index=False)
c = m21.build(A).dropna(subset=["m90"]); c["g"] = ((c.r - c.m90).abs() - (c.r - c.y_mean).abs()) * bp
print("\nOut of sample, gap-adjusted fixed yield against m, by pool size at the forecast date")
for lab, d in (("pool >= 1m", c[c.tvl_obs >= 1e6]), ("pool < 1m", c[c.tvl_obs < 1e6])):
    b, se, p, V, n, G, _ = reg(d, "g", []); tc = stats.t.ppf(.975, max(G - 1, 1)); print(f"   {lab}: n {n}, markets {d.mk.nunique()}: MAE m {((d.r-d.m90).abs()*bp).mean():.0f}, y_adj {((d.r-d.y_mean).abs()*bp).mean():.0f}, gain {b[0]:.1f} ({se[0]:.1f}) [{b[0]-tc*se[0]:.0f}, {b[0]+tc*se[0]:.0f}]")
b, se, p, *_ = reg(c.assign(big=(c.tvl_obs >= 1e6) * 1.0), "g", ["big"] + hd(c)); print(f"   difference big minus small: {b[1]:.1f} ({se[1]:.1f}, p={p[1]:.3f})")
loo = []
for tk in B["name"].unique():
    d = B[B["name"] != tk]; b, se, p, *_ = reg(d, "e", ["z", "big", "zb"] + hd(d)); loo.append((tk, b[1] + b[3], b[3]))
print("\nleave one token out: slope in big pools from %.2f (%s) to %.2f (%s); difference from %.2f to %.2f" % (min(loo, key=lambda t: t[1])[1], min(loo, key=lambda t: t[1])[0], max(loo, key=lambda t: t[1])[1], max(loo, key=lambda t: t[1])[0], min(t[2] for t in loo), max(t[2] for t in loo)))
