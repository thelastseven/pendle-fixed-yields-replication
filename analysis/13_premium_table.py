"""Premium (fixed minus realised floating yield) across horizons and sample variants, on-chain index.

    python3 -I analysis/13_premium_table.py      -> output/tables/letter_premium.csv
"""
import importlib.util
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
s = importlib.util.spec_from_file_location("ec", ROOT / "analysis" / "09_estimate_chain.py")
ec = importlib.util.module_from_spec(s); s.loader.exec_module(ec)
pr = pd.read_csv(ROOT / "data" / "promotion_check.csv")
pr = pr[pr.decision == "promote"][["chain_id", "market"]].assign(promoted=True)
md = ec.market_days()
P = {}
for h in (30, 60, 90, 120):
    p = ec.build(md, h, "I_chain").merge(pr, on=["chain_id", "market"], how="left")
    p["promoted"] = p.promoted.fillna(False).astype(bool)
    P[h] = p[~p.flag_price & ((p["sample"] == "main") | p.promoted)].assign(h=h)


def row(label, d, h):
    g = ec.est.h2(d, label)
    sign = stats.binomtest(int((d.gap > 0).sum()), len(d)).pvalue
    return {"variant": label, "horizon": h, "n": g["n"], "premium_bp": g["mean_gap_bp"], "se": g["se_bp"], "p": g["p"],
            "median_bp": g["median_gap_bp"], "share_positive": g["share_positive"], "p_sign": sign,
            "share_of_fixed": d.gap.mean() / (d.y.mean() * 1e4)}


R = []
for h, p in P.items():
    m = p[p["sample"] == "main"]
    R.append(row("Test sample", m, h))
    R.append(row("Test sample plus promoted", p, h))
m = P[60][P[60]["sample"] == "main"]
med = m.tvl_obs.median()
V = {"Ethereum": m[m.chain_id == 1], "Other chains": m[m.chain_id != 1], "Staking tokens": m[m.asset_class == "staked"],
     "Lending and savings tokens": m[m.asset_class == "stable"], "Pool below median size": m[m.tvl_obs < med],
     "Pool at or above median size": m[m.tvl_obs >= med], "Pool of at least USD 1m": m[m.tvl_obs >= 1e6],
     "Pool below USD 1m": m[m.tvl_obs < 1e6]}
for yr in sorted(pd.to_datetime(m.expiry).dt.year.unique()):
    V[f"Expiring {yr}"] = m[pd.to_datetime(m.expiry).dt.year == yr]
R += [row(k, v, 60) for k, v in V.items() if len(v) >= 8]
pool = pd.concat([P[h][P[h]["sample"] == "main"] for h in P])
R.append(row("Pooled horizons", pool, 0))
loo = [m[m.name != a].gap.mean() for a in m.name.unique()]
out = pd.DataFrame(R); out.to_csv(ROOT / "output" / "tables" / "letter_premium.csv", index=False)
pd.set_option("display.width", 220)
print(out.round(3).to_string(index=False))
print("leave one token out, 60d:", round(min(loo)), round(max(loo)), "| median pool size", round(med))
# price-based index for comparison
for h in (30, 60, 90, 120):
    a = ec.build(md, h, "I_api"); a = a[~a.flag_price & (a["sample"] == "main")]
    g = ec.est.h2(a, ""); print("price-based", h, len(a), round(g["mean_gap_bp"], 1), round(g["se_bp"], 1), round(g["p"], 3))
