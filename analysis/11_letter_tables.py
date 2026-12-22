"""Remaining robustness rows for the letter, on-chain index (addendum 3), main sample.

    python3 -I analysis/11_letter_tables.py

Reads data/processed/panel_chain_h<h>.csv. Writes output/tables/letter_robustness.csv,
letter_h3.csv and letter_levels.csv.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
s = importlib.util.spec_from_file_location("est", ROOT / "analysis" / "04_estimate.py")
est = importlib.util.module_from_spec(s); s.loader.exec_module(est)
P = {h: pd.read_csv(ROOT / "data" / "processed" / f"panel_chain_h{h}.csv", parse_dates=["expiry"]) for h in (30, 60, 90, 120)}
d = P[60]
w = d.copy()
for c in ("dy", "dr"):
    w[c] = w[c].clip(w[c].quantile(.01), w[c].quantile(.99))
V = {"baseline": d, "Ethereum only": d[d.chain_id == 1], "other chains": d[d.chain_id != 1],
     "pool size at observation >= USD 1m": d[d.tvl_obs >= 1e6], "winsorised 1/99": w,
     "staking tokens": d[d.asset_class == "staked"], "lending and savings tokens": d[d.asset_class == "stable"],
     "pooled 30/60/90/120 days": pd.concat(P.values())}
for yr in sorted(d.expiry.dt.year.unique()):
    V[f"drop expiry year {yr}"] = d[d.expiry.dt.year != yr]
rows = [{"variant": k, **{a: b for a, b in est.h1(v, k).items() if a != "sample"},
         **{"gap_" + a: b for a, b in est.h2(v, k).items() if a in ("mean_gap_bp", "se_bp", "p")}} for k, v in V.items()]
loo = [(est.h1(d[d.name != a], "")["beta"], d[d.name != a].gap.mean()) for a in d.name.unique()]
rows.append({"variant": f"leave one token out: slope {min(x[0] for x in loo):.2f} to {max(x[0] for x in loo):.2f}, "
                        f"mean gap {min(x[1] for x in loo):.0f} to {max(x[1] for x in loo):.0f} bp"})
rb = pd.DataFrame(rows); rb.to_csv(ROOT / "output" / "tables" / "letter_robustness.csv", index=False)
pd.set_option("display.width", 220)
print(rb[["variant", "n", "beta", "se_beta", "p_joint", "gap_mean_gap_bp", "gap_se_bp"]].round(3).to_string(index=False))
q = d.copy()
q["log_tvl"], q["staked"], q["vol_pct"], q["life_100d"] = np.log(q.tvl_obs.clip(lower=1)), (q.asset_class == "staked") * 1.0, q.vol * 100, q.life_days / 100
h3 = est.h3(q, "Main", ["vol_pct", "life_100d", "log_tvl", "staked"]); h3.to_csv(ROOT / "output" / "tables" / "letter_h3.csv", index=False)
print(h3.round(3).to_string(index=False))
lv = pd.DataFrame([est.h1(P[h], h, yvar="r", xvar="y") for h in P]); lv.to_csv(ROOT / "output" / "tables" / "letter_levels.csv", index=False)
print(lv[["sample", "n", "alpha_bp", "se_alpha_bp", "beta", "se_beta", "p_joint", "r2"]].round(3).to_string(index=False))
print(d.groupby("chain_id").size().to_dict(), d.expiry.dt.year.value_counts().sort_index().to_dict())
