"""Addendum 4: test sample plus markets promoted by documentation, on-chain index.

    python3 -I analysis/12_promotion_robustness.py

Reads data/promotion_check.csv and the on-chain exchange rates. Writes output/tables/results_promotion.csv.
"""
import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
s = importlib.util.spec_from_file_location("ec", ROOT / "analysis" / "09_estimate_chain.py")
ec = importlib.util.module_from_spec(s); s.loader.exec_module(ec)
pr = pd.read_csv(ROOT / "data" / "promotion_check.csv")
pr = pr[pr.decision == "promote"][["chain_id", "market"]].assign(promoted=True)
md = ec.market_days()
rows, detail = [], []
for h in (60, 30, 90, 120):
    p = ec.build(md, h, "I_chain").merge(pr, on=["chain_id", "market"], how="left")
    p["promoted"] = p.promoted.fillna(False).astype(bool)
    p = p[~p.flag_price]
    main, new = p[p["sample"] == "main"], p[p.promoted]
    if h == 60:
        detail = new[["name", "obs_date", "y", "r", "s", "gap", "tvl_obs", "flag_price"]]
    for label, d in (("Test sample", main), ("Test sample plus promoted", pd.concat([main, new])),
                     ("Test sample plus promoted, without apxETH", pd.concat([main, new[new.name != "apxETH"]]))):
        a, g = ec.est.h1(d, label), ec.est.h2(d, label)
        rows.append({"horizon": h, "sample": label, "n": a["n"], "promoted_in_panel": int(d.promoted.sum()), "beta": a["beta"],
                     "se_beta": a["se_beta"], "p_joint": a["p_joint"], "premium_bp": g["mean_gap_bp"], "se_premium": g["se_bp"], "p_premium": g["p"]})
out = pd.DataFrame(rows); out.to_csv(ROOT / "output" / "tables" / "results_promotion.csv", index=False)
pd.set_option("display.width", 220)
print(out.round(3).to_string(index=False))
print("\nPromoted markets at 60 days\n", detail.round(4).to_string(index=False))
allp = ec.build(md, 60, "I_chain").merge(pr, on=["chain_id", "market"])
print("promoted markets present in 60-day panel before flags:", len(allp), "| flagged:", int(allp.flag_price.sum()))
